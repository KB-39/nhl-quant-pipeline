from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
import espn_client

ET_ZONE = ZoneInfo(config.TZ_ET)

OUT_STATUS_TOKENS = {
    "out",
    "doubtful",
    "injured reserve",
    "ir",
    "ir-lt",
    "ltir",
    "suspended",
    "suspension",
}
NON_OUT_STATUS_TOKENS = {
    "questionable",
    "day-to-day",
    "day to day",
    "probable",
    "active",
}
OUT_TYPE_NAMES = {
    "INJURY_STATUS_OUT",
    "INJURY_STATUS_DOUBTFUL",
    "INJURY_STATUS_IR",
    "INJURY_STATUS_SUSPENDED",
}
OUT_FANTASY_CODES = {"OUT", "IR", "IR-LT", "LTIR", "SUSP", "D"}

LEAGUE_REPLACEMENT_OFF_PER_MIN = 0.014
LEAGUE_GOALIE_SV_PCT = 0.902
DEFAULT_BACKUP_SV_PCT = 0.892
AVG_SHOTS_PER_GAME = 29.5
GHOST_TEAM_GAMES_MISSED = 13
DISPLAY_MIN_IMPACT = 0.04


def _extract_athlete_id(athlete_obj: Dict[str, Any]) -> str:
    aid = str(athlete_obj.get("id") or "").strip()
    if aid and aid.isdigit():
        return aid
    for lnk in athlete_obj.get("links") or []:
        if not isinstance(lnk, dict):
            continue
        href = str(lnk.get("href") or "")
        m = re.search(r"/id/(\d+)", href)
        if m:
            return m.group(1)
    return ""


def _classify_strict_status(entry: Dict[str, Any]) -> Tuple[str, bool]:
    """
    Strictly determine injury status from structured fields only.
    Never marks Day-To-Day or Questionable as Out from comment text.
    """
    raw_status = str(entry.get("status") or "").strip()
    type_obj = entry.get("type") or {}
    type_name = str(type_obj.get("name") or "").strip().upper()
    type_desc = str(type_obj.get("description") or "").strip()
    details = entry.get("details") or {}
    fantasy = details.get("fantasyStatus") or {}
    f_abbr = str(fantasy.get("abbreviation") or "").strip().upper()

    norm_status = raw_status.lower()
    norm_type_desc = type_desc.lower()

    if norm_status in NON_OUT_STATUS_TOKENS or norm_type_desc in NON_OUT_STATUS_TOKENS:
        return (raw_status or type_desc or "Day-To-Day", False)

    is_out = (
        norm_status in OUT_STATUS_TOKENS
        or norm_type_desc in OUT_STATUS_TOKENS
        or type_name in OUT_TYPE_NAMES
        or f_abbr in OUT_FANTASY_CODES
    )
    label = raw_status or type_desc or f_abbr or "Unknown"
    return (label, bool(is_out))


def fetch_espn_injuries() -> List[Dict[str, Any]]:
    payload = espn_client.fetch_json(config.ESPN_INJURIES_URL)
    if not payload or not isinstance(payload, dict):
        print("[injuries] Warning: ESPN /injuries returned empty or invalid payload.")
        return []

    records: List[Dict[str, Any]] = []
    team_blocks = payload.get("injuries") or []
    if not isinstance(team_blocks, list):
        print("[injuries] Warning: ESPN /injuries payload missing team list.")
        return records

    for block in team_blocks:
        if not isinstance(block, dict):
            continue
        block_team = block.get("team") or {}
        block_team_id = str(block_team.get("id") or block.get("id") or "")
        block_abbr = config.normalize_team(
            abbr=block_team.get("abbreviation"), team_id=block_team_id
        )

        for item in block.get("injuries") or []:
            if not isinstance(item, dict):
                continue
            athlete = item.get("athlete") or {}
            if not isinstance(athlete, dict):
                continue
            ath_team = athlete.get("team") or {}
            team_abbr = config.normalize_team(
                abbr=ath_team.get("abbreviation") or block_abbr,
                team_id=str(ath_team.get("id") or block_team_id),
            )
            if not team_abbr:
                continue

            name = str(
                athlete.get("displayName") or athlete.get("shortName") or ""
            ).strip()
            if not name:
                continue

            pos_raw = athlete.get("position")
            if isinstance(pos_raw, dict):
                pos = str(pos_raw.get("abbreviation") or pos_raw.get("name") or "").strip().upper()
            elif isinstance(pos_raw, str):
                pos = pos_raw.strip().upper()
            else:
                pos = ""

            aid = _extract_athlete_id(athlete)
            status_label, is_out = _classify_strict_status(item)

            details = item.get("details") or {}
            inj_type = str(details.get("type") or details.get("location") or "").strip()

            records.append(
                {
                    "team": team_abbr,
                    "athlete_id": aid,
                    "player_name": name,
                    "position": pos,
                    "status": status_label,
                    "is_out": is_out,
                    "injury_detail": inj_type,
                }
            )

    if not records:
        print("[injuries] Warning: ESPN /injuries parsed 0 injury records.")
    return records


def _load_recent_player_logs() -> pd.DataFrame:
    if not config.PLAYER_LOGS_CSV.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(
            config.PLAYER_LOGS_CSV,
            dtype={"game_id": str, "athlete_id": str},
        )
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df

    for col in (
        "toi_min",
        "goals",
        "assists",
        "sog",
        "blocked_shots",
        "sh_toi_min",
        "goalie_sa",
        "goalie_ga",
        "goalie_saves",
        "is_goalie",
        "starter",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    df["team"] = df["team"].astype(str)
    df["player_name_norm"] = df["player_name"].astype(str).str.strip().str.lower()
    df["dt"] = pd.to_datetime(df["game_date_et"], errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values(["dt", "game_id"]).reset_index(drop=True)
    return df


def _team_replacement_rates(skaters_df: pd.DataFrame) -> Dict[str, float]:
    rates: Dict[str, float] = {}
    if skaters_df.empty:
        return rates

    for team, grp in skaters_df.groupby("team"):
        p_agg = (
            grp.groupby("athlete_id", as_index=False)
            .agg(
                gp=("game_id", "count"),
                toi=("toi_min", "mean"),
                g=("goals", "mean"),
                a=("assists", "mean"),
                sog=("sog", "mean"),
            )
        )
        p_agg = p_agg[p_agg["gp"] >= 3].copy()
        if len(p_agg) < 6:
            rates[str(team)] = LEAGUE_REPLACEMENT_OFF_PER_MIN
            continue
        cutoff = p_agg["toi"].quantile(0.45)
        depth = p_agg[p_agg["toi"] <= cutoff]
        tot_toi = float(depth["toi"].sum())
        if tot_toi <= 1.0:
            rates[str(team)] = LEAGUE_REPLACEMENT_OFF_PER_MIN
            continue
        raw_off = float(
            (0.45 * depth["g"] + 0.22 * depth["a"] + 0.015 * depth["sog"]).sum()
        )
        rates[str(team)] = float(np.clip(raw_off / tot_toi, 0.008, 0.020))
    return rates


def _team_goalie_profiles(
    goalies_df: pd.DataFrame, slate_dt: pd.Timestamp
) -> Dict[str, Dict[str, Any]]:
    profiles: Dict[str, Dict[str, Any]] = {}
    if goalies_df.empty:
        return profiles

    recent_cutoff = slate_dt - pd.Timedelta(days=45)
    recent = goalies_df[goalies_df["dt"] >= recent_cutoff].copy()
    if recent.empty:
        recent = goalies_df.copy()

    for team, grp in recent.groupby("team"):
        g_stats = []
        for aid, agrp in grp.groupby("athlete_id"):
            tail = agrp.sort_values("dt").tail(config.PLAYER_IMPACT_WINDOW)
            total_sa = float(tail["goalie_sa"].sum())
            total_saves = float(tail["goalie_saves"].sum())
            gp = int(len(tail))
            shrunk_sv = (250.0 * LEAGUE_GOALIE_SV_PCT + total_saves) / (
                250.0 + max(total_sa, 0.0)
            )
            g_stats.append(
                {
                    "athlete_id": str(aid),
                    "player_name": str(tail.iloc[-1]["player_name"]),
                    "gp": gp,
                    "total_sa": total_sa,
                    "shrunk_sv": float(shrunk_sv),
                }
            )
        g_stats.sort(key=lambda x: (x["total_sa"], x["gp"]), reverse=True)
        starter = g_stats[0] if len(g_stats) >= 1 else None
        backup = g_stats[1] if len(g_stats) >= 2 else None

        dropoff_goals = 0.0
        if starter and backup:
            dropoff_goals = AVG_SHOTS_PER_GAME * max(
                0.0, starter["shrunk_sv"] - backup["shrunk_sv"]
            )
        elif starter:
            dropoff_goals = AVG_SHOTS_PER_GAME * max(
                0.0, starter["shrunk_sv"] - DEFAULT_BACKUP_SV_PCT
            )

        profiles[str(team)] = {
            "starter": starter,
            "backup": backup,
            "dropoff_goals": float(np.clip(dropoff_goals, 0.0, 0.40)),
        }
    return profiles


def _games_missed_decay(games_missed: int) -> float:
    """
    Decay proportional to residual healthy production still in features.py
    (60% Season Baseline + 40% Trailing 10G):
      - 0-3 GP missed: ~85-100% still baked in -> 1.00
      - 4-6 GP missed: ~64-75% still baked in -> 0.80
      - 7-9 GP missed: ~45-55% still baked in -> 0.50
      - 10-12 GP missed: residual Season only  -> 0.25
      - 13+ GP missed: baked into team stats   -> 0.00
    """
    if games_missed <= 3:
        return 1.00
    if games_missed <= 6:
        return 0.80
    if games_missed <= 9:
        return 0.50
    if games_missed <= 12:
        return 0.25
    return 0.00


def compute_team_injury_report(
    slate_date_et: str,
    b2b_teams: Optional[Dict[str, bool]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute strictly causal empirical skater & defenseman replacement adjustments
    from ESPN /injuries and trailing 15-game boxscores strictly prior to slate_date_et.
    Also logs key DTD/Questionable players (1+ GP missed) in `dtd_items` (unpenalized).
    """
    _ = b2b_teams
    slate_dt = pd.to_datetime(slate_date_et)
    raw_injuries = fetch_espn_injuries()
    logs = _load_recent_player_logs()
    if not logs.empty:
        logs = logs[logs["dt"] < slate_dt].copy()

    skaters_df = logs[logs["is_goalie"] == 0].copy() if not logs.empty else pd.DataFrame()
    goalies_df = logs[logs["is_goalie"] == 1].copy() if not logs.empty else pd.DataFrame()

    recent_90d = slate_dt - pd.Timedelta(days=90)
    recent_skaters = (
        skaters_df[skaters_df["dt"] >= recent_90d] if not skaters_df.empty else skaters_df
    )
    repl_rates = _team_replacement_rates(recent_skaters)
    goalie_profiles = _team_goalie_profiles(goalies_df, slate_dt)

    team_d_toi: Dict[str, float] = {}
    if not recent_skaters.empty:
        d_only = recent_skaters[recent_skaters["position"] == "D"]
        if not d_only.empty:
            team_d_toi = d_only.groupby("team")["toi_min"].mean().to_dict()

    team_game_dates: Dict[str, pd.Series] = {}
    if not logs.empty:
        tg = logs[["team", "game_id", "dt"]].drop_duplicates(subset=["team", "game_id"])
        for t, tgrp in tg.groupby("team"):
            team_game_dates[str(t)] = tgrp["dt"].sort_values().reset_index(drop=True)

    team_report: Dict[str, Dict[str, Any]] = {
        t: {
            "off_loss": 0.0,
            "def_loss": 0.0,
            "starter_out": False,
            "items": [],
            "display_items": [],
            "dtd_items": [],
        }
        for t in config.CANONICAL_TEAMS
    }

    for inj in raw_injuries:
        team = inj["team"]
        if team not in team_report:
            continue

        aid = inj["athlete_id"]
        pname_norm = inj["player_name"].strip().lower()
        is_out = bool(inj["is_out"])

        p_logs = pd.DataFrame()
        if not logs.empty:
            if aid:
                p_logs = logs[(logs["team"] == team) & (logs["athlete_id"] == aid)]
                if len(p_logs) < 3:
                    all_team_p = logs[logs["athlete_id"] == aid]
                    if len(all_team_p) > len(p_logs):
                        p_logs = all_team_p
            if p_logs.empty:
                p_logs = logs[(logs["team"] == team) & (logs["player_name_norm"] == pname_norm)]

        if not p_logs.empty:
            p_logs = p_logs.sort_values("dt")

        if p_logs.empty:
            days_inactive = 999
            games_missed = 999
            is_ghost = True
        else:
            last_played_dt = p_logs["dt"].max()
            days_inactive = int((slate_dt - last_played_dt).days)
            t_dates = team_game_dates.get(team)
            if t_dates is not None and not t_dates.empty:
                games_missed = int((t_dates > last_played_dt).sum())
                is_ghost = games_missed >= GHOST_TEAM_GAMES_MISSED
            else:
                games_missed = 0
                is_ghost = days_inactive > config.GHOST_PLAYER_DAYS

        off_imp = 0.0
        def_imp = 0.0
        display_imp = 0.0
        note = ""
        is_goalie_player = inj["position"] == "G"
        avg_toi_watch = 0.0

        if not p_logs.empty:
            tail_w = p_logs.tail(config.PLAYER_IMPACT_WINDOW)
            is_goalie_player = bool(is_goalie_player or tail_w["is_goalie"].mean() >= 0.5)
            avg_toi_watch = float(tail_w["toi_min"].mean())

        if is_out and not is_ghost and not p_logs.empty:
            tail = p_logs.tail(config.PLAYER_IMPACT_WINDOW)
            decay_w = _games_missed_decay(games_missed)

            if is_goalie_player:
                g_prof = goalie_profiles.get(team) or {}
                starter = g_prof.get("starter")
                is_starter = (
                    starter is not None
                    and (
                        (aid and starter["athlete_id"] == aid)
                        or starter["player_name"].strip().lower() == pname_norm
                    )
                )
                if is_starter:
                    team_report[team]["starter_out"] = True
                    display_imp = float(g_prof.get("dropoff_goals", 0.15))
                    note = f"Starter G out ({games_missed} GP ago)"
                else:
                    note = "Backup G"
            else:
                avg_toi = float(tail["toi_min"].mean())
                avg_g = float(tail["goals"].mean())
                avg_a = float(tail["assists"].mean())
                avg_sog = float(tail["sog"].mean())
                pos = str(inj["position"] or tail.iloc[-1]["position"] or "F").upper()

                repl_rate = repl_rates.get(team, LEAGUE_REPLACEMENT_OFF_PER_MIN)
                raw_off = 0.45 * avg_g + 0.22 * avg_a + 0.015 * avg_sog
                repl_off = avg_toi * repl_rate
                off_imp = float(np.clip(decay_w * 0.85 * max(0.0, raw_off - repl_off), 0.0, 0.28))

                if pos == "D":
                    avg_d = float(team_d_toi.get(team, 18.0))
                    if avg_toi > max(18.0, avg_d):
                        def_imp = float(np.clip(decay_w * 0.012 * (avg_toi - 17.5), 0.0, 0.12))

                display_imp = off_imp + def_imp
                note = f"{avg_toi:.1f}m TOI | {avg_g + avg_a:.2f} P/G ({games_missed} GP)"
        elif is_out and is_ghost:
            note = f"Baked In ({games_missed} GP out)"
        elif not is_out:
            note = f"{inj['status']} (unpenalized)"

        total_imp = round(display_imp, 3)
        entry = {
            "team": team,
            "player_name": inj["player_name"],
            "position": "G" if is_goalie_player else (inj["position"] or "F"),
            "status": inj["status"],
            "is_out": is_out,
            "is_ghost": is_ghost,
            "days_inactive": days_inactive,
            "games_missed": games_missed,
            "off_impact": round(off_imp, 3),
            "def_impact": round(def_imp, 3),
            "total_impact": total_imp,
            "note": note,
        }
        team_report[team]["items"].append(entry)

        if is_out and not is_ghost and total_imp >= DISPLAY_MIN_IMPACT:
            team_report[team]["display_items"].append(entry)
        elif (
            not is_out
            and not is_ghost
            and not p_logs.empty
            and games_missed >= 1
            and str(inj["status"]).lower() in {"day-to-day", "day to day", "questionable"}
            and (avg_toi_watch >= 17.0 or is_goalie_player)
        ):
            team_report[team]["dtd_items"].append(entry)

    for team, rep in team_report.items():
        raw_off = sum(x["off_impact"] for x in rep["items"] if x["is_out"] and not x["is_ghost"])
        raw_def = sum(x["def_impact"] for x in rep["items"] if x["is_out"] and not x["is_ghost"])
        rep["off_loss"] = round(float(min(raw_off, config.MAX_TEAM_INJURY_GOAL_CAP)), 3)
        rep["def_loss"] = round(float(min(raw_def, 0.35)), 3)
        rep["display_items"].sort(key=lambda x: x["total_impact"], reverse=True)
        rep["dtd_items"].sort(key=lambda x: x["games_missed"], reverse=True)

    return team_report
