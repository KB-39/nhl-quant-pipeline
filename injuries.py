from __future__ import annotations

import re
from datetime import datetime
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

LEAGUE_REPLACEMENT_OFF_PER_MIN = 0.015
LEAGUE_GOALIE_SV_PCT = 0.902
DEFAULT_BACKUP_SV_PCT = 0.892
AVG_SHOTS_PER_GAME = 29.5


def _extract_athlete_id(athlete_obj: Dict[str, Any]) -> str:
    """Extract ESPN athlete ID directly or from profile links."""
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
    Returns (display_status, is_confirmed_out_or_doubtful).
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

    # Explicitly preserve Questionable / Day-To-Day / Probable as non-Out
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
    """Fetch and normalize current ESPN NHL league-wide injury report."""
    payload = espn_client.fetch_json(config.ESPN_INJURIES_URL)
    if not payload or not isinstance(payload, dict):
        return []

    records: List[Dict[str, Any]] = []
    team_blocks = payload.get("injuries") or []
    if not isinstance(team_blocks, list):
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

            pos_obj = athlete.get("position") or {}
            pos = str(pos_obj.get("abbreviation") or "").strip().upper()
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
    """
    Compute empirical replacement-level offensive production per minute from
    bottom-40% TOI skaters in recent team logs.
    """
    rates: Dict[str, float] = {}
    if skaters_df.empty:
        return rates

    for team, grp in skaters_df.groupby("team"):
        # Aggregate per player over trailing team appearance window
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
        cutoff = p_agg["toi"].quantile(0.40)
        depth = p_agg[p_agg["toi"] <= cutoff]
        tot_toi = float(depth["toi"].sum())
        if tot_toi <= 1.0:
            rates[str(team)] = LEAGUE_REPLACEMENT_OFF_PER_MIN
            continue
        raw_off = float(
            (0.65 * depth["g"] + 0.30 * depth["a"] + 0.04 * depth["sog"]).sum()
        )
        rates[str(team)] = float(np.clip(raw_off / tot_toi, 0.008, 0.025))
    return rates


def _team_goalie_profiles(
    goalies_df: pd.DataFrame, slate_dt: pd.Timestamp
) -> Dict[str, Dict[str, Any]]:
    """
    Identify each team's empirical #1 starter and #2 backup goalie from real
    trailing box scores (shots faced & Empirical-Bayes-shrunk SV%).
    """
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
            total_ga = float(tail["goalie_ga"].sum())
            total_saves = float(tail["goalie_saves"].sum())
            gp = int(len(tail))
            last_dt = tail["dt"].max()
            # Bayesian shrinkage with 250 pseudo-shots at league average SV%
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
                    "last_dt": last_dt,
                    "last_toi": float(tail.iloc[-1]["toi_min"]),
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
            "dropoff_goals": float(np.clip(dropoff_goals, 0.0, 0.45)),
        }
    return profiles


def compute_team_injury_report(
    slate_date_et: str,
    b2b_teams: Optional[Dict[str, bool]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute team-level offensive & defensive goal adjustments from live ESPN
    injuries paired with real trailing 15-game boxscore impacts in player_gamelogs_2026.csv.

    Returns dict keyed by team abbreviation:
      {
        "off_loss": float,         # subtracted from team's expected GF
        "def_loss": float,         # added to opponent's expected GF
        "b2b_goalie_adj": float,   # excess B2B backup goalie risk added to opponent's GF
        "items": [...],            # detailed player & goalie injury entries for UI
        "display_items": [...],    # filtered items >= MIN_DISPLAY_INJURY_IMPACT
      }
    """
    slate_dt = pd.to_datetime(slate_date_et)
    raw_injuries = fetch_espn_injuries()
    logs = _load_recent_player_logs()

    skaters_df = logs[logs["is_goalie"] == 0].copy() if not logs.empty else pd.DataFrame()
    goalies_df = logs[logs["is_goalie"] == 1].copy() if not logs.empty else pd.DataFrame()

    # Keep trailing recent logs for replacement baselines
    recent_90d = slate_dt - pd.Timedelta(days=90)
    recent_skaters = (
        skaters_df[skaters_df["dt"] >= recent_90d] if not skaters_df.empty else skaters_df
    )
    repl_rates = _team_replacement_rates(recent_skaters)
    goalie_profiles = _team_goalie_profiles(goalies_df, slate_dt)

    # Team average defenseman TOI for defensive-role calibration
    team_d_toi: Dict[str, float] = {}
    if not recent_skaters.empty:
        d_only = recent_skaters[recent_skaters["position"] == "D"]
        if not d_only.empty:
            team_d_toi = (
                d_only.groupby("team")["toi_min"].mean().to_dict()
            )

    team_report: Dict[str, Dict[str, Any]] = {
        t: {
            "off_loss": 0.0,
            "def_loss": 0.0,
            "b2b_goalie_adj": 0.0,
            "starter_out": False,
            "items": [],
            "display_items": [],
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

        # Match player strictly on team + athlete_id first, then fallback to team + player_name
        p_logs = pd.DataFrame()
        if not logs.empty:
            if aid:
                p_logs = logs[(logs["team"] == team) & (logs["athlete_id"] == aid)]
            if p_logs.empty:
                p_logs = logs[(logs["team"] == team) & (logs["player_name_norm"] == pname_norm)]

        # Only consider games strictly before slate_dt
        if not p_logs.empty:
            p_logs = p_logs[p_logs["dt"] < slate_dt].sort_values("dt")

        # 14-day Ghost Player Filter
        if p_logs.empty:
            days_inactive = 999
            is_ghost = True
        else:
            last_played_dt = p_logs["dt"].max()
            days_inactive = int((slate_dt - last_played_dt).days)
            is_ghost = days_inactive > config.GHOST_PLAYER_DAYS

        off_imp = 0.0
        def_imp = 0.0
        note = ""
        is_goalie_player = inj["position"] == "G"

        if is_out and not is_ghost and not p_logs.empty:
            tail = p_logs.tail(config.PLAYER_IMPACT_WINDOW)
            is_goalie_player = bool(is_goalie_player or tail["is_goalie"].mean() >= 0.5)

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
                    def_imp = float(g_prof.get("dropoff_goals", 0.15))
                    team_report[team]["starter_out"] = True
                    note = f"Starter G out ({days_inactive}d ago)"
                else:
                    def_imp = 0.0
                    note = "Backup G"
            else:
                avg_toi = float(tail["toi_min"].mean())
                avg_g = float(tail["goals"].mean())
                avg_a = float(tail["assists"].mean())
                avg_sog = float(tail["sog"].mean())
                pos = str(inj["position"] or tail.iloc[-1]["position"] or "F").upper()

                repl_rate = repl_rates.get(team, LEAGUE_REPLACEMENT_OFF_PER_MIN)
                raw_off = 0.65 * avg_g + 0.30 * avg_a + 0.04 * avg_sog
                repl_off = avg_toi * repl_rate
                off_imp = float(np.clip(max(0.0, raw_off - repl_off), 0.0, 0.45))

                if pos == "D":
                    avg_d = float(team_d_toi.get(team, 18.0))
                    if avg_toi > max(16.0, avg_d - 1.0):
                        def_imp = float(np.clip(0.014 * (avg_toi - 14.5), 0.0, 0.15))
                elif avg_toi >= 17.5:
                    def_imp = float(np.clip(0.006 * (avg_toi - 17.0), 0.0, 0.05))

                note = f"{avg_toi:.1f}m TOI | {avg_g + avg_a:.2f} P/G"
        elif is_out and is_ghost:
            note = "Baked In (>14d out)"
        elif not is_out:
            note = f"{inj['status']} (unpenalized)"

        total_imp = round(off_imp + def_imp, 3)
        entry = {
            "team": team,
            "player_name": inj["player_name"],
            "position": inj["position"] or "F",
            "status": inj["status"],
            "is_out": is_out,
            "is_ghost": is_ghost,
            "days_inactive": days_inactive,
            "off_impact": round(off_imp, 3),
            "def_impact": round(def_imp, 3),
            "total_impact": total_imp,
            "note": note,
        }
        team_report[team]["items"].append(entry)

        if is_out and not is_ghost and total_imp >= config.MIN_DISPLAY_INJURY_IMPACT:
            team_report[team]["display_items"].append(entry)

    # Aggregate & cap team totals, plus B2B backup goalie differential risk
    b2b_map = b2b_teams or {}
    for team, rep in team_report.items():
        raw_off = sum(x["off_impact"] for x in rep["items"] if x["is_out"] and not x["is_ghost"])
        raw_def = sum(x["def_impact"] for x in rep["items"] if x["is_out"] and not x["is_ghost"])

        # Add excess B2B backup goalie dropoff above average B2B effect (unless starter already out)
        b2b_adj = 0.0
        if b2b_map.get(team, False) and not rep["starter_out"]:
            g_prof = goalie_profiles.get(team) or {}
            starter = g_prof.get("starter")
            dropoff = float(g_prof.get("dropoff_goals", 0.12))
            played_yesterday = False
            if starter and pd.notna(starter.get("last_dt")):
                played_yesterday = (slate_dt - starter["last_dt"]).days == 1 and starter.get("last_toi", 0.0) >= 30.0
            # Average B2B backup penalty (~0.12g) is already learned by model IS_B2B;
            # apply half of any excess team-specific goalie quality cliff
            excess = max(0.0, dropoff - 0.12)
            b2b_adj = round(float(np.clip(0.55 * excess + (0.04 if played_yesterday else 0.0), 0.0, 0.22)), 3)
            if b2b_adj >= config.MIN_DISPLAY_INJURY_IMPACT and starter:
                rep["display_items"].append(
                    {
                        "team": team,
                        "player_name": f"{starter['player_name']} (B2B Rest Risk)",
                        "position": "G",
                        "status": "B2B",
                        "is_out": False,
                        "is_ghost": False,
                        "days_inactive": 1,
                        "off_impact": 0.0,
                        "def_impact": b2b_adj,
                        "total_impact": b2b_adj,
                        "note": "Backup goalie risk",
                    }
                )

        rep["off_loss"] = round(float(min(raw_off, config.MAX_TEAM_INJURY_GOAL_CAP)), 3)
        rep["def_loss"] = round(float(min(raw_def, 0.50)), 3)
        rep["b2b_goalie_adj"] = b2b_adj
        rep["display_items"].sort(key=lambda x: x["total_impact"], reverse=True)

    return team_report
