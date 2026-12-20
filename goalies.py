from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import config

ET_ZONE = ZoneInfo(config.TZ_ET)
UTC_ZONE = ZoneInfo("UTC")

LEAGUE_AVG_SV_PCT = 0.902
REPLACEMENT_SV_PCT = 0.896
REPLACEMENT_GSAX_60 = -0.10
ROOKIE_FULL_VET_SEC = 54000.0      # 15 full NHL starts transitions smoothly to league-avg prior

AVG_SHOTS_FACED = 29.5
AVG_B2B_BACKUP_PENALTY = 0.036     # Fallback matched to learned def_is_b2b (~0.0127 / 0.35)

# Responsive multi-season Bayesian shrinkage (K = 25 starts)
GOALIE_GSAX_PRIOR_SEC = 90000.0    # 1,500 minutes = 25 full starts
GOALIE_SV_PRIOR_SHOTS = 750.0      # ~25 starts of shots

MP_CURRENT_SEASON = config.CURRENT_SEASON - 1
SEASON_WEIGHTS = {
    MP_CURRENT_SEASON: 1.00,
    MP_CURRENT_SEASON - 1: 0.40,
    MP_CURRENT_SEASON - 2: 0.15,
}

DFO_STATUS_RANK = {
    "Confirmed": 3,
    "Likely": 2,
    "Unconfirmed": 1,
}


def _norm_name(name: Any) -> str:
    if name is None:
        return ""
    s = str(name).strip()
    if not s or s.lower() in {"nan", "<na>", "none", "null", "tbd"}:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z\s]", " ", s).lower()
    return " ".join(s.split())


def _last_name(norm_name: str) -> str:
    parts = norm_name.split()
    return parts[-1] if parts else ""


def _first_initial(norm_name: str) -> str:
    parts = norm_name.split()
    return parts[0][0] if parts and parts[0] else ""


def _short_goalie_name(full_name: str) -> str:
    parts = str(full_name).strip().split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return str(full_name).strip()


def _walk_json_for_matchups(node: Any, out: List[Dict[str, Any]]) -> None:
    if isinstance(node, dict):
        keys_l = {str(k).lower(): k for k in node.keys()}
        has_home = any(k in keys_l for k in ("homegoaliename", "homegoalie", "home_goalie"))
        has_away = any(k in keys_l for k in ("awaygoaliename", "awaygoalie", "away_goalie"))
        if has_home and has_away:
            out.append(node)
        for v in node.values():
            _walk_json_for_matchups(v, out)
    elif isinstance(node, list):
        for item in node:
            _walk_json_for_matchups(item, out)


def _norm_dfo_status(raw_status: Any, confirmed_flag: Any = None) -> str:
    if confirmed_flag is True:
        return "Confirmed"
    s = str(raw_status or "").strip().lower()
    if "unconfirm" in s or "not confirm" in s:
        return "Unconfirmed"
    if "confirm" in s:
        return "Confirmed"
    if "likely" in s or "expect" in s or "prob" in s:
        return "Likely"
    return "Unconfirmed"


def _extract_dfo_et_date(m_obj: Dict[str, Any]) -> str:
    for key in ("dateUtc", "startTime", "gameDate", "date", "dateTime", "commenceTime"):
        raw = m_obj.get(key)
        if not raw:
            continue
        s = str(raw).strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
            return s
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC_ZONE)
            return dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")
        except Exception:
            continue
    return ""


def fetch_dailyfaceoff_goalies(target_date_et: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    result: Dict[str, Dict[str, str]] = {}
    try:
        resp = requests.get(
            config.DAILYFACEOFF_GOALIES_URL,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/129.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            timeout=10,
        )
        if resp.status_code != 200 or "__NEXT_DATA__" not in resp.text:
            return result

        m = re.search(
            r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
            resp.text,
            flags=re.DOTALL,
        )
        if not m:
            return result
        payload = json.loads(m.group(1))
        matchups: List[Dict[str, Any]] = []
        _walk_json_for_matchups(payload, matchups)

        for m_obj in matchups:
            if target_date_et:
                m_date = _extract_dfo_et_date(m_obj)
                if m_date and m_date != str(target_date_et):
                    continue

            h_team = config.normalize_team(
                abbr=m_obj.get("homeTeamSlug") or m_obj.get("homeTeamAbbreviation"),
                name=m_obj.get("homeTeamName") or m_obj.get("homeTeamSlug"),
            )
            a_team = config.normalize_team(
                abbr=m_obj.get("awayTeamSlug") or m_obj.get("awayTeamAbbreviation"),
                name=m_obj.get("awayTeamName") or m_obj.get("awayTeamSlug"),
            )

            h_g = m_obj.get("homeGoalieName") or (
                (m_obj.get("homeGoalie") or {}).get("name")
                if isinstance(m_obj.get("homeGoalie"), dict)
                else ""
            )
            a_g = m_obj.get("awayGoalieName") or (
                (m_obj.get("awayGoalie") or {}).get("name")
                if isinstance(m_obj.get("awayGoalie"), dict)
                else ""
            )

            h_st = _norm_dfo_status(
                m_obj.get("homeNewsStrengthName") or m_obj.get("homeGoalieStatus"),
                m_obj.get("homeGoalieConfirmed"),
            )
            a_st = _norm_dfo_status(
                m_obj.get("awayNewsStrengthName") or m_obj.get("awayGoalieStatus"),
                m_obj.get("awayGoalieConfirmed"),
            )

            for team_k, g_name, g_st in ((h_team, h_g, h_st), (a_team, a_g, a_st)):
                if not team_k or not g_name:
                    continue
                clean_g = str(g_name).strip()
                if clean_g.lower() in {"tbd", "none", "nan", ""}:
                    continue
                prev = result.get(team_k)
                if prev is not None and DFO_STATUS_RANK.get(g_st, 0) < DFO_STATUS_RANK.get(prev["status"], 0):
                    continue
                result[team_k] = {
                    "name": clean_g,
                    "status": g_st,
                    "source": "DailyFaceoff",
                }

        if result:
            print(f"[goalies] DailyFaceoff matched {len(result)} team goalie assignments.")
    except Exception as exc:
        print(f"[goalies] DailyFaceoff skipped ({exc}); using ESPN probables & logs.")
    return result


def _load_moneypuck_goalie_map() -> Dict[Tuple[str, str], Dict[str, float]]:
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    if not config.MONEYPUCK_GOALIES_CSV.exists():
        return out
    try:
        df = pd.read_csv(config.MONEYPUCK_GOALIES_CSV)
    except Exception:
        return out
    if df.empty:
        return out

    df["n_norm"] = df["name"].apply(_norm_name)
    df = df[df["n_norm"] != ""].copy()

    by_name: Dict[str, Dict[str, float]] = {}
    teams_for_name: Dict[str, set] = {}

    for _, r in df.iterrows():
        n_norm = str(r["n_norm"])
        team = str(r.get("team_norm") or "")
        szn = int(r.get("mp_season", MP_CURRENT_SEASON))
        w = SEASON_WEIGHTS.get(szn, 0.15)

        ice = float(r.get("icetime", 0.0)) * w
        gsax = float(r.get("gsax", 0.0)) * w
        ongoal = float(r.get("ongoal", 0.0)) * w
        goals = float(r.get("goals", 0.0)) * w

        agg = by_name.setdefault(
            n_norm, {"ice": 0.0, "gsax": 0.0, "ongoal": 0.0, "goals": 0.0}
        )
        agg["ice"] += ice
        agg["gsax"] += gsax
        agg["ongoal"] += ongoal
        agg["goals"] += goals
        if team:
            teams_for_name.setdefault(n_norm, set()).add(team)

    prior_hours = GOALIE_GSAX_PRIOR_SEC / 3600.0
    for n_norm, agg in by_name.items():
        # Smooth replacement-level prior for unproven rookies -> league-avg prior for veterans
        vet_blend = min(max(agg["ice"] / ROOKIE_FULL_VET_SEC, 0.0), 1.0)
        prior_gsax_60 = (1.0 - vet_blend) * REPLACEMENT_GSAX_60
        prior_sv = (1.0 - vet_blend) * REPLACEMENT_SV_PCT + vet_blend * LEAGUE_AVG_SV_PCT

        hours = (agg["ice"] + GOALIE_GSAX_PRIOR_SEC) / 3600.0
        shrunk_gsax_60 = float(
            np.clip((agg["gsax"] + prior_gsax_60 * prior_hours) / hours, -0.60, 0.60)
        )
        saves = max(0.0, agg["ongoal"] - agg["goals"])
        shrunk_sv = float(
            np.clip(
                (GOALIE_SV_PRIOR_SHOTS * prior_sv + saves)
                / (GOALIE_SV_PRIOR_SHOTS + agg["ongoal"]),
                0.870,
                0.925,
            )
        )
        prof = {
            "gsax_60": shrunk_gsax_60,
            "mp_sv_pct": shrunk_sv,
            "icetime": agg["ice"],
        }
        out[("*", n_norm)] = prof
        for tm in teams_for_name.get(n_norm, set()):
            out[(tm, n_norm)] = prof

    return out


def _lookup_mp_by_name(
    team: str, n_norm: str, mp_map: Dict[Tuple[str, str], Dict[str, float]]
) -> Optional[Dict[str, float]]:
    if not n_norm:
        return None
    if (team, n_norm) in mp_map:
        return mp_map[(team, n_norm)]
    if ("*", n_norm) in mp_map:
        return mp_map[("*", n_norm)]

    ln = _last_name(n_norm)
    fi = _first_initial(n_norm)

    team_matches = [
        mv
        for (mt, mn), mv in mp_map.items()
        if mt == team and _last_name(mn) == ln and (not fi or _first_initial(mn) == fi)
    ]
    if len(team_matches) == 1:
        return team_matches[0]

    global_matches = [
        mv
        for (mt, mn), mv in mp_map.items()
        if mt == "*" and _last_name(mn) == ln and (not fi or _first_initial(mn) == fi)
    ]
    if len(global_matches) == 1:
        return global_matches[0]

    return None


def _load_team_goalie_history(
    slate_dt: pd.Timestamp,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    ranked_by_team: Dict[str, List[Dict[str, Any]]] = {}
    team_baseline: Dict[str, Dict[str, float]] = {}

    if not config.PLAYER_LOGS_CSV.exists():
        return ranked_by_team, team_baseline
    try:
        df = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str})
    except Exception:
        return ranked_by_team, team_baseline
    if df.empty:
        return ranked_by_team, team_baseline

    g = df[pd.to_numeric(df["is_goalie"], errors="coerce").fillna(0) == 1].copy()
    g["dt"] = pd.to_datetime(g["game_date_et"], errors="coerce")
    g = g.dropna(subset=["dt"])
    g = g[g["dt"] < slate_dt].copy()
    if g.empty:
        return ranked_by_team, team_baseline

    for col in ("goalie_sa", "goalie_saves", "goalie_ga", "toi_min"):
        g[col] = pd.to_numeric(g[col], errors="coerce").fillna(0.0)

    mp_map = _load_moneypuck_goalie_map()

    cutoff_60d = slate_dt - pd.Timedelta(days=60)
    recent_g = g[g["dt"] >= cutoff_60d].copy()
    if recent_g.empty:
        recent_g = g.copy()

    for team, tgrp in recent_g.groupby("team"):
        t_str = str(team)
        goalies_list: List[Dict[str, Any]] = []
        for aid, agrp in tgrp.groupby("athlete_id"):
            tail = agrp.sort_values("dt").tail(config.PLAYER_IMPACT_WINDOW)
            gp = int(len(tail))
            sa = float(tail["goalie_sa"].sum())
            saves = float(tail["goalie_saves"].sum())
            vet_b = min(gp / 15.0, 1.0)
            p_sv = (1.0 - vet_b) * REPLACEMENT_SV_PCT + vet_b * LEAGUE_AVG_SV_PCT
            shrunk_sv = (GOALIE_SV_PRIOR_SHOTS * p_sv + saves) / (
                GOALIE_SV_PRIOR_SHOTS + max(sa, 0.0)
            )
            full_name = str(tail.iloc[-1]["player_name"]).strip()
            n_norm = _norm_name(full_name)

            mp_info = _lookup_mp_by_name(t_str, n_norm, mp_map)
            gsax_60 = (
                float(mp_info["gsax_60"])
                if mp_info
                else (AVG_SHOTS_FACED * (shrunk_sv - LEAGUE_AVG_SV_PCT))
            )
            sv_val = float(mp_info["mp_sv_pct"]) if mp_info else float(shrunk_sv)
            goalies_list.append(
                {
                    "athlete_id": str(aid),
                    "name": full_name,
                    "name_norm": n_norm,
                    "gp": gp,
                    "total_sa": sa,
                    "sv_pct": sv_val,
                    "gsax_60": gsax_60,
                    "last_dt": tail["dt"].max(),
                    "last_toi": float(tail.iloc[-1]["toi_min"]),
                }
            )

        goalies_list.sort(key=lambda x: (x["total_sa"], x["gp"]), reverse=True)
        ranked_by_team[t_str] = goalies_list

        ordered_gids = (
            tgrp.sort_values(["dt", "game_id"])["game_id"]
            .drop_duplicates()
            .tail(10)
            .tolist()
        )
        t10 = tgrp[tgrp["game_id"].isin(ordered_gids)]
        tot_sa_10 = float(t10["goalie_sa"].sum())
        if tot_sa_10 > 0:
            by_g = {x["athlete_id"]: x for x in goalies_list}
            w_gsax = 0.0
            w_sv = 0.0
            for _, gr in t10.iterrows():
                w = float(gr["goalie_sa"]) / tot_sa_10
                prof = by_g.get(str(gr["athlete_id"]))
                if prof:
                    w_gsax += w * prof["gsax_60"]
                    w_sv += w * prof["sv_pct"]
                else:
                    w_sv += w * REPLACEMENT_SV_PCT
            team_baseline[t_str] = {"base_gsax_60": w_gsax, "base_sv_pct": w_sv}
        elif goalies_list:
            team_baseline[t_str] = {
                "base_gsax_60": goalies_list[0]["gsax_60"],
                "base_sv_pct": goalies_list[0]["sv_pct"],
            }
        else:
            team_baseline[t_str] = {"base_gsax_60": 0.0, "base_sv_pct": LEAGUE_AVG_SV_PCT}

    return ranked_by_team, team_baseline


def _lookup_goalie_profile(
    team: str,
    goalie_name: str,
    goalie_id: str,
    ranked_goalies: List[Dict[str, Any]],
    mp_map: Dict[Tuple[str, str], Dict[str, float]],
) -> Dict[str, Any]:
    if goalie_id:
        for g in ranked_goalies:
            if g["athlete_id"] == str(goalie_id):
                return g

    n_norm = _norm_name(goalie_name)
    if n_norm:
        for g in ranked_goalies:
            if g["name_norm"] == n_norm:
                return g
        ln = _last_name(n_norm)
        fi = _first_initial(n_norm)
        ln_matches = [
            g
            for g in ranked_goalies
            if _last_name(g["name_norm"]) == ln
            and (not fi or _first_initial(g["name_norm"]) == fi)
        ]
        if len(ln_matches) == 1:
            return ln_matches[0]

        mp_info = _lookup_mp_by_name(team, n_norm, mp_map)
        if mp_info:
            return {
                "athlete_id": goalie_id,
                "name": goalie_name,
                "name_norm": n_norm,
                "sv_pct": float(mp_info["mp_sv_pct"]),
                "gsax_60": float(mp_info["gsax_60"]),
                "last_dt": pd.NaT,
                "last_toi": 0.0,
            }

    # Unproven NHL debut / call-up uses replacement-level prior
    return {
        "athlete_id": goalie_id,
        "name": goalie_name or "Projected Starter",
        "name_norm": n_norm,
        "sv_pct": REPLACEMENT_SV_PCT,
        "gsax_60": REPLACEMENT_GSAX_60,
        "last_dt": pd.NaT,
        "last_toi": 0.0,
    }


def resolve_slate_goalies(
    slate_df: pd.DataFrame,
    slate_date_et: str,
    inj_report: Dict[str, Dict[str, Any]],
    use_dailyfaceoff: bool = True,
    model_b2b_def_effect: float = AVG_B2B_BACKUP_PENALTY,
) -> Dict[str, Dict[str, Any]]:
    slate_dt = pd.to_datetime(slate_date_et)
    ranked_by_team, team_baseline = _load_team_goalie_history(slate_dt)
    mp_map = _load_moneypuck_goalie_map()
    dfo_map = fetch_dailyfaceoff_goalies(target_date_et=slate_date_et) if use_dailyfaceoff else {}
    b2b_offset = float(np.clip(model_b2b_def_effect, 0.0, 0.15))

    out_goalies_by_team: Dict[str, set] = {}
    for team, rep in (inj_report or {}).items():
        s = set()
        for item in rep.get("items") or []:
            if item.get("is_out") and str(item.get("position", "")).upper() == "G":
                s.add(_norm_name(item.get("player_name")))
        out_goalies_by_team[team] = s

    assignments: Dict[str, Dict[str, Any]] = {}

    for _, row in slate_df.iterrows():
        for side in ("away", "home"):
            team = str(row[f"{side}_team"])
            is_b2b = bool(float(row.get(f"{side}_is_b2b", 0.0)) >= 0.5)
            ranked = ranked_by_team.get(team, [])
            out_set = out_goalies_by_team.get(team, set())
            healthy_ranked = [g for g in ranked if g["name_norm"] not in out_set]
            pool = healthy_ranked if healthy_ranked else ranked

            starter_1 = pool[0] if len(pool) >= 1 else None
            backup_2 = pool[1] if len(pool) >= 2 else None

            espn_name = str(row.get(f"{side}_probable_goalie") or "").strip()
            if espn_name.lower() in {"nan", "<na>", "none", "null"}:
                espn_name = ""
            espn_id = str(row.get(f"{side}_probable_goalie_id") or "").strip()
            if espn_id.lower() in {"nan", "<na>", "none", "null"}:
                espn_id = ""
            espn_status = str(row.get(f"{side}_probable_status") or "Probable").strip()

            dfo_entry = dfo_map.get(team)
            chosen_name = ""
            chosen_id = ""
            chosen_status = "Projected"
            chosen_source = "Logs"

            if dfo_entry and dfo_entry["status"] in ("Confirmed", "Likely"):
                chosen_name = dfo_entry["name"]
                chosen_status = dfo_entry["status"]
                chosen_source = "DailyFaceoff"
            elif espn_name:
                chosen_name = espn_name
                chosen_id = espn_id
                chosen_status = espn_status
                chosen_source = "ESPN"
            elif dfo_entry and dfo_entry.get("name"):
                chosen_name = dfo_entry["name"]
                chosen_status = "Probable"
                chosen_source = "DailyFaceoff"
            elif pool:
                played_yesterday = False
                if starter_1 and pd.notna(starter_1.get("last_dt")):
                    played_yesterday = (
                        (slate_dt - starter_1["last_dt"]).days == 1
                        and starter_1.get("last_toi", 0.0) >= 30.0
                    )
                if (is_b2b or played_yesterday) and backup_2 is not None:
                    chosen_name = backup_2["name"]
                    chosen_id = backup_2["athlete_id"]
                    chosen_status = "Proj B2B"
                else:
                    chosen_name = starter_1["name"]  # type: ignore[index]
                    chosen_id = starter_1["athlete_id"]  # type: ignore[index]
                    chosen_status = "Projected"
                chosen_source = "Logs"

            prof = _lookup_goalie_profile(team, chosen_name, chosen_id, ranked, mp_map)
            base = team_baseline.get(team, {"base_gsax_60": 0.0, "base_sv_pct": LEAGUE_AVG_SV_PCT})

            gsax_diff = float(base["base_gsax_60"] - prof["gsax_60"])
            sv_diff_goals = AVG_SHOTS_FACED * float(base["base_sv_pct"] - prof["sv_pct"])
            raw_adj = 0.70 * (0.70 * gsax_diff + 0.30 * sv_diff_goals)

            goalie_ga_adj_raw = round(
                float(np.clip(raw_adj, -0.24, config.MAX_GOALIE_MATCHUP_ADJ)), 3
            )

            # Dynamically cancel only the exact def_is_b2b penalty learned by Unified Goal Ridge
            side_adj = raw_adj - (b2b_offset if is_b2b else 0.0)
            goalie_ga_adj = round(
                float(np.clip(side_adj, -0.24, config.MAX_GOALIE_MATCHUP_ADJ)), 3
            )

            short_nm = _short_goalie_name(prof["name"] or chosen_name)
            st_icon = (
                "✅"
                if chosen_status == "Confirmed"
                else ("🟡" if chosen_status in ("Likely", "Probable") else "🔄")
            )
            assignments[team] = {
                "team": team,
                "goalie_name": prof["name"] or chosen_name,
                "goalie_short": short_nm,
                "goalie_status": chosen_status,
                "status_icon": st_icon,
                "goalie_source": chosen_source,
                "goalie_sv_pct": round(float(prof["sv_pct"]), 3),
                "goalie_gsax_60": round(float(prof["gsax_60"]), 2),
                "goalie_ga_adj": goalie_ga_adj,
                "goalie_ga_adj_raw": goalie_ga_adj_raw,
                "is_b2b": is_b2b,
            }

    return assignments
