from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
import espn_client

FORWARD_LOG_COLUMNS = [
    "game_id",
    "regime",
    "game_date_et",
    "commence_time_utc",
    "commence_time_ct",
    "logged_utc",
    "logged_game_state",
    "away_team",
    "home_team",
    "odds_provider",
    "lambda_home",
    "lambda_away",
    "lambda_total",
    "raw_home_win_prob",
    "raw_away_win_prob",
    "raw_home_pl_prob",
    "raw_away_pl_prob",
    "raw_over_prob",
    "raw_under_prob",
    "mkt_home_nv",
    "mkt_home_pl_nv",
    "mkt_over_nv",
    "home_win_prob",
    "away_win_prob",
    "home_pl_prob",
    "away_pl_prob",
    "over_prob",
    "under_prob",
    "home_ml",
    "away_ml",
    "home_spread",
    "away_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "ml_pick",
    "ml_team",
    "ml_side",
    "ml_odds",
    "ml_prob",
    "ml_imp_prob",
    "ml_ev",
    "ml_sweet",
    "ml_stake",
    "pl_pick",
    "pl_team",
    "pl_side",
    "pl_line",
    "pl_odds",
    "pl_prob",
    "pl_imp_prob",
    "pl_ev",
    "pl_sweet",
    "pl_stake",
    "total_pick",
    "total_side",
    "total_odds",
    "total_prob",
    "total_imp_prob",
    "total_ev",
    "total_sweet",
    "total_stake",
    "ml_entry_utc",
    "ml_entry_side",
    "ml_entry_odds",
    "ml_entry_nv",
    "ml_entry_stake",
    "pl_entry_utc",
    "pl_entry_side",
    "pl_entry_line",
    "pl_entry_odds",
    "pl_entry_nv",
    "pl_entry_stake",
    "total_entry_utc",
    "total_entry_side",
    "total_entry_line",
    "total_entry_odds",
    "total_entry_nv",
    "total_entry_stake",
    "ml_clv_prob",
    "pl_clv_prob",
    "total_clv_prob",
    "final_state",
    "home_score",
    "away_score",
    "home_reg_goals",
    "away_reg_goals",
    "is_ot_so",
    "ml_result",
    "ml_risk",
    "ml_pnl",
    "pl_result",
    "pl_risk",
    "pl_pnl",
    "total_result",
    "total_risk",
    "total_pnl",
]

SNAPSHOT_COLUMNS = [
    "snapshot_utc",
    "game_id",
    "game_date_et",
    "away_team",
    "home_team",
    "odds_provider",
    "away_goalie",
    "away_goalie_status",
    "home_goalie",
    "home_goalie_status",
    "home_ml",
    "away_ml",
    "home_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "raw_home_win_prob",
    "home_win_prob",
    "mkt_home_nv",
    "raw_over_prob",
    "over_prob",
    "mkt_over_nv",
    "ml_pick",
    "ml_stake",
    "ml_ev",
    "pl_pick",
    "pl_stake",
    "pl_ev",
    "total_pick",
    "total_stake",
    "total_ev",
]

_SNAPSHOT_DIFF_KEYS = (
    "home_ml",
    "away_ml",
    "home_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "away_goalie",
    "home_goalie",
    "ml_pick",
    "pl_pick",
    "total_pick",
)

_ML_ENTRY_COLS = ("ml_entry_utc", "ml_entry_side", "ml_entry_odds", "ml_entry_nv", "ml_entry_stake")
_PL_ENTRY_COLS = ("pl_entry_utc", "pl_entry_side", "pl_entry_line", "pl_entry_odds", "pl_entry_nv", "pl_entry_stake")
_TOT_ENTRY_COLS = ("total_entry_utc", "total_entry_side", "total_entry_line", "total_entry_odds", "total_entry_nv", "total_entry_stake")


def _imp_prob(odds: Any) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return abs(parsed) / (abs(parsed) + 100.0)
    return 100.0 / (parsed + 100.0)


def _novig_pair(odds_a: Any, odds_b: Any) -> Tuple[Optional[float], Optional[float]]:
    ia, ib = _imp_prob(odds_a), _imp_prob(odds_b)
    if ia is None or ib is None or (ia + ib) <= 1e-6:
        return (None, None)
    s = ia + ib
    return (round(ia / s, 4), round(ib / s, 4))


def _load_forward_log() -> pd.DataFrame:
    if not config.FORWARD_LOG_CSV.exists():
        return pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    try:
        df = pd.read_csv(config.FORWARD_LOG_CSV, dtype={"game_id": str})
        for col in FORWARD_LOG_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[FORWARD_LOG_COLUMNS].copy()
        df = df[df["logged_game_state"].astype(str).str.lower() == "pre"].copy()
        df["regime"] = df["regime"].apply(lambda v: espn_client.clean_str(v) or "legacy")
        return df
    except Exception:
        return pd.DataFrame(columns=FORWARD_LOG_COLUMNS)


def _unit_risk_and_pnl(
    result: str, odds: Optional[int], stake: Optional[float] = None
) -> Tuple[float, float]:
    """
    Compute Unit Risk and Net P&L:
    - v19+ Kelly stake (>0): risk exact stake units to win stake * b.
    - Legacy (stake missing/0): risk |odds|/100 to win +1.00u on favs; risk 1.00u on dogs.
    """
    if result not in ("W", "L", "P"):
        return (0.0, 0.0)
    parsed_odds = espn_client.parse_american_odds(odds)
    if parsed_odds is None:
        parsed_odds = -110

    b = (100.0 / abs(parsed_odds)) if parsed_odds < 0 else (parsed_odds / 100.0)
    st_val = espn_client.safe_float(stake)
    if st_val is not None and st_val > 0.0:
        risk = st_val
        win_profit = st_val * b
    elif parsed_odds < 0:
        risk = abs(parsed_odds) / 100.0
        win_profit = 1.0
    else:
        risk = 1.0
        win_profit = parsed_odds / 100.0

    if result == "W":
        return (round(risk, 4), round(win_profit, 4))
    if result == "L":
        return (round(risk, 4), round(-risk, 4))
    return (round(risk, 4), 0.0)


def _has_entry(rec: Dict[str, Any], side_col: str) -> bool:
    return bool(espn_client.clean_str(rec.get(side_col)))


def _flip_side(side: str) -> str:
    s = espn_client.clean_str(side).lower()
    if s == "home":
        return "away"
    if s == "away":
        return "home"
    return s


def _update_entry_freeze(
    rec: Dict[str, Any],
    prev: Optional[Dict[str, Any]],
    now_utc: str,
    swapped: bool,
) -> None:
    """Preserve first-triggered entry odds/stakes across pre-tip refreshes for true CLV."""
    if prev:
        for col in _ML_ENTRY_COLS + _PL_ENTRY_COLS + _TOT_ENTRY_COLS:
            val = prev.get(col)
            if espn_client.clean_str(val):
                rec[col] = val
        if swapped:
            if _has_entry(rec, "ml_entry_side"):
                rec["ml_entry_side"] = _flip_side(rec["ml_entry_side"])
            if _has_entry(rec, "pl_entry_side"):
                rec["pl_entry_side"] = _flip_side(rec["pl_entry_side"])

    # Freeze ML entry first time a pre-tip ML bet qualifies
    if not _has_entry(rec, "ml_entry_side") and (espn_client.clean_str(rec.get("ml_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("ml_side")).lower()
        h_nv, a_nv = _novig_pair(rec.get("home_ml"), rec.get("away_ml"))
        entry_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        rec["ml_entry_utc"] = now_utc
        rec["ml_entry_side"] = side
        rec["ml_entry_odds"] = espn_client.parse_american_odds(rec.get("ml_odds"))
        rec["ml_entry_nv"] = entry_nv
        rec["ml_entry_stake"] = espn_client.safe_float(rec.get("ml_stake"))

    # Freeze PL entry first time a pre-tip PL bet qualifies
    if not _has_entry(rec, "pl_entry_side") and (espn_client.clean_str(rec.get("pl_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("pl_side")).lower()
        h_nv, a_nv = _novig_pair(rec.get("home_spread_odds"), rec.get("away_spread_odds"))
        entry_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        rec["pl_entry_utc"] = now_utc
        rec["pl_entry_side"] = side
        rec["pl_entry_line"] = espn_client.safe_float(rec.get("pl_line"))
        rec["pl_entry_odds"] = espn_client.parse_american_odds(rec.get("pl_odds"))
        rec["pl_entry_nv"] = entry_nv
        rec["pl_entry_stake"] = espn_client.safe_float(rec.get("pl_stake"))

    # Freeze Total entry first time a pre-tip Total bet qualifies
    if not _has_entry(rec, "total_entry_side") and (espn_client.clean_str(rec.get("total_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("total_side")).upper()
        o_nv, u_nv = _novig_pair(rec.get("over_odds"), rec.get("under_odds"))
        entry_nv = o_nv if side == "OVER" else (u_nv if side == "UNDER" else None)
        rec["total_entry_utc"] = now_utc
        rec["total_entry_side"] = side
        rec["total_entry_line"] = espn_client.safe_float(rec.get("total_line"))
        rec["total_entry_odds"] = espn_client.parse_american_odds(rec.get("total_odds"))
        rec["total_entry_nv"] = entry_nv
        rec["total_entry_stake"] = espn_client.safe_float(rec.get("total_stake"))


def _compute_row_clv(row: Dict[str, Any]) -> None:
    """Compute exact probability CLV = close_novig_prob - entry_novig_prob (same line only)."""
    if _has_entry(row, "ml_entry_side"):
        side = espn_client.clean_str(row.get("ml_entry_side")).lower()
        e_nv = espn_client.safe_float(row.get("ml_entry_nv"))
        h_nv, a_nv = _novig_pair(row.get("home_ml"), row.get("away_ml"))
        c_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        if e_nv is not None and c_nv is not None:
            row["ml_clv_prob"] = round(c_nv - e_nv, 4)

    if _has_entry(row, "pl_entry_side"):
        side = espn_client.clean_str(row.get("pl_entry_side")).lower()
        e_nv = espn_client.safe_float(row.get("pl_entry_nv"))
        e_ln = espn_client.safe_float(row.get("pl_entry_line"))
        c_ln = espn_client.safe_float(row.get("home_spread") if side == "home" else row.get("away_spread"))
        h_nv, a_nv = _novig_pair(row.get("home_spread_odds"), row.get("away_spread_odds"))
        c_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        if e_nv is not None and c_nv is not None and e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            row["pl_clv_prob"] = round(c_nv - e_nv, 4)

    if _has_entry(row, "total_entry_side"):
        side = espn_client.clean_str(row.get("total_entry_side")).upper()
        e_nv = espn_client.safe_float(row.get("total_entry_nv"))
        e_ln = espn_client.safe_float(row.get("total_entry_line"))
        c_ln = espn_client.safe_float(row.get("total_line"))
        o_nv, u_nv = _novig_pair(row.get("over_odds"), row.get("under_odds"))
        c_nv = o_nv if side == "OVER" else (u_nv if side == "UNDER" else None)
        if e_nv is not None and c_nv is not None and e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            row["total_clv_prob"] = round(c_nv - e_nv, 4)


def _append_odds_snapshots(proj_df: pd.DataFrame, now_utc: str) -> None:
    """Append compact pre-tip odds/goalie/model snapshots only when odds, goalies, or picks change."""
    if proj_df is None or proj_df.empty:
        return
    pre = proj_df[proj_df["game_state"].astype(str).str.lower() == "pre"].copy()
    if pre.empty:
        return

    if config.ODDS_SNAPSHOTS_CSV.exists():
        try:
            snaps = pd.read_csv(config.ODDS_SNAPSHOTS_CSV, dtype={"game_id": str})
        except Exception:
            snaps = pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    else:
        snaps = pd.DataFrame(columns=SNAPSHOT_COLUMNS)

    for col in SNAPSHOT_COLUMNS:
        if col not in snaps.columns:
            snaps[col] = pd.NA

    last_by_gid: Dict[str, Dict[str, Any]] = {}
    if not snaps.empty:
        for _, r in snaps.sort_values("snapshot_utc").iterrows():
            gid = espn_client.clean_str(r.get("game_id"))
            if gid:
                last_by_gid[gid] = r.to_dict()

    new_rows: List[Dict[str, Any]] = []
    for _, p in pre.iterrows():
        gid = espn_client.clean_str(p.get("game_id"))
        if not gid:
            continue
        rec = {col: p[col] if col in p.index else pd.NA for col in SNAPSHOT_COLUMNS}
        rec["snapshot_utc"] = now_utc

        prev = last_by_gid.get(gid)
        changed = prev is None
        if not changed and prev is not None:
            for k in _SNAPSHOT_DIFF_KEYS:
                if espn_client.clean_str(rec.get(k)) != espn_client.clean_str(prev.get(k)):
                    changed = True
                    break
        if changed:
            new_rows.append(rec)

    if new_rows:
        add_df = pd.DataFrame(new_rows)[SNAPSHOT_COLUMNS]
        combined = pd.concat([snaps[SNAPSHOT_COLUMNS], add_df], ignore_index=True) if not snaps.empty else add_df
        combined.to_csv(config.ODDS_SNAPSHOTS_CSV, index=False)


def _grade_row(row: Dict[str, Any], game_row: Dict[str, Any]) -> Dict[str, Any]:
    """Grade Moneyline, Puck Line, and Total picks on a completed ('post') NHL game."""
    state = espn_client.clean_str(game_row.get("game_state") or "pre").lower()
    row["final_state"] = state
    if state != "post":
        return row

    h_score = espn_client.safe_int(game_row.get("home_score"))
    a_score = espn_client.safe_int(game_row.get("away_score"))
    if h_score is None or a_score is None:
        return row

    h_reg = espn_client.safe_int(game_row.get("home_reg_goals"))
    a_reg = espn_client.safe_int(game_row.get("away_reg_goals"))

    row_home = espn_client.clean_str(row.get("home_team"))
    row_away = espn_client.clean_str(row.get("away_team"))
    g_home = espn_client.clean_str(game_row.get("home_team"))
    g_away = espn_client.clean_str(game_row.get("away_team"))
    swapped = bool(row_home and row_away and row_home == g_away and row_away == g_home)
    if swapped:
        h_score, a_score = a_score, h_score
        h_reg, a_reg = a_reg, h_reg

    row["home_score"] = h_score
    row["away_score"] = a_score
    row["home_reg_goals"] = h_reg
    row["away_reg_goals"] = a_reg
    row["is_ot_so"] = espn_client.safe_int(game_row.get("is_ot_so")) or 0

    eff_home_ml = game_row.get("away_ml") if swapped else game_row.get("home_ml")
    eff_away_ml = game_row.get("home_ml") if swapped else game_row.get("away_ml")
    eff_home_sp_odds = game_row.get("away_spread_odds") if swapped else game_row.get("home_spread_odds")
    eff_away_sp_odds = game_row.get("home_spread_odds") if swapped else game_row.get("away_spread_odds")

    _compute_row_clv(row)

    # 1. Moneyline Grading
    ml_pick = espn_client.clean_str(row.get("ml_pick")) or "PASS"
    if ml_pick != "PASS":
        ml_side = espn_client.clean_str(row.get("ml_side")).lower()
        ml_odds = espn_client.parse_american_odds(row.get("ml_odds"))
        if ml_odds is None:
            ml_odds = espn_client.parse_american_odds(eff_home_ml if ml_side == "home" else eff_away_ml)
            row["ml_odds"] = ml_odds
        res = "W" if ((ml_side == "home" and h_score > a_score) or (ml_side == "away" and a_score > h_score)) else ("L" if ml_side in ("home", "away") else "")
        if res:
            risk, pnl = _unit_risk_and_pnl(res, ml_odds, stake=row.get("ml_stake"))
            row["ml_result"], row["ml_risk"], row["ml_pnl"] = res, risk, pnl
    else:
        row["ml_result"], row["ml_risk"], row["ml_pnl"] = "PASS", 0.0, 0.0

    # 2. Puck Line Grading
    pl_pick = espn_client.clean_str(row.get("pl_pick")) or "PASS"
    if pl_pick != "PASS":
        pl_side = espn_client.clean_str(row.get("pl_side")).lower()
        pl_line = espn_client.safe_float(row.get("pl_line"))
        pl_odds = espn_client.parse_american_odds(row.get("pl_odds"))
        if pl_odds is None:
            pl_odds = espn_client.parse_american_odds(eff_home_sp_odds if pl_side == "home" else eff_away_sp_odds)
            row["pl_odds"] = pl_odds
        if pl_line is not None and pl_side in ("home", "away"):
            margin = (h_score - a_score) if pl_side == "home" else (a_score - h_score)
            adj = margin + pl_line
            res = "W" if adj > 1e-6 else ("L" if adj < -1e-6 else "P")
            risk, pnl = _unit_risk_and_pnl(res, pl_odds, stake=row.get("pl_stake"))
            row["pl_result"], row["pl_risk"], row["pl_pnl"] = res, risk, pnl
    else:
        row["pl_result"], row["pl_risk"], row["pl_pnl"] = "PASS", 0.0, 0.0

    # 3. Total Grading
    tot_pick = espn_client.clean_str(row.get("total_pick")) or "PASS"
    if tot_pick != "PASS":
        tot_side = espn_client.clean_str(row.get("total_side")).upper()
        tot_line = espn_client.safe_float(row.get("total_line"))
        tot_odds = espn_client.parse_american_odds(row.get("total_odds"))
        if tot_odds is None:
            tot_odds = espn_client.parse_american_odds(game_row.get("over_odds") if tot_side == "OVER" else game_row.get("under_odds"))
            row["total_odds"] = tot_odds
        if tot_line is not None and tot_side in ("OVER", "UNDER"):
            official_tot = float(h_score + a_score)
            if tot_side == "OVER":
                res = "W" if official_tot > tot_line + 1e-6 else ("L" if official_tot < tot_line - 1e-6 else "P")
            else:
                res = "W" if official_tot < tot_line - 1e-6 else ("L" if official_tot > tot_line + 1e-6 else "P")
            risk, pnl = _unit_risk_and_pnl(res, tot_odds, stake=row.get("total_stake"))
            row["total_result"], row["total_risk"], row["total_pnl"] = res, risk, pnl
    else:
        row["total_result"], row["total_risk"], row["total_pnl"] = "PASS", 0.0, 0.0

    return row


def update_forward_log(
    proj_df: pd.DataFrame,
    games_df: pd.DataFrame,
) -> pd.DataFrame:
    """Upsert today's pre-game projections (preserving frozen entry_*), log snapshots, & grade finals."""
    config.ensure_directories()
    existing = _load_forward_log()
    now_utc = datetime.now(timezone.utc).isoformat()

    log_map: Dict[str, Dict[str, Any]] = {}
    if not existing.empty:
        for _, r in existing.iterrows():
            gid = espn_client.clean_str(r["game_id"])
            if gid:
                log_map[gid] = r.to_dict()

    if proj_df is not None and not proj_df.empty:
        _append_odds_snapshots(proj_df, now_utc)
        for _, p in proj_df.iterrows():
            gid = espn_client.clean_str(p["game_id"])
            if not gid:
                continue
            if (espn_client.clean_str(p.get("game_state") or "pre").lower()) != "pre":
                continue

            prev = log_map.get(gid)
            rec: Dict[str, Any] = {col: pd.NA for col in FORWARD_LOG_COLUMNS}
            for col in FORWARD_LOG_COLUMNS:
                if col in p.index:
                    rec[col] = p[col]
            rec["regime"] = espn_client.clean_str(rec.get("regime")) or config.REGIME_VERSION
            rec["logged_utc"] = now_utc
            rec["logged_game_state"] = "pre"
            rec["final_state"] = "pre"

            swapped = False
            if prev:
                swapped = bool(
                    espn_client.clean_str(prev.get("home_team")) == espn_client.clean_str(rec.get("away_team"))
                    and espn_client.clean_str(prev.get("away_team")) == espn_client.clean_str(rec.get("home_team"))
                )
            _update_entry_freeze(rec, prev, now_utc, swapped)
            _compute_row_clv(rec)
            log_map[gid] = rec

    games_index: Dict[str, Dict[str, Any]] = {}
    if games_df is not None and not games_df.empty:
        for _, g in games_df.iterrows():
            gid = espn_client.clean_str(g["game_id"])
            if gid:
                games_index[gid] = g.to_dict()

    for gid, rec in list(log_map.items()):
        g_row = games_index.get(gid)
        if g_row:
            log_map[gid] = _grade_row(rec, g_row)

    if not log_map:
        out_df = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
        out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
        return out_df

    out_df = pd.DataFrame(list(log_map.values()))
    for col in FORWARD_LOG_COLUMNS:
        if col not in out_df.columns:
            out_df[col] = pd.NA
    out_df = out_df[FORWARD_LOG_COLUMNS].copy()
    out_df = out_df.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
    return out_df


def _summarize_market(df: pd.DataFrame, res_col: str, risk_col: str, pnl_col: str) -> Dict[str, Any]:
    if df.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    sub = df[df[res_col].isin(["W", "L", "P"])].copy()
    if sub.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    w = int((sub[res_col] == "W").sum())
    l = int((sub[res_col] == "L").sum())
    p = int((sub[res_col] == "P").sum())
    dec = w + l
    pnl = float(pd.to_numeric(sub[pnl_col], errors="coerce").fillna(0.0).sum())
    risk = float(pd.to_numeric(sub[risk_col], errors="coerce").fillna(0.0).sum())
    return {
        "w": w,
        "l": l,
        "p": p,
        "win_pct": round((100.0 * w / dec) if dec > 0 else 0.0, 1),
        "pnl": round(pnl, 2),
        "risk": round(risk, 2),
        "roi": round((100.0 * pnl / risk) if risk > 0 else 0.0, 1),
    }


def _bce(y_list: List[int], p_list: List[float]) -> Optional[float]:
    if not y_list or len(y_list) != len(p_list):
        return None
    y = np.array(y_list, dtype=float)
    p = np.clip(np.array(p_list, dtype=float), 0.005, 0.995)
    return round(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), 4)


def compute_closing_line_audit(log_df: pd.DataFrame) -> Dict[str, Any]:
    """Compare Model Raw vs Market No-Vig vs Shrunk LogLoss & summarize CLV across graded games."""
    out: Dict[str, Any] = {
        "ml_n": 0,
        "ml_market_ll": None,
        "ml_posted_ll": None,
        "ml_raw_ll": None,
        "ml_raw_n": 0,
        "tot_n": 0,
        "tot_market_ll": None,
        "tot_posted_ll": None,
        "tot_raw_ll": None,
        "tot_raw_n": 0,
        "clv_n": 0,
        "avg_clv_pp": None,
        "beat_close_pct": None,
    }
    if log_df is None or log_df.empty:
        return out

    graded = log_df[
        (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if graded.empty:
        return out

    y_ml: List[int] = []
    p_mkt_ml: List[float] = []
    p_post_ml: List[float] = []
    y_ml_r: List[int] = []
    p_raw_ml: List[float] = []

    y_t: List[int] = []
    p_mkt_t: List[float] = []
    p_post_t: List[float] = []
    y_t_r: List[int] = []
    p_raw_t: List[float] = []

    clvs: List[float] = []
    for _, r in graded.iterrows():
        hs = espn_client.safe_int(r.get("home_score"))
        as_ = espn_client.safe_int(r.get("away_score"))
        if hs is not None and as_ is not None and hs != as_:
            hw = 1 if hs > as_ else 0
            h_nv, _ = _novig_pair(r.get("home_ml"), r.get("away_ml"))
            if h_nv is None:
                h_nv = espn_client.safe_float(r.get("mkt_home_nv"))
            hp = espn_client.safe_float(r.get("home_win_prob"))
            hr = espn_client.safe_float(r.get("raw_home_win_prob"))
            if h_nv is not None and hp is not None:
                y_ml.append(hw)
                p_mkt_ml.append(h_nv)
                p_post_ml.append(hp)
            if hr is not None:
                y_ml_r.append(hw)
                p_raw_ml.append(hr)

        tot_ln = espn_client.safe_float(r.get("total_line"))
        if hs is not None and as_ is not None and tot_ln is not None and abs((hs + as_) - tot_ln) > 1e-6:
            ov = 1 if (hs + as_) > tot_ln else 0
            o_nv, _ = _novig_pair(r.get("over_odds"), r.get("under_odds"))
            if o_nv is None:
                o_nv = espn_client.safe_float(r.get("mkt_over_nv"))
            op = espn_client.safe_float(r.get("over_prob"))
            orr = espn_client.safe_float(r.get("raw_over_prob"))
            if o_nv is not None and op is not None:
                y_t.append(ov)
                p_mkt_t.append(o_nv)
                p_post_t.append(op)
            if orr is not None:
                y_t_r.append(ov)
                p_raw_t.append(orr)

        for cc in ("ml_clv_prob", "pl_clv_prob", "total_clv_prob"):
            cv = espn_client.safe_float(r.get(cc))
            if cv is not None:
                clvs.append(cv)

    out["ml_n"] = len(y_ml)
    out["ml_market_ll"] = _bce(y_ml, p_mkt_ml)
    out["ml_posted_ll"] = _bce(y_ml, p_post_ml)
    out["ml_raw_n"] = len(y_ml_r)
    out["ml_raw_ll"] = _bce(y_ml_r, p_raw_ml)

    out["tot_n"] = len(y_t)
    out["tot_market_ll"] = _bce(y_t, p_mkt_t)
    out["tot_posted_ll"] = _bce(y_t, p_post_t)
    out["tot_raw_n"] = len(y_t_r)
    out["tot_raw_ll"] = _bce(y_t_r, p_raw_t)

    if clvs:
        arr = np.array(clvs, dtype=float)
        out["clv_n"] = int(len(arr))
        out["avg_clv_pp"] = round(float(arr.mean() * 100.0), 2)
        out["beat_close_pct"] = round(float((arr > 0.0).mean() * 100.0), 1)
    return out


def compute_daily_pnl_series(log_df: pd.DataFrame) -> List[Dict[str, Any]]:
    if log_df is None or log_df.empty:
        return []
    graded = log_df[
        (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if graded.empty:
        return []
    graded["row_pnl"] = (
        pd.to_numeric(graded["ml_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["pl_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["total_pnl"], errors="coerce").fillna(0.0)
    )
    by_day = graded.groupby("game_date_et", as_index=False)["row_pnl"].sum().sort_values("game_date_et")
    cum = 0.0
    series: List[Dict[str, Any]] = []
    for _, r in by_day.iterrows():
        d_pnl = float(r["row_pnl"])
        cum += d_pnl
        series.append({"date_et": str(r["game_date_et"]), "daily_pnl": round(d_pnl, 2), "cum_pnl": round(cum, 2)})
    return series


def compute_performance_summary(
    log_df: pd.DataFrame, regime: Optional[str] = None
) -> Dict[str, Any]:
    if log_df is None or log_df.empty:
        graded = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    else:
        graded = log_df[
            (log_df["logged_game_state"].astype(str).str.lower() == "pre")
            & (log_df["final_state"] == "post")
        ].copy()
        if regime is not None and "regime" in graded.columns:
            graded = graded[graded["regime"].astype(str) == str(regime)].copy()

    ml = _summarize_market(graded, "ml_result", "ml_risk", "ml_pnl")
    pl = _summarize_market(graded, "pl_result", "pl_risk", "pl_pnl")
    tot = _summarize_market(graded, "total_result", "total_risk", "total_pnl")

    sw_w = sw_l = sw_p = 0
    sw_pnl = sw_risk = 0.0
    for res_c, risk_c, pnl_c, sw_c in [
        ("ml_result", "ml_risk", "ml_pnl", "ml_sweet"),
        ("pl_result", "pl_risk", "pl_pnl", "pl_sweet"),
        ("total_result", "total_risk", "total_pnl", "total_sweet"),
    ]:
        if graded.empty:
            continue
        sub = graded[(pd.to_numeric(graded[sw_c], errors="coerce").fillna(0) == 1) & graded[res_c].isin(["W", "L", "P"])]
        if not sub.empty:
            sw_w += int((sub[res_c] == "W").sum())
            sw_l += int((sub[res_c] == "L").sum())
            sw_p += int((sub[res_c] == "P").sum())
            sw_pnl += float(pd.to_numeric(sub[pnl_c], errors="coerce").fillna(0.0).sum())
            sw_risk += float(pd.to_numeric(sub[risk_c], errors="coerce").fillna(0.0).sum())

    sw_dec = sw_w + sw_l
    sweet = {
        "w": sw_w,
        "l": sw_l,
        "p": sw_p,
        "win_pct": round((100.0 * sw_w / sw_dec) if sw_dec > 0 else 0.0, 1),
        "pnl": round(sw_pnl, 2),
        "risk": round(sw_risk, 2),
        "roi": round((100.0 * sw_pnl / sw_risk) if sw_risk > 0 else 0.0, 1),
    }

    all_w, all_l, all_p = ml["w"] + pl["w"] + tot["w"], ml["l"] + pl["l"] + tot["l"], ml["p"] + pl["p"] + tot["p"]
    all_dec = all_w + all_l
    all_pnl = round(ml["pnl"] + pl["pnl"] + tot["pnl"], 2)
    all_risk = round(ml["risk"] + pl["risk"] + tot["risk"], 2)
    combined = {
        "w": all_w,
        "l": all_l,
        "p": all_p,
        "win_pct": round((100.0 * all_w / all_dec) if all_dec > 0 else 0.0, 1),
        "pnl": all_pnl,
        "risk": all_risk,
        "roi": round((100.0 * all_pnl / all_risk) if all_risk > 0 else 0.0, 1),
    }

    side_mae = total_mae = None
    if not graded.empty:
        lam_h = pd.to_numeric(graded["lambda_home"], errors="coerce")
        lam_a = pd.to_numeric(graded["lambda_away"], errors="coerce")
        reg_h = pd.to_numeric(graded["home_reg_goals"], errors="coerce")
        reg_a = pd.to_numeric(graded["away_reg_goals"], errors="coerce")
        v_side = lam_h.notna() & lam_a.notna() & reg_h.notna() & reg_a.notna()
        if v_side.any():
            side_mae = round(float(np.concatenate([np.abs(lam_h[v_side] - reg_h[v_side]), np.abs(lam_a[v_side] - reg_a[v_side])]).mean()), 3)

        lam_t = pd.to_numeric(graded["lambda_total"], errors="coerce")
        hs = pd.to_numeric(graded["home_score"], errors="coerce")
        as_ = pd.to_numeric(graded["away_score"], errors="coerce")
        v_tot = lam_t.notna() & hs.notna() & as_.notna()
        if v_tot.any():
            total_mae = round(float(np.abs(lam_t[v_tot] - (hs[v_tot] + as_[v_tot])).mean()), 3)

    return {
        "n_graded_games": int(len(graded)),
        "ml": ml,
        "pl": pl,
        "total": tot,
        "sweet": sweet,
        "combined": combined,
        "live_side_mae": side_mae,
        "live_total_mae": total_mae,
    }
