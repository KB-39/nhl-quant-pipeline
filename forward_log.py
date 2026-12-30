from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import config
import espn_client

FORWARD_LOG_COLUMNS = [
    "game_id", "regime", "game_date_et", "commence_time_utc", "commence_time_ct",
    "logged_utc", "logged_game_state", "away_team", "home_team", "odds_provider",
    "lambda_home", "lambda_away", "lambda_total",
    "raw_home_win_prob", "raw_away_win_prob", "raw_home_pl_prob", "raw_away_pl_prob",
    "raw_over_prob", "raw_under_prob",
    "mkt_home_nv", "mkt_home_pl_nv", "mkt_over_nv",
    "mkt_source_ml", "mkt_source_pl", "mkt_source_tot",
    "home_win_prob", "away_win_prob", "home_pl_prob", "away_pl_prob", "over_prob", "under_prob",
    "home_ml", "away_ml", "home_spread", "away_spread", "home_spread_odds", "away_spread_odds",
    "total_line", "over_odds", "under_odds",
    "ml_pick", "ml_team", "ml_side", "ml_odds", "ml_prob", "ml_imp_prob", "ml_ev", "ml_sweet", "ml_stake",
    "ml_venue", "ml_exec_mode", "ml_contract", "ml_price", "ml_max_price", "ml_fee_c",
    "ml_taker_ev", "ml_maker_ev", "ml_min_odds", "ml_outlier",
    "pl_pick", "pl_team", "pl_side", "pl_line", "pl_odds", "pl_prob", "pl_imp_prob", "pl_ev", "pl_sweet", "pl_stake",
    "pl_venue", "pl_exec_mode", "pl_contract", "pl_price", "pl_max_price", "pl_fee_c",
    "pl_taker_ev", "pl_maker_ev", "pl_min_odds", "pl_outlier",
    "total_pick", "total_side", "total_odds", "total_prob", "total_imp_prob", "total_ev", "total_sweet", "total_stake",
    "total_venue", "total_exec_mode", "total_contract", "total_price", "total_max_price", "total_fee_c",
    "total_taker_ev", "total_maker_ev", "total_min_odds", "total_outlier",
    "ml_entry_utc", "ml_entry_side", "ml_entry_venue", "ml_entry_price", "ml_entry_odds", "ml_entry_nv", "ml_entry_mid", "ml_entry_stake",
    "pl_entry_utc", "pl_entry_side", "pl_entry_line", "pl_entry_venue", "pl_entry_price", "pl_entry_odds", "pl_entry_nv", "pl_entry_mid", "pl_entry_stake",
    "total_entry_utc", "total_entry_side", "total_entry_line", "total_entry_venue", "total_entry_price", "total_entry_odds", "total_entry_nv", "total_entry_mid", "total_entry_stake",
    "ml_clv_prob", "pl_clv_prob", "total_clv_prob",
    "ml_clv_mid", "pl_clv_mid", "total_clv_mid",
    "final_state", "home_score", "away_score", "home_reg_goals", "away_reg_goals", "is_ot_so",
    "ml_result", "ml_risk", "ml_pnl",
    "pl_result", "pl_risk", "pl_pnl",
    "total_result", "total_risk", "total_pnl",
]

SNAPSHOT_COLUMNS = [
    "snapshot_utc", "game_id", "game_date_et", "away_team", "home_team", "odds_provider",
    "away_goalie", "away_goalie_status", "home_goalie", "home_goalie_status",
    "home_ml", "away_ml", "home_spread", "home_spread_odds", "away_spread_odds",
    "total_line", "over_odds", "under_odds", "mkt_source_ml",
    "raw_home_win_prob", "home_win_prob", "mkt_home_nv",
    "raw_over_prob", "over_prob", "mkt_over_nv",
    "ml_pick", "ml_venue", "ml_exec_mode", "ml_price", "ml_stake", "ml_ev",
    "pl_pick", "pl_venue", "pl_exec_mode", "pl_price", "pl_stake", "pl_ev",
    "total_pick", "total_venue", "total_exec_mode", "total_price", "total_stake", "total_ev",
]

_SNAPSHOT_DIFF_KEYS = (
    "home_ml", "away_ml", "home_spread", "total_line", "mkt_home_nv", "mkt_over_nv",
    "away_goalie", "home_goalie", "ml_pick", "ml_price", "pl_pick", "pl_price", "total_pick", "total_price",
)
_ML_ENTRY_COLS = (
    "ml_entry_utc", "ml_entry_side", "ml_entry_venue", "ml_entry_price",
    "ml_entry_odds", "ml_entry_nv", "ml_entry_mid", "ml_entry_stake",
)
_PL_ENTRY_COLS = (
    "pl_entry_utc", "pl_entry_side", "pl_entry_line", "pl_entry_venue", "pl_entry_price",
    "pl_entry_odds", "pl_entry_nv", "pl_entry_mid", "pl_entry_stake",
)
_TOT_ENTRY_COLS = (
    "total_entry_utc", "total_entry_side", "total_entry_line", "total_entry_venue", "total_entry_price",
    "total_entry_odds", "total_entry_nv", "total_entry_mid", "total_entry_stake",
)


def _imp_prob(odds: Any) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    return abs(parsed) / (abs(parsed) + 100.0) if parsed < 0 else 100.0 / (parsed + 100.0)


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
    result: str, odds: Optional[int], stake: Optional[float] = None,
    venue: str = "", eff_cost: Optional[float] = None,
) -> Tuple[float, float]:
    """Exact net-of-fee P&L for exchange fills (KAL/PMUS), American odds for DK/legacy."""
    if result not in ("W", "L", "P"):
        return (0.0, 0.0)
    st_val = espn_client.safe_float(stake)
    c_val = espn_client.safe_float(eff_cost)
    if str(venue or "").upper() in ("KAL", "PMUS") and c_val is not None and 0.01 < c_val < 0.99:
        b = (1.0 - c_val) / c_val
        risk = st_val if (st_val is not None and st_val > 0.0) else 1.0
        win_profit = risk * b
    else:
        parsed_odds = espn_client.parse_american_odds(odds) or -110
        b = (100.0 / abs(parsed_odds)) if parsed_odds < 0 else (parsed_odds / 100.0)
        if st_val is not None and st_val > 0.0:
            risk, win_profit = st_val, st_val * b
        elif parsed_odds < 0:
            risk, win_profit = abs(parsed_odds) / 100.0, 1.0
        else:
            risk, win_profit = 1.0, parsed_odds / 100.0

    if result == "W":
        return (round(risk, 4), round(win_profit, 4))
    if result == "L":
        return (round(risk, 4), round(-risk, 4))
    return (round(risk, 4), 0.0)


def _has_entry(rec: Dict[str, Any], side_col: str) -> bool:
    return bool(espn_client.clean_str(rec.get(side_col)))


def _flip_side(side: str) -> str:
    s = espn_client.clean_str(side).lower()
    return "away" if s == "home" else ("home" if s == "away" else s)


def _side_nv_from_row(rec: Dict[str, Any], market: str, side: str) -> Optional[float]:
    if market == "ml":
        h_nv = espn_client.safe_float(rec.get("mkt_home_nv"))
        if h_nv is None:
            h_nv, _ = _novig_pair(rec.get("home_ml"), rec.get("away_ml"))
        if h_nv is None:
            return None
        return round(h_nv if side == "home" else (1.0 - h_nv), 4)
    if market == "pl":
        h_nv = espn_client.safe_float(rec.get("mkt_home_pl_nv"))
        if h_nv is None:
            h_nv, _ = _novig_pair(rec.get("home_spread_odds"), rec.get("away_spread_odds"))
        if h_nv is None:
            return None
        return round(h_nv if side == "home" else (1.0 - h_nv), 4)
    if market == "total":
        o_nv = espn_client.safe_float(rec.get("mkt_over_nv"))
        if o_nv is None:
            o_nv, _ = _novig_pair(rec.get("over_odds"), rec.get("under_odds"))
        if o_nv is None:
            return None
        return round(o_nv if side == "OVER" else (1.0 - o_nv), 4)
    return None


def _update_entry_freeze(
    rec: Dict[str, Any], prev: Optional[Dict[str, Any]], now_utc: str, swapped: bool
) -> None:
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

    if not _has_entry(rec, "ml_entry_side") and (espn_client.clean_str(rec.get("ml_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("ml_side")).lower()
        e_mid = _side_nv_from_row(rec, "ml", side)
        e_px = espn_client.safe_float(rec.get("ml_price"))
        e_nv = e_px if (e_px is not None and 0.01 <= e_px <= 0.99) else e_mid
        rec["ml_entry_utc"], rec["ml_entry_side"] = now_utc, side
        rec["ml_entry_venue"] = espn_client.clean_str(rec.get("ml_venue")) or "DK"
        rec["ml_entry_price"] = e_px
        rec["ml_entry_odds"] = espn_client.parse_american_odds(rec.get("ml_odds"))
        rec["ml_entry_nv"] = e_nv
        rec["ml_entry_mid"] = e_mid
        rec["ml_entry_stake"] = espn_client.safe_float(rec.get("ml_stake"))

    if not _has_entry(rec, "pl_entry_side") and (espn_client.clean_str(rec.get("pl_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("pl_side")).lower()
        e_mid = _side_nv_from_row(rec, "pl", side)
        e_px = espn_client.safe_float(rec.get("pl_price"))
        e_nv = e_px if (e_px is not None and 0.01 <= e_px <= 0.99) else e_mid
        rec["pl_entry_utc"], rec["pl_entry_side"] = now_utc, side
        rec["pl_entry_line"] = espn_client.safe_float(rec.get("pl_line"))
        rec["pl_entry_venue"] = espn_client.clean_str(rec.get("pl_venue")) or "DK"
        rec["pl_entry_price"] = e_px
        rec["pl_entry_odds"] = espn_client.parse_american_odds(rec.get("pl_odds"))
        rec["pl_entry_nv"] = e_nv
        rec["pl_entry_mid"] = e_mid
        rec["pl_entry_stake"] = espn_client.safe_float(rec.get("pl_stake"))

    if not _has_entry(rec, "total_entry_side") and (espn_client.clean_str(rec.get("total_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("total_side")).upper()
        e_mid = _side_nv_from_row(rec, "total", side)
        e_px = espn_client.safe_float(rec.get("total_price"))
        e_nv = e_px if (e_px is not None and 0.01 <= e_px <= 0.99) else e_mid
        rec["total_entry_utc"], rec["total_entry_side"] = now_utc, side
        rec["total_entry_line"] = espn_client.safe_float(rec.get("total_line"))
        rec["total_entry_venue"] = espn_client.clean_str(rec.get("total_venue")) or "DK"
        rec["total_entry_price"] = e_px
        rec["total_entry_odds"] = espn_client.parse_american_odds(rec.get("total_odds"))
        rec["total_entry_nv"] = e_nv
        rec["total_entry_mid"] = e_mid
        rec["total_entry_stake"] = espn_client.safe_float(rec.get("total_stake"))


def _compute_row_clv(row: Dict[str, Any]) -> None:
    if _has_entry(row, "ml_entry_side"):
        side = espn_client.clean_str(row.get("ml_entry_side")).lower()
        c_nv = _side_nv_from_row(row, "ml", side)
        e_nv = espn_client.safe_float(row.get("ml_entry_nv"))
        e_mid = espn_client.safe_float(row.get("ml_entry_mid"))
        if e_nv is not None and c_nv is not None:
            row["ml_clv_prob"] = round(c_nv - e_nv, 4)
        if e_mid is not None and c_nv is not None:
            row["ml_clv_mid"] = round(c_nv - e_mid, 4)

    if _has_entry(row, "pl_entry_side"):
        side = espn_client.clean_str(row.get("pl_entry_side")).lower()
        e_ln = espn_client.safe_float(row.get("pl_entry_line"))
        c_ln = espn_client.safe_float(row.get("pl_line"))
        if e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            c_nv = _side_nv_from_row(row, "pl", side)
            e_nv = espn_client.safe_float(row.get("pl_entry_nv"))
            e_mid = espn_client.safe_float(row.get("pl_entry_mid"))
            if e_nv is not None and c_nv is not None:
                row["pl_clv_prob"] = round(c_nv - e_nv, 4)
            if e_mid is not None and c_nv is not None:
                row["pl_clv_mid"] = round(c_nv - e_mid, 4)

    if _has_entry(row, "total_entry_side"):
        side = espn_client.clean_str(row.get("total_entry_side")).upper()
        e_ln = espn_client.safe_float(row.get("total_entry_line"))
        c_ln = espn_client.safe_float(row.get("total_line"))
        if e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            c_nv = _side_nv_from_row(row, "total", side)
            e_nv = espn_client.safe_float(row.get("total_entry_nv"))
            e_mid = espn_client.safe_float(row.get("total_entry_mid"))
            if e_nv is not None and c_nv is not None:
                row["total_clv_prob"] = round(c_nv - e_nv, 4)
            if e_mid is not None and c_nv is not None:
                row["total_clv_mid"] = round(c_nv - e_mid, 4)


def _append_odds_snapshots(proj_df: pd.DataFrame, now_utc: str) -> None:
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
        if prev is None or any(espn_client.clean_str(rec.get(k)) != espn_client.clean_str(prev.get(k)) for k in _SNAPSHOT_DIFF_KEYS):
            new_rows.append(rec)
    if new_rows:
        add_df = pd.DataFrame(new_rows)[SNAPSHOT_COLUMNS]
        combined = pd.concat([snaps[SNAPSHOT_COLUMNS], add_df], ignore_index=True) if not snaps.empty else add_df
        combined.to_csv(config.ODDS_SNAPSHOTS_CSV, index=False)


def _grade_row(row: Dict[str, Any], game_row: Dict[str, Any]) -> Dict[str, Any]:
    state = espn_client.clean_str(game_row.get("game_state") or "pre").lower()
    row["final_state"] = state
    if state != "post":
        return row
    h_score = espn_client.safe_int(game_row.get("home_score"))
    a_score = espn_client.safe_int(game_row.get("away_score"))
    if h_score is None or a_score is None:
        return row
    h_reg, a_reg = espn_client.safe_int(game_row.get("home_reg_goals")), espn_client.safe_int(game_row.get("away_reg_goals"))

    swapped = bool(
        espn_client.clean_str(row.get("home_team")) and espn_client.clean_str(row.get("away_team"))
        and espn_client.clean_str(row.get("home_team")) == espn_client.clean_str(game_row.get("away_team"))
        and espn_client.clean_str(row.get("away_team")) == espn_client.clean_str(game_row.get("home_team"))
    )
    if swapped:
        h_score, a_score = a_score, h_score
        h_reg, a_reg = a_reg, h_reg

    row["home_score"], row["away_score"] = h_score, a_score
    row["home_reg_goals"], row["away_reg_goals"] = h_reg, a_reg
    row["is_ot_so"] = espn_client.safe_int(game_row.get("is_ot_so")) or 0
    _compute_row_clv(row)

    # 1. Moneyline
    if (espn_client.clean_str(row.get("ml_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(row.get("ml_side")).lower()
        res = "W" if ((side == "home" and h_score > a_score) or (side == "away" and a_score > h_score)) else ("L" if side in ("home", "away") else "")
        if res:
            risk, pnl = _unit_risk_and_pnl(res, row.get("ml_odds"), row.get("ml_stake"), espn_client.clean_str(row.get("ml_venue")), row.get("ml_imp_prob"))
            row["ml_result"], row["ml_risk"], row["ml_pnl"] = res, risk, pnl
    else:
        row["ml_result"], row["ml_risk"], row["ml_pnl"] = "PASS", 0.0, 0.0

    # 2. Puck Line
    if (espn_client.clean_str(row.get("pl_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(row.get("pl_side")).lower()
        ln = espn_client.safe_float(row.get("pl_line"))
        if ln is not None and side in ("home", "away"):
            adj = ((h_score - a_score) if side == "home" else (a_score - h_score)) + ln
            res = "W" if adj > 1e-6 else ("L" if adj < -1e-6 else "P")
            risk, pnl = _unit_risk_and_pnl(res, row.get("pl_odds"), row.get("pl_stake"), espn_client.clean_str(row.get("pl_venue")), row.get("pl_imp_prob"))
            row["pl_result"], row["pl_risk"], row["pl_pnl"] = res, risk, pnl
    else:
        row["pl_result"], row["pl_risk"], row["pl_pnl"] = "PASS", 0.0, 0.0

    # 3. Total
    if (espn_client.clean_str(row.get("total_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(row.get("total_side")).upper()
        ln = espn_client.safe_float(row.get("total_line"))
        if ln is not None and side in ("OVER", "UNDER"):
            tot = float(h_score + a_score)
            res = ("W" if tot > ln + 1e-6 else ("L" if tot < ln - 1e-6 else "P")) if side == "OVER" else ("W" if tot < ln - 1e-6 else ("L" if tot > ln + 1e-6 else "P"))
            risk, pnl = _unit_risk_and_pnl(res, row.get("total_odds"), row.get("total_stake"), espn_client.clean_str(row.get("total_venue")), row.get("total_imp_prob"))
            row["total_result"], row["total_risk"], row["total_pnl"] = res, risk, pnl
    else:
        row["total_result"], row["total_risk"], row["total_pnl"] = "PASS", 0.0, 0.0
    return row


def update_forward_log(proj_df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    config.ensure_directories()
    existing = _load_forward_log()
    now_utc = datetime.now(timezone.utc).isoformat()
    log_map = {espn_client.clean_str(r["game_id"]): r.to_dict() for _, r in existing.iterrows() if espn_client.clean_str(r["game_id"])}

    if proj_df is not None and not proj_df.empty:
        _append_odds_snapshots(proj_df, now_utc)
        for _, p in proj_df.iterrows():
            gid = espn_client.clean_str(p["game_id"])
            if not gid or (espn_client.clean_str(p.get("game_state") or "pre").lower()) != "pre":
                continue
            prev = log_map.get(gid)
            rec = {col: (p[col] if col in p.index else pd.NA) for col in FORWARD_LOG_COLUMNS}
            rec["regime"] = espn_client.clean_str(rec.get("regime")) or config.REGIME_VERSION
            rec["logged_utc"], rec["logged_game_state"], rec["final_state"] = now_utc, "pre", "pre"
            swapped = bool(
                prev and espn_client.clean_str(prev.get("home_team")) == espn_client.clean_str(rec.get("away_team"))
                and espn_client.clean_str(prev.get("away_team")) == espn_client.clean_str(rec.get("home_team"))
            )
            _update_entry_freeze(rec, prev, now_utc, swapped)
            _compute_row_clv(rec)
            log_map[gid] = rec

    games_index = {espn_client.clean_str(g["game_id"]): g.to_dict() for _, g in games_df.iterrows() if espn_client.clean_str(g["game_id"])} if (games_df is not None and not games_df.empty) else {}
    for gid, rec in list(log_map.items()):
        if gid in games_index:
            log_map[gid] = _grade_row(rec, games_index[gid])

    if not log_map:
        out_df = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
        out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
        return out_df

    out_df = pd.DataFrame(list(log_map.values()))
    for col in FORWARD_LOG_COLUMNS:
        if col not in out_df.columns:
            out_df[col] = pd.NA
    out_df = out_df[FORWARD_LOG_COLUMNS].sort_values(by=["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)
    out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
    return out_df


def _summarize_market(df: pd.DataFrame, res_col: str, risk_col: str, pnl_col: str) -> Dict[str, Any]:
    if df.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    sub = df[df[res_col].isin(["W", "L", "P"])].copy()
    if sub.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    w, l, p = int((sub[res_col] == "W").sum()), int((sub[res_col] == "L").sum()), int((sub[res_col] == "P").sum())
    dec = w + l
    pnl = float(pd.to_numeric(sub[pnl_col], errors="coerce").fillna(0.0).sum())
    risk = float(pd.to_numeric(sub[risk_col], errors="coerce").fillna(0.0).sum())
    return {"w": w, "l": l, "p": p, "win_pct": round((100.0 * w / dec) if dec > 0 else 0.0, 1), "pnl": round(pnl, 2), "risk": round(risk, 2), "roi": round((100.0 * pnl / risk) if risk > 0 else 0.0, 1)}


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 0.005, 0.995)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _solve_best_w(y_list: List[int], p_raw_list: List[float], p_mkt_list: List[float], cur_w: float) -> Dict[str, Any]:
    n = len(y_list)
    if n == 0:
        return {"n": 0, "best_w": None, "best_ll": None, "raw_ll": None, "mkt_ll": None, "cur_ll": None}
    y = np.array(y_list, dtype=float)
    z_r = logit(np.clip(np.array(p_raw_list, dtype=float), 0.005, 0.995))
    z_m = logit(np.clip(np.array(p_mkt_list, dtype=float), 0.005, 0.995))
    best_w, best_ll = cur_w, 999.0
    for w in np.linspace(0.0, 1.0, 21):
        ll = _bce(y, expit((1.0 - w) * z_r + w * z_m))
        if ll < best_ll:
            best_ll, best_w = ll, float(w)
    return {
        "n": n,
        "best_w": round(best_w, 2),
        "best_ll": round(best_ll, 4),
        "raw_ll": round(_bce(y, expit(z_r)), 4),
        "mkt_ll": round(_bce(y, expit(z_m)), 4),
        "cur_ll": round(_bce(y, expit((1.0 - cur_w) * z_r + cur_w * z_m)), 4),
    }


def _pack_clv_stats(vals: List[float]) -> Tuple[int, Optional[float], Optional[float]]:
    if not vals:
        return (0, None, None)
    arr = np.array(vals, dtype=float)
    return (int(len(arr)), round(float(arr.mean() * 100.0), 2), round(float((arr > 0.0).mean() * 100.0), 1))


def _compute_audit_core(log_df: pd.DataFrame, regime: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ml_n": 0, "ml_market_ll": None, "ml_posted_ll": None, "ml_raw_ll": None, "ml_raw_n": 0,
        "tot_n": 0, "tot_market_ll": None, "tot_posted_ll": None, "tot_raw_ll": None, "tot_raw_n": 0,
        "clv_n": 0, "avg_clv_pp": None, "beat_close_pct": None,
        "mid_clv_n": 0, "avg_mid_clv_pp": None, "beat_mid_close_pct": None,
        "bet_clv_n": 0, "avg_bet_clv_pp": None, "beat_bet_close_pct": None,
        "bet_mid_clv_n": 0, "avg_bet_mid_clv_pp": None, "beat_bet_mid_close_pct": None,
        "opt_ml": {"n": 0, "best_w": None, "best_ll": None, "raw_ll": None, "mkt_ll": None, "cur_ll": None},
        "opt_tot": {"n": 0, "best_w": None, "best_ll": None, "raw_ll": None, "mkt_ll": None, "cur_ll": None},
    }
    if log_df is None or log_df.empty:
        return out
    graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")].copy()
    if regime is not None and "regime" in graded.columns:
        graded = graded[graded["regime"].astype(str) == str(regime)].copy()
    if graded.empty:
        return out

    y_ml, pm_ml, pp_ml, y_ml_r, pr_ml, pm_ml_r = [], [], [], [], [], []
    y_t, pm_t, pp_t, y_t_r, pr_t, pm_t_r = [], [], [], [], [], []
    clvs: List[float] = []
    mid_clvs: List[float] = []
    bet_clvs: List[float] = []
    bet_mid_clvs: List[float] = []

    for _, r in graded.iterrows():
        hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
        if hs is not None and as_ is not None and hs != as_:
            hw = 1 if hs > as_ else 0
            h_nv = espn_client.safe_float(r.get("mkt_home_nv"))
            if h_nv is None:
                h_nv, _ = _novig_pair(r.get("home_ml"), r.get("away_ml"))
            hp, hr = espn_client.safe_float(r.get("home_win_prob")), espn_client.safe_float(r.get("raw_home_win_prob"))
            if h_nv is not None and hp is not None:
                y_ml.append(hw); pm_ml.append(h_nv); pp_ml.append(hp)
            if h_nv is not None and hr is not None:
                y_ml_r.append(hw); pr_ml.append(hr); pm_ml_r.append(h_nv)

        tot_ln = espn_client.safe_float(r.get("total_line"))
        if hs is not None and as_ is not None and tot_ln is not None and abs((hs + as_) - tot_ln) > 1e-6:
            ov = 1 if (hs + as_) > tot_ln else 0
            o_nv = espn_client.safe_float(r.get("mkt_over_nv"))
            if o_nv is None:
                o_nv, _ = _novig_pair(r.get("over_odds"), r.get("under_odds"))
            op, orr = espn_client.safe_float(r.get("over_prob")), espn_client.safe_float(r.get("raw_over_prob"))
            if o_nv is not None and op is not None:
                y_t.append(ov); pm_t.append(o_nv); pp_t.append(op)
            if o_nv is not None and orr is not None:
                y_t_r.append(ov); pr_t.append(orr); pm_t_r.append(o_nv)

        for cc, cm, res_c, e_side_c, f_side_c in (
            ("ml_clv_prob", "ml_clv_mid", "ml_result", "ml_entry_side", "ml_side"),
            ("pl_clv_prob", "pl_clv_mid", "pl_result", "pl_entry_side", "pl_side"),
            ("total_clv_prob", "total_clv_mid", "total_result", "total_entry_side", "total_side"),
        ):
            cv = espn_client.safe_float(r.get(cc))
            mv = espn_client.safe_float(r.get(cm))
            rs = espn_client.clean_str(r.get(res_c))
            same_side = (
                bool(espn_client.clean_str(r.get(e_side_c)))
                and espn_client.clean_str(r.get(e_side_c)).lower() == espn_client.clean_str(r.get(f_side_c)).lower()
            )
            if cv is not None:
                clvs.append(cv)
                if rs in ("W", "L", "P") and same_side:
                    bet_clvs.append(cv)
            if mv is not None:
                mid_clvs.append(mv)
                if rs in ("W", "L", "P") and same_side:
                    bet_mid_clvs.append(mv)

    out["ml_n"] = len(y_ml)
    out["ml_market_ll"] = round(_bce(np.array(y_ml), np.array(pm_ml)), 4) if y_ml else None
    out["ml_posted_ll"] = round(_bce(np.array(y_ml), np.array(pp_ml)), 4) if y_ml else None
    out["ml_raw_n"] = len(y_ml_r)
    out["ml_raw_ll"] = round(_bce(np.array(y_ml_r), np.array(pr_ml)), 4) if y_ml_r else None
    out["opt_ml"] = _solve_best_w(y_ml_r, pr_ml, pm_ml_r, config.W_MKT_SIDE)

    out["tot_n"] = len(y_t)
    out["tot_market_ll"] = round(_bce(np.array(y_t), np.array(pm_t)), 4) if y_t else None
    out["tot_posted_ll"] = round(_bce(np.array(y_t), np.array(pp_t)), 4) if y_t else None
    out["tot_raw_n"] = len(y_t_r)
    out["tot_raw_ll"] = round(_bce(np.array(y_t_r), np.array(pr_t)), 4) if y_t_r else None
    out["opt_tot"] = _solve_best_w(y_t_r, pr_t, pm_t_r, config.W_MKT_TOTAL)

    out["clv_n"], out["avg_clv_pp"], out["beat_close_pct"] = _pack_clv_stats(clvs)
    out["mid_clv_n"], out["avg_mid_clv_pp"], out["beat_mid_close_pct"] = _pack_clv_stats(mid_clvs)
    out["bet_clv_n"], out["avg_bet_clv_pp"], out["beat_bet_close_pct"] = _pack_clv_stats(bet_clvs)
    out["bet_mid_clv_n"], out["avg_bet_mid_clv_pp"], out["beat_bet_mid_close_pct"] = _pack_clv_stats(bet_mid_clvs)
    return out


def compute_closing_line_audit(log_df: pd.DataFrame, regime: Optional[str] = None) -> Dict[str, Any]:
    out = _compute_audit_core(log_df, regime=regime)
    if regime is None:
        out["cur_regime"] = _compute_audit_core(log_df, regime=config.REGIME_VERSION)
    return out


def compute_daily_pnl_series(log_df: pd.DataFrame, regime: Optional[str] = None) -> List[Dict[str, Any]]:
    if log_df is None or log_df.empty:
        return []
    graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")].copy()
    if regime is not None and "regime" in graded.columns:
        graded = graded[graded["regime"].astype(str) == str(regime)].copy()
    if graded.empty:
        return []
    graded["row_pnl"] = (
        pd.to_numeric(graded["ml_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["pl_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["total_pnl"], errors="coerce").fillna(0.0)
    )
    by_day = graded.groupby("game_date_et", as_index=False)["row_pnl"].sum().sort_values("game_date_et")
    cum = 0.0
    series = []
    for _, r in by_day.iterrows():
        cum += float(r["row_pnl"])
        series.append({"date_et": str(r["game_date_et"]), "daily_pnl": round(float(r["row_pnl"]), 2), "cum_pnl": round(cum, 2)})
    return series


def compute_performance_summary(log_df: pd.DataFrame, regime: Optional[str] = None) -> Dict[str, Any]:
    if log_df is None or log_df.empty:
        graded = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    else:
        graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")].copy()
        if regime is not None and "regime" in graded.columns:
            graded = graded[graded["regime"].astype(str) == str(regime)].copy()

    ml = _summarize_market(graded, "ml_result", "ml_risk", "ml_pnl")
    pl = _summarize_market(graded, "pl_result", "pl_risk", "pl_pnl")
    tot = _summarize_market(graded, "total_result", "total_risk", "total_pnl")

    sw_w = sw_l = sw_p = 0
    sw_pnl = sw_risk = 0.0
    for res_c, risk_c, pnl_c, sw_c in (("ml_result", "ml_risk", "ml_pnl", "ml_sweet"), ("pl_result", "pl_risk", "pl_pnl", "pl_sweet"), ("total_result", "total_risk", "total_pnl", "total_sweet")):
        if graded.empty:
            continue
        sub = graded[(pd.to_numeric(graded[sw_c], errors="coerce").fillna(0) == 1) & graded[res_c].isin(["W", "L", "P"])]
        if not sub.empty:
            sw_w += int((sub[res_c] == "W").sum()); sw_l += int((sub[res_c] == "L").sum()); sw_p += int((sub[res_c] == "P").sum())
            sw_pnl += float(pd.to_numeric(sub[pnl_c], errors="coerce").fillna(0.0).sum())
            sw_risk += float(pd.to_numeric(sub[risk_c], errors="coerce").fillna(0.0).sum())

    sw_dec = sw_w + sw_l
    sweet = {"w": sw_w, "l": sw_l, "p": sw_p, "win_pct": round((100.0 * sw_w / sw_dec) if sw_dec > 0 else 0.0, 1), "pnl": round(sw_pnl, 2), "risk": round(sw_risk, 2), "roi": round((100.0 * sw_pnl / sw_risk) if sw_risk > 0 else 0.0, 1)}
    aw, al, ap = ml["w"] + pl["w"] + tot["w"], ml["l"] + pl["l"] + tot["l"], ml["p"] + pl["p"] + tot["p"]
    apnl, arisk = round(ml["pnl"] + pl["pnl"] + tot["pnl"], 2), round(ml["risk"] + pl["risk"] + tot["risk"], 2)
    combined = {"w": aw, "l": al, "p": ap, "win_pct": round((100.0 * aw / (aw + al)) if (aw + al) > 0 else 0.0, 1), "pnl": apnl, "risk": arisk, "roi": round((100.0 * apnl / arisk) if arisk > 0 else 0.0, 1)}

    side_mae = total_mae = None
    if not graded.empty:
        lh, la = pd.to_numeric(graded["lambda_home"], errors="coerce"), pd.to_numeric(graded["lambda_away"], errors="coerce")
        rh, ra = pd.to_numeric(graded["home_reg_goals"], errors="coerce"), pd.to_numeric(graded["away_reg_goals"], errors="coerce")
        vs = lh.notna() & la.notna() & rh.notna() & ra.notna()
        if vs.any():
            side_mae = round(float(np.concatenate([np.abs(lh[vs] - rh[vs]), np.abs(la[vs] - ra[vs])]).mean()), 3)
        lt = pd.to_numeric(graded["lambda_total"], errors="coerce")
        hs, as_ = pd.to_numeric(graded["home_score"], errors="coerce"), pd.to_numeric(graded["away_score"], errors="coerce")
        vt = lt.notna() & hs.notna() & as_.notna()
        if vt.any():
            total_mae = round(float(np.abs(lt[vt] - (hs[vt] + as_[vt])).mean()), 3)

    return {"n_graded_games": int(len(graded)), "ml": ml, "pl": pl, "total": tot, "sweet": sweet, "combined": combined, "live_side_mae": side_mae, "live_total_mae": total_mae}
