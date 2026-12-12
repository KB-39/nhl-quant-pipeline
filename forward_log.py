from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

import config
import espn_client

FORWARD_LOG_COLUMNS = [
    "game_id",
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
    "lambda_p1",
    "home_win_prob",
    "away_win_prob",
    "home_pl_prob",
    "away_pl_prob",
    "over_prob",
    "under_prob",
    "p1_over_prob",
    "p1_under_prob",
    "home_ml",
    "away_ml",
    "home_spread",
    "away_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "p1_total_line",
    "p1_over_odds",
    "p1_under_odds",
    "ml_pick",
    "ml_team",
    "ml_side",
    "ml_odds",
    "ml_prob",
    "ml_imp_prob",
    "ml_ev",
    "ml_sweet",
    "pl_pick",
    "pl_team",
    "pl_side",
    "pl_line",
    "pl_odds",
    "pl_prob",
    "pl_imp_prob",
    "pl_ev",
    "pl_sweet",
    "total_pick",
    "total_side",
    "total_odds",
    "total_prob",
    "total_imp_prob",
    "total_ev",
    "total_sweet",
    "p1_pick",
    "p1_odds",
    "p1_prob",
    "p1_imp_prob",
    "p1_ev",
    "final_state",
    "home_score",
    "away_score",
    "home_p1_goals",
    "away_p1_goals",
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
    "p1_result",
    "p1_risk",
    "p1_pnl",
]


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
        return df
    except Exception:
        return pd.DataFrame(columns=FORWARD_LOG_COLUMNS)


def _unit_risk_and_pnl(result: str, odds: Optional[int]) -> Tuple[float, float]:
    if result not in ("W", "L", "P"):
        return (0.0, 0.0)

    parsed_odds = espn_client.parse_american_odds(odds)
    if parsed_odds is None:
        parsed_odds = -110

    if parsed_odds < 0:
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


def _grade_row(row: Dict[str, Any], game_row: Dict[str, Any]) -> Dict[str, Any]:
    state = str(game_row.get("game_state") or "pre")
    row["final_state"] = state
    if state != "post":
        return row

    h_score = espn_client.safe_int(game_row.get("home_score"))
    a_score = espn_client.safe_int(game_row.get("away_score"))
    if h_score is None or a_score is None:
        return row

    row["home_score"] = h_score
    row["away_score"] = a_score
    row["home_p1_goals"] = espn_client.safe_int(game_row.get("home_p1_goals"))
    row["away_p1_goals"] = espn_client.safe_int(game_row.get("away_p1_goals"))
    row["home_reg_goals"] = espn_client.safe_int(game_row.get("home_reg_goals"))
    row["away_reg_goals"] = espn_client.safe_int(game_row.get("away_reg_goals"))
    row["is_ot_so"] = espn_client.safe_int(game_row.get("is_ot_so")) or 0

    # 1. Moneyline Grading
    ml_pick = str(row.get("ml_pick") or "PASS")
    if ml_pick != "PASS":
        ml_side = str(row.get("ml_side") or "").lower()
        ml_odds = espn_client.parse_american_odds(row.get("ml_odds"))
        if ml_odds is None:
            ml_odds = espn_client.parse_american_odds(
                game_row.get("home_ml") if ml_side == "home" else game_row.get("away_ml")
            )
            row["ml_odds"] = ml_odds
        if ml_side == "home":
            res = "W" if h_score > a_score else "L"
        elif ml_side == "away":
            res = "W" if a_score > h_score else "L"
        else:
            res = ""
        if res:
            risk, pnl = _unit_risk_and_pnl(res, ml_odds)
            row["ml_result"] = res
            row["ml_risk"] = risk
            row["ml_pnl"] = pnl
    else:
        row["ml_result"] = "PASS"
        row["ml_risk"] = 0.0
        row["ml_pnl"] = 0.0

    # 2. Puck Line Grading
    pl_pick = str(row.get("pl_pick") or "PASS")
    if pl_pick != "PASS":
        pl_side = str(row.get("pl_side") or "").lower()
        pl_line = espn_client.safe_float(row.get("pl_line"))
        pl_odds = espn_client.parse_american_odds(row.get("pl_odds"))
        if pl_odds is None:
            pl_odds = espn_client.parse_american_odds(
                game_row.get("home_spread_odds")
                if pl_side == "home"
                else game_row.get("away_spread_odds")
            )
            row["pl_odds"] = pl_odds

        if pl_line is not None and pl_side in ("home", "away"):
            margin = (h_score - a_score) if pl_side == "home" else (a_score - h_score)
            adj = margin + pl_line
            if adj > 1e-6:
                res = "W"
            elif adj < -1e-6:
                res = "L"
            else:
                res = "P"
            risk, pnl = _unit_risk_and_pnl(res, pl_odds)
            row["pl_result"] = res
            row["pl_risk"] = risk
            row["pl_pnl"] = pnl
    else:
        row["pl_result"] = "PASS"
        row["pl_risk"] = 0.0
        row["pl_pnl"] = 0.0

    # 3. Game Total Grading
    tot_pick = str(row.get("total_pick") or "PASS")
    if tot_pick != "PASS":
        tot_side = str(row.get("total_side") or "").upper()
        tot_line = espn_client.safe_float(row.get("total_line"))
        tot_odds = espn_client.parse_american_odds(row.get("total_odds"))
        if tot_odds is None:
            tot_odds = espn_client.parse_american_odds(
                game_row.get("over_odds")
                if tot_side == "OVER"
                else game_row.get("under_odds")
            )
            row["total_odds"] = tot_odds

        if tot_line is not None and tot_side in ("OVER", "UNDER"):
            official_tot = float(h_score + a_score)
            if tot_side == "OVER":
                if official_tot > tot_line + 1e-6:
                    res = "W"
                elif official_tot < tot_line - 1e-6:
                    res = "L"
                else:
                    res = "P"
            else:
                if official_tot < tot_line - 1e-6:
                    res = "W"
                elif official_tot > tot_line + 1e-6:
                    res = "L"
                else:
                    res = "P"
            risk, pnl = _unit_risk_and_pnl(res, tot_odds)
            row["total_result"] = res
            row["total_risk"] = risk
            row["total_pnl"] = pnl
    else:
        row["total_result"] = "PASS"
        row["total_risk"] = 0.0
        row["total_pnl"] = 0.0

    # 4. 1P Total Grading
    p1_pick = str(row.get("p1_pick") or "PASS")
    if p1_pick != "PASS":
        h_p1 = espn_client.safe_int(row.get("home_p1_goals"))
        a_p1 = espn_client.safe_int(row.get("away_p1_goals"))
        if h_p1 is not None and a_p1 is not None:
            actual_p1 = float(h_p1 + a_p1)
            p1_line = espn_client.safe_float(row.get("p1_total_line")) or config.P1_DEFAULT_LINE
            p1_side = "OVER" if "OVER" in p1_pick.upper() else "UNDER"
            p1_odds = espn_client.parse_american_odds(row.get("p1_over_odds" if p1_side == "OVER" else "p1_under_odds"))
            if p1_odds is None:
                p1_odds = -110
            row["p1_odds"] = p1_odds
            if p1_side == "OVER":
                if actual_p1 > p1_line + 1e-6:
                    res = "W"
                elif actual_p1 < p1_line - 1e-6:
                    res = "L"
                else:
                    res = "P"
            else:
                if actual_p1 < p1_line - 1e-6:
                    res = "W"
                elif actual_p1 > p1_line + 1e-6:
                    res = "L"
                else:
                    res = "P"
            risk, pnl = _unit_risk_and_pnl(res, p1_odds)
            row["p1_result"] = res
            row["p1_risk"] = risk
            row["p1_pnl"] = pnl
    else:
        row["p1_result"] = "PASS"
        row["p1_risk"] = 0.0
        row["p1_pnl"] = 0.0

    return row


def update_forward_log(
    proj_df: pd.DataFrame,
    games_df: pd.DataFrame,
) -> pd.DataFrame:
    config.ensure_directories()
    existing = _load_forward_log()
    now_utc = datetime.now(timezone.utc).isoformat()

    log_map: Dict[str, Dict[str, Any]] = {}
    if not existing.empty:
        for _, r in existing.iterrows():
            gid = str(r["game_id"])
            log_map[gid] = r.to_dict()

    if proj_df is not None and not proj_df.empty:
        for _, p in proj_df.iterrows():
            gid = str(p["game_id"])
            live_state = str(p.get("game_state") or "pre").lower()

            if live_state != "pre":
                continue

            rec: Dict[str, Any] = {col: pd.NA for col in FORWARD_LOG_COLUMNS}
            for col in FORWARD_LOG_COLUMNS:
                if col in p.index:
                    rec[col] = p[col]
            rec["logged_utc"] = now_utc
            rec["logged_game_state"] = "pre"
            rec["final_state"] = "pre"
            log_map[gid] = rec

    games_index: Dict[str, Dict[str, Any]] = {}
    if games_df is not None and not games_df.empty:
        for _, g in games_df.iterrows():
            games_index[str(g["game_id"])] = g.to_dict()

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


def _summarize_market(
    df: pd.DataFrame, res_col: str, risk_col: str, pnl_col: str
) -> Dict[str, Any]:
    if df.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}

    sub = df[df[res_col].isin(["W", "L", "P"])].copy()
    if sub.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}

    w = int((sub[res_col] == "W").sum())
    l = int((sub[res_col] == "L").sum())
    p = int((sub[res_col] == "P").sum())
    decided = w + l
    win_pct = (100.0 * w / decided) if decided > 0 else 0.0
    pnl = float(pd.to_numeric(sub[pnl_col], errors="coerce").fillna(0.0).sum())
    risk = float(pd.to_numeric(sub[risk_col], errors="coerce").fillna(0.0).sum())
    roi = (100.0 * pnl / risk) if risk > 0 else 0.0
    return {
        "w": w,
        "l": l,
        "p": p,
        "win_pct": round(win_pct, 1),
        "pnl": round(pnl, 2),
        "risk": round(risk, 2),
        "roi": round(roi, 1),
    }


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
        + pd.to_numeric(graded["p1_pnl"], errors="coerce").fillna(0.0)
    )
    by_day = (
        graded.groupby("game_date_et", as_index=False)["row_pnl"]
        .sum()
        .sort_values("game_date_et")
    )
    cum = 0.0
    series: List[Dict[str, Any]] = []
    for _, r in by_day.iterrows():
        d_pnl = float(r["row_pnl"])
        cum += d_pnl
        series.append(
            {
                "date_et": str(r["game_date_et"]),
                "daily_pnl": round(d_pnl, 2),
                "cum_pnl": round(cum, 2),
            }
        )
    return series


def compute_performance_summary(log_df: pd.DataFrame) -> Dict[str, Any]:
    if log_df is None or log_df.empty:
        graded = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    else:
        graded = log_df[
            (log_df["logged_game_state"].astype(str).str.lower() == "pre")
            & (log_df["final_state"] == "post")
        ].copy()

    ml = _summarize_market(graded, "ml_result", "ml_risk", "ml_pnl")
    pl = _summarize_market(graded, "pl_result", "pl_risk", "pl_pnl")
    tot = _summarize_market(graded, "total_result", "total_risk", "total_pnl")
    p1 = _summarize_market(graded, "p1_result", "p1_risk", "p1_pnl")

    sw_w = sw_l = sw_p = 0
    sw_pnl = sw_risk = 0.0
    for res_c, risk_c, pnl_c, sw_c in [
        ("ml_result", "ml_risk", "ml_pnl", "ml_sweet"),
        ("pl_result", "pl_risk", "pl_pnl", "pl_sweet"),
        ("total_result", "total_risk", "total_pnl", "total_sweet"),
    ]:
        if graded.empty:
            continue
        sw_mask = (
            (pd.to_numeric(graded[sw_c], errors="coerce").fillna(0) == 1)
            & graded[res_c].isin(["W", "L", "P"])
        )
        sub = graded[sw_mask]
        if not sub.empty:
            sw_w += int((sub[res_c] == "W").sum())
            sw_l += int((sub[res_c] == "L").sum())
            sw_p += int((sub[res_c] == "P").sum())
            sw_pnl += float(pd.to_numeric(sub[pnl_c], errors="coerce").fillna(0.0).sum())
            sw_risk += float(pd.to_numeric(sub[risk_c], errors="coerce").fillna(0.0).sum())

    sw_decided = sw_w + sw_l
    sweet = {
        "w": sw_w,
        "l": sw_l,
        "p": sw_p,
        "win_pct": round((100.0 * sw_w / sw_decided) if sw_decided > 0 else 0.0, 1),
        "pnl": round(sw_pnl, 2),
        "risk": round(sw_risk, 2),
        "roi": round((100.0 * sw_pnl / sw_risk) if sw_risk > 0 else 0.0, 1),
    }

    all_w = ml["w"] + pl["w"] + tot["w"] + p1["w"]
    all_l = ml["l"] + pl["l"] + tot["l"] + p1["l"]
    all_p = ml["p"] + pl["p"] + tot["p"] + p1["p"]
    all_dec = all_w + all_l
    all_pnl = round(ml["pnl"] + pl["pnl"] + tot["pnl"] + p1["pnl"], 2)
    all_risk = round(ml["risk"] + pl["risk"] + tot["risk"] + p1["risk"], 2)
    combined = {
        "w": all_w,
        "l": all_l,
        "p": all_p,
        "win_pct": round((100.0 * all_w / all_dec) if all_dec > 0 else 0.0, 1),
        "pnl": round(all_pnl, 2),
        "risk": round(all_risk, 2),
        "roi": round((100.0 * all_pnl / all_risk) if all_risk > 0 else 0.0, 1),
    }

    side_mae = None
    total_mae = None
    if not graded.empty:
        lam_h = pd.to_numeric(graded["lambda_home"], errors="coerce")
        lam_a = pd.to_numeric(graded["lambda_away"], errors="coerce")
        reg_h = pd.to_numeric(graded["home_reg_goals"], errors="coerce")
        reg_a = pd.to_numeric(graded["away_reg_goals"], errors="coerce")
        valid_side = lam_h.notna() & lam_a.notna() & reg_h.notna() & reg_a.notna()
        if valid_side.any():
            errs = np.concatenate(
                [
                    np.abs(lam_h[valid_side] - reg_h[valid_side]),
                    np.abs(lam_a[valid_side] - reg_a[valid_side]),
                ]
            )
            side_mae = round(float(errs.mean()), 3)

        lam_t = pd.to_numeric(graded["lambda_total"], errors="coerce")
        h_s = pd.to_numeric(graded["home_score"], errors="coerce")
        a_s = pd.to_numeric(graded["away_score"], errors="coerce")
        valid_tot = lam_t.notna() & h_s.notna() & a_s.notna()
        if valid_tot.any():
            total_mae = round(
                float(np.abs(lam_t[valid_tot] - (h_s[valid_tot] + a_s[valid_tot])).mean()),
                3,
            )

    return {
        "n_graded_games": int(len(graded)),
        "ml": ml,
        "pl": pl,
        "total": tot,
        "p1": p1,
        "sweet": sweet,
        "combined": combined,
        "live_side_mae": side_mae,
        "live_total_mae": total_mae,
    }
