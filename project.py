from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import poisson

import config
import espn_client
import features
import goalies
import injuries
import model

# Lean thresholds (stricter 1P floor to prevent card flooding)
LEAN_EV_PL_MIN = 0.005
LEAN_EV_TOTAL_MIN = 0.005
LEAN_EV_ML_MIN = 0.005
LEAN_ML_MIN_WIN_PROB = 0.400
LEAN_EV_P1_MIN = 0.020          # +2.0% EV minimum for 1P leans
EV_EDGE_P1_MIN = 0.035          # +3.5% EV minimum for official 1P plays


def load_calibration_params() -> Dict[str, float]:
    defaults = {
        "margin_slope": 1.0,
        "margin_intercept": 0.0,
        "tau_tie_pull": 0.0,
        "eps_empty_net": 0.0,
        "w_logit_ml": 0.5,
        "temp_a": 0.0,
        "temp_b": 1.0,
        "tot_mean_shift": 0.0,
        "tot_platt_a": 0.0,
        "tot_platt_b": 1.0,
    }
    if not config.MODEL_META_JSON.exists():
        return defaults
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cal = meta.get("calibration") or {}
        return {
            "margin_slope": float(cal.get("margin_slope", 1.0)),
            "margin_intercept": float(cal.get("margin_intercept", 0.0)),
            "tau_tie_pull": float(cal.get("tau_tie_pull", 0.0)),
            "eps_empty_net": float(cal.get("eps_empty_net", 0.0)),
            "w_logit_ml": float(cal.get("w_logit_ml", 0.5)),
            "temp_a": float(cal.get("temp_a", 0.0)),
            "temp_b": float(cal.get("temp_b", 1.0)),
            "tot_mean_shift": float(cal.get("tot_mean_shift", 0.0)),
            "tot_platt_a": float(cal.get("tot_platt_a", 0.0)),
            "tot_platt_b": float(cal.get("tot_platt_b", 1.0)),
        }
    except Exception:
        return defaults


def american_to_implied_prob(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return abs(parsed) / (abs(parsed) + 100.0)
    return 100.0 / (parsed + 100.0)


def format_american(odds: Optional[int]) -> str:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return "N/A"
    return f"+{parsed}" if parsed > 0 else str(parsed)


def build_poisson_grid(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = config.POISSON_MAX_GOALS,
    tau_tie: Optional[float] = None,
    eps_en: Optional[float] = None,
) -> Dict[str, Any]:
    if tau_tie is None or eps_en is None:
        cal = load_calibration_params()
        tau = cal["tau_tie_pull"] if tau_tie is None else float(tau_tie)
        eps = cal["eps_empty_net"] if eps_en is None else float(eps_en)
    else:
        tau = float(tau_tie)
        eps = float(eps_en)

    k = np.arange(0, max_goals + 1)
    p_h = poisson.pmf(k, lambda_home)
    p_a = poisson.pmf(k, lambda_away)
    p_h = p_h / p_h.sum()
    p_a = p_a / p_a.sum()

    grid = np.outer(p_h, p_a)

    i_idx = k[:, None]
    j_idx = k[None, :]
    margin = i_idx - j_idx

    raw_h2p = float(grid[margin >= 2].sum())
    raw_a2p = float(grid[margin <= -2].sum())
    raw_h1 = float(grid[margin == 1].sum())
    raw_a1 = float(grid[margin == -1].sum())
    raw_tie = float(grid[margin == 0].sum())

    p_home_minus_1_5 = raw_h2p + eps * raw_h1
    p_away_minus_1_5 = raw_a2p + eps * raw_a1
    p_h1_cal = (1.0 - eps - tau) * raw_h1
    p_a1_cal = (1.0 - eps - tau) * raw_a1
    p_reg_tie = raw_tie + tau * (raw_h1 + raw_a1)

    p_reg_home = p_home_minus_1_5 + p_h1_cal
    p_reg_away = p_away_minus_1_5 + p_a1_cal

    reg_edge = p_reg_home - p_reg_away
    ot_home_share = float(np.clip(0.50 + config.OT_SKILL_TILT * reg_edge, 0.38, 0.62))

    home_win_prob = p_reg_home + ot_home_share * p_reg_tie
    away_win_prob = 1.0 - home_win_prob

    p_away_plus_1_5 = 1.0 - p_home_minus_1_5
    p_home_plus_1_5 = 1.0 - p_away_plus_1_5

    return {
        "grid": grid,
        "p_reg_home": p_reg_home,
        "p_reg_away": p_reg_away,
        "p_reg_tie": p_reg_tie,
        "home_win_prob": home_win_prob,
        "away_win_prob": away_win_prob,
        "p_home_minus_1_5": p_home_minus_1_5,
        "p_away_plus_1_5": p_away_plus_1_5,
        "p_away_minus_1_5": p_away_minus_1_5,
        "p_home_plus_1_5": p_home_plus_1_5,
        "tau": tau,
        "eps": eps,
    }


def puck_line_prob_for_spread(grid_info: Dict[str, Any], spread: float, is_home: bool) -> float:
    if abs(spread + 1.5) < 1e-6:
        return grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"]
    if abs(spread - 1.5) < 1e-6:
        return grid_info["p_home_plus_1_5"] if is_home else grid_info["p_away_plus_1_5"]

    grid = grid_info["grid"]
    n = grid.shape[0]
    k = np.arange(0, n)
    margin = (k[:, None] - k[None, :]) if is_home else (k[None, :] - k[:, None])

    if spread < 0:
        req_margin = math.floor(abs(spread)) + 1
        return float(grid[margin >= req_margin].sum())

    if spread < 1.0:
        return grid_info["home_win_prob"] if is_home else grid_info["away_win_prob"]
    opp_req = math.floor(spread) + 1
    return 1.0 - float(grid[margin <= -opp_req].sum())


def discrete_total_probs(
    lambda_total: float,
    book_total: float,
    platt_a: Optional[float] = None,
    platt_b: Optional[float] = None,
    max_total: int = 25,
) -> Dict[str, float]:
    if platt_a is None or platt_b is None:
        cal = load_calibration_params()
        pa = cal["tot_platt_a"] if platt_a is None else float(platt_a)
        pb = cal["tot_platt_b"] if platt_b is None else float(platt_b)
    else:
        pa = float(platt_a)
        pb = float(platt_b)

    t = np.arange(0, max_total + 1)
    mu_c = float(max(lambda_total, 1.0))
    pmf = poisson.pmf(t, mu_c)
    pmf = pmf / pmf.sum()

    p_over_raw = float(pmf[t > book_total + 1e-9].sum())
    p_under_raw = float(pmf[t < book_total - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_total) <= 1e-9].sum())

    decisive = p_over_raw + p_under_raw
    if decisive > 1e-9:
        p_over_nopush_raw = min(max(p_over_raw / decisive, 0.005), 0.995)
        p_over_cal = float(expit(pa + pb * logit(p_over_nopush_raw)))
        p_over_cal = float(np.clip(p_over_cal, 0.01, 0.99))
        p_under_cal = 1.0 - p_over_cal
    else:
        p_over_cal = 0.5
        p_under_cal = 0.5

    return {
        "p_over_raw": p_over_raw,
        "p_under_raw": p_under_raw,
        "p_push": p_push,
        "over_prob": p_over_cal,
        "under_prob": p_under_cal,
    }


def discrete_p1_total_probs(
    lambda_total: float,
    book_p1: float = config.P1_DEFAULT_LINE,
    max_goals: int = 10,
) -> Dict[str, float]:
    lambda_p1 = float(config.P1_SHARE_OF_REG * lambda_total)
    t = np.arange(0, max_goals + 1)
    pmf = poisson.pmf(t, lambda_p1)
    pmf = pmf / pmf.sum()

    p_over = float(pmf[t > book_p1 + 1e-9].sum())
    p_under = float(pmf[t < book_p1 - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_p1) <= 1e-9].sum())

    decisive = p_over + p_under
    if decisive > 1e-9:
        p_over_nopush = p_over / decisive
        p_under_nopush = p_under / decisive
    else:
        p_over_nopush = 0.5
        p_under_nopush = 0.5

    return {
        "lambda_p1": round(lambda_p1, 3),
        "over_prob": p_over_nopush,
        "under_prob": p_under_nopush,
        "p_push": p_push,
    }


def _evaluate_matchup_markets(
    row: pd.Series,
    lambda_home: float,
    lambda_away: float,
    lambda_total: float,
    tau: float,
    eps: float,
    platt_a: float,
    platt_b: float,
    blended_home_win_prob: Optional[float] = None,
) -> Dict[str, Any]:
    home = str(row["home_team"])
    away = str(row["away_team"])

    grid_info = build_poisson_grid(lambda_home, lambda_away, tau_tie=tau, eps_en=eps)
    home_win_prob = (
        float(np.clip(blended_home_win_prob, 0.02, 0.98))
        if blended_home_win_prob is not None
        else grid_info["home_win_prob"]
    )
    away_win_prob = 1.0 - home_win_prob

    # 1. Moneyline
    home_ml = espn_client.parse_american_odds(row.get("home_ml"))
    away_ml = espn_client.parse_american_odds(row.get("away_ml"))
    home_ml_imp = american_to_implied_prob(home_ml)
    away_ml_imp = american_to_implied_prob(away_ml)

    home_ml_ev = (home_win_prob - home_ml_imp) if home_ml_imp is not None else None
    away_ml_ev = (away_win_prob - away_ml_imp) if away_ml_imp is not None else None

    ml_candidates: List[Tuple[float, str, str, int, float, float]] = []
    ml_lean_candidates: List[Tuple[float, str]] = []

    for ev_val, t_abbr, side_nm, odds_v, m_prob, imp_p in [
        (home_ml_ev, home, "home", home_ml, home_win_prob, home_ml_imp or 0.0),
        (away_ml_ev, away, "away", away_ml, away_win_prob, away_ml_imp or 0.0),
    ]:
        if ev_val is None or odds_v is None:
            continue
        if ev_val >= config.EV_EDGE_ML_MIN and m_prob >= config.ML_MIN_WIN_PROB:
            ml_candidates.append((ev_val, t_abbr, side_nm, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_EV_ML_MIN and m_prob >= LEAN_ML_MIN_WIN_PROB:
            ml_lean_candidates.append((ev_val, f"{t_abbr} ML ({format_american(odds_v)})"))

    if ml_candidates:
        ml_candidates.sort(key=lambda x: x[0], reverse=True)
        ml_ev, ml_team, ml_side, ml_odds, ml_prob, ml_imp = ml_candidates[0]
        ml_pick = f"{ml_team} ML ({format_american(ml_odds)})"
        ml_sweet = int(ml_ev >= config.SWEET_SPOT_EV_MIN)
        ml_lean, ml_lean_ev = "", None
    else:
        ml_pick = "PASS"
        ml_team, ml_side, ml_odds, ml_prob, ml_imp, ml_ev, ml_sweet = (
            "",
            "",
            None,
            max(home_win_prob, away_win_prob),
            None,
            max([v for v in (home_ml_ev, away_ml_ev) if v is not None], default=None),
            0,
        )
        if ml_lean_candidates:
            ml_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            ml_lean_ev, ml_lean = ml_lean_candidates[0]
        else:
            ml_lean, ml_lean_ev = "", None

    # 2. Puck Line
    home_spread = espn_client.safe_float(row.get("home_spread"))
    away_spread = espn_client.safe_float(row.get("away_spread"))
    if home_spread is not None and away_spread is None:
        away_spread = round(-home_spread, 2)
    elif away_spread is not None and home_spread is None:
        home_spread = round(-away_spread, 2)

    home_sp_odds = espn_client.parse_american_odds(row.get("home_spread_odds"))
    away_sp_odds = espn_client.parse_american_odds(row.get("away_spread_odds"))

    home_pl_prob = (
        puck_line_prob_for_spread(grid_info, home_spread, is_home=True)
        if home_spread is not None
        else grid_info["p_home_minus_1_5"]
    )
    away_pl_prob = (
        puck_line_prob_for_spread(grid_info, away_spread, is_home=False)
        if away_spread is not None
        else grid_info["p_away_plus_1_5"]
    )

    home_pl_imp = american_to_implied_prob(home_sp_odds)
    away_pl_imp = american_to_implied_prob(away_sp_odds)
    home_pl_ev = (home_pl_prob - home_pl_imp) if home_pl_imp is not None else None
    away_pl_ev = (away_pl_prob - away_pl_imp) if away_pl_imp is not None else None

    pl_candidates: List[Tuple[float, str, str, float, int, float, float]] = []
    pl_lean_candidates: List[Tuple[float, str]] = []

    for ev_val, t_abbr, side_nm, sp_ln, odds_v, m_prob, imp_p in [
        (home_pl_ev, home, "home", home_spread, home_sp_odds, home_pl_prob, home_pl_imp or 0.0),
        (away_pl_ev, away, "away", away_spread, away_sp_odds, away_pl_prob, away_pl_imp or 0.0),
    ]:
        if ev_val is None or sp_ln is None or odds_v is None:
            continue
        sign_str = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
        label = f"{t_abbr} {sign_str} ({format_american(odds_v)})"
        if ev_val >= config.EV_EDGE_PL_MIN:
            pl_candidates.append((ev_val, t_abbr, side_nm, sp_ln, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_EV_PL_MIN:
            pl_lean_candidates.append((ev_val, label))

    if pl_candidates:
        pl_candidates.sort(key=lambda x: x[0], reverse=True)
        pl_ev, pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp = pl_candidates[0]
        pl_sign = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
        pl_pick = f"{pl_team} {pl_sign} ({format_american(pl_odds)})"
        pl_sweet = int(pl_ev >= config.SWEET_SPOT_EV_MIN)
        pl_lean, pl_lean_ev = "", None
    else:
        pl_pick = "PASS"
        pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp, pl_ev, pl_sweet = (
            "",
            "",
            home_spread,
            None,
            None,
            None,
            max([v for v in (home_pl_ev, away_pl_ev) if v is not None], default=None),
            0,
        )
        if pl_lean_candidates:
            pl_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            pl_lean_ev, pl_lean = pl_lean_candidates[0]
        else:
            pl_lean, pl_lean_ev = "", None

    # 3. Game Totals
    total_line = espn_client.safe_float(row.get("total_line"))
    over_odds = espn_client.parse_american_odds(row.get("over_odds"))
    under_odds = espn_client.parse_american_odds(row.get("under_odds"))

    if total_line is not None:
        tot_probs = discrete_total_probs(lambda_total, total_line, platt_a=platt_a, platt_b=platt_b)
        over_prob = tot_probs["over_prob"]
        under_prob = tot_probs["under_prob"]
        push_prob = tot_probs["p_push"]
    else:
        tot_probs = discrete_total_probs(lambda_total, 6.0, platt_a=platt_a, platt_b=platt_b)
        over_prob = tot_probs["over_prob"]
        under_prob = tot_probs["under_prob"]
        push_prob = tot_probs["p_push"]

    over_imp = american_to_implied_prob(over_odds)
    under_imp = american_to_implied_prob(under_odds)
    over_ev = (over_prob - over_imp) if (total_line is not None and over_imp is not None) else None
    under_ev = (under_prob - under_imp) if (total_line is not None and under_imp is not None) else None

    tot_candidates: List[Tuple[float, str, float, int, float, float]] = []
    tot_lean_candidates: List[Tuple[float, str]] = []

    for ev_val, side_nm, odds_v, m_prob, imp_p in [
        (over_ev, "OVER", over_odds, over_prob, over_imp or 0.0),
        (under_ev, "UNDER", under_odds, under_prob, under_imp or 0.0),
    ]:
        if ev_val is None or total_line is None or odds_v is None:
            continue
        label = f"{side_nm} {total_line:g} ({format_american(odds_v)})"
        if ev_val >= config.EV_EDGE_TOTAL_MIN:
            tot_candidates.append((ev_val, side_nm, total_line, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_EV_TOTAL_MIN:
            tot_lean_candidates.append((ev_val, label))

    if tot_candidates:
        tot_candidates.sort(key=lambda x: x[0], reverse=True)
        tot_ev, tot_side, tot_ln, tot_odds, tot_prob, tot_imp = tot_candidates[0]
        tot_pick = f"{tot_side} {tot_ln:g} ({format_american(tot_odds)})"
        tot_sweet = int(tot_ev >= config.SWEET_SPOT_EV_MIN)
        tot_lean, tot_lean_ev = "", None
    else:
        tot_pick = "PASS"
        tot_side, tot_ln, tot_odds, tot_prob, tot_imp, tot_ev, tot_sweet = (
            "",
            total_line,
            None,
            None,
            None,
            max([v for v in (over_ev, under_ev) if v is not None], default=None),
            0,
        )
        if tot_lean_candidates:
            tot_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            tot_lean_ev, tot_lean = tot_lean_candidates[0]
        else:
            tot_lean, tot_lean_ev = "", None

    # 4. 1st Period Totals (Strict +3.5% EV threshold to prevent card flooding)
    p1_line = espn_client.safe_float(row.get("p1_total_line")) or config.P1_DEFAULT_LINE
    p1_over_odds = espn_client.parse_american_odds(row.get("p1_over_odds")) or -110
    p1_under_odds = espn_client.parse_american_odds(row.get("p1_under_odds")) or -110

    p1_probs = discrete_p1_total_probs(lambda_total, p1_line)
    p1_lambda = p1_probs["lambda_p1"]
    p1_over_prob = p1_probs["over_prob"]
    p1_under_prob = p1_probs["under_prob"]

    p1_over_imp = american_to_implied_prob(p1_over_odds) or 0.5238
    p1_under_imp = american_to_implied_prob(p1_under_odds) or 0.5238
    p1_over_ev = p1_over_prob - p1_over_imp
    p1_under_ev = p1_under_prob - p1_under_imp

    p1_candidates: List[Tuple[float, str, float, int, float, float]] = []
    p1_lean_candidates: List[Tuple[float, str]] = []

    for ev_val, side_nm, odds_v, m_prob, imp_p in [
        (p1_over_ev, "1P OVER", p1_over_odds, p1_over_prob, p1_over_imp),
        (p1_under_ev, "1P UNDER", p1_under_odds, p1_under_prob, p1_under_imp),
    ]:
        label = f"{side_nm} {p1_line:g} ({format_american(odds_v)})"
        if ev_val >= EV_EDGE_P1_MIN:
            p1_candidates.append((ev_val, side_nm, p1_line, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_EV_P1_MIN:
            p1_lean_candidates.append((ev_val, label))

    if p1_candidates:
        p1_candidates.sort(key=lambda x: x[0], reverse=True)
        p1_ev, p1_side, p1_ln, p1_odds, p1_prob, p1_imp = p1_candidates[0]
        p1_pick = f"{p1_side} {p1_ln:g} ({format_american(p1_odds)})"
        p1_lean, p1_lean_ev = "", None
    else:
        p1_pick = "PASS"
        if p1_lean_candidates:
            p1_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            p1_lean_ev, p1_lean = p1_lean_candidates[0]
        else:
            p1_lean, p1_lean_ev = "", None

    return {
        "lambda_home": round(lambda_home, 3),
        "lambda_away": round(lambda_away, 3),
        "lambda_total": round(lambda_total, 3),
        "lambda_p1": p1_lambda,
        "p1_over_prob": round(p1_over_prob, 4),
        "p1_under_prob": round(p1_under_prob, 4),
        "reg_tie_prob": round(grid_info["p_reg_tie"], 4),
        "home_win_prob": round(home_win_prob, 4),
        "away_win_prob": round(away_win_prob, 4),
        "home_pl_prob": round(home_pl_prob, 4),
        "away_pl_prob": round(away_pl_prob, 4),
        "p_home_minus_1_5": round(grid_info["p_home_minus_1_5"], 4),
        "p_away_minus_1_5": round(grid_info["p_away_minus_1_5"], 4),
        "over_prob": round(over_prob, 4),
        "under_prob": round(under_prob, 4),
        "total_push_prob": round(push_prob, 4),
        "home_ml": home_ml,
        "away_ml": away_ml,
        "home_spread": home_spread,
        "away_spread": away_spread,
        "home_spread_odds": home_sp_odds,
        "away_spread_odds": away_sp_odds,
        "total_line": total_line,
        "over_odds": over_odds,
        "under_odds": under_odds,
        "p1_total_line": p1_line,
        "p1_over_odds": p1_over_odds,
        "p1_under_odds": p1_under_odds,
        "ml_pick": ml_pick,
        "ml_team": ml_team,
        "ml_side": ml_side,
        "ml_odds": ml_odds,
        "ml_prob": round(ml_prob, 4) if ml_prob is not None else None,
        "ml_imp_prob": round(ml_imp, 4) if ml_imp is not None else None,
        "ml_ev": round(ml_ev, 4) if ml_ev is not None else None,
        "ml_sweet": ml_sweet,
        "ml_lean": ml_lean,
        "ml_lean_ev": round(ml_lean_ev, 4) if ml_lean_ev is not None else None,
        "pl_pick": pl_pick,
        "pl_team": pl_team,
        "pl_side": pl_side,
        "pl_line": pl_line,
        "pl_odds": pl_odds,
        "pl_prob": round(pl_prob, 4) if pl_prob is not None else None,
        "pl_imp_prob": round(pl_imp, 4) if pl_imp is not None else None,
        "pl_ev": round(pl_ev, 4) if pl_ev is not None else None,
        "pl_sweet": pl_sweet,
        "pl_lean": pl_lean,
        "pl_lean_ev": round(pl_lean_ev, 4) if pl_lean_ev is not None else None,
        "total_pick": tot_pick,
        "total_side": tot_side,
        "total_odds": tot_odds,
        "total_prob": round(tot_prob, 4) if tot_prob is not None else None,
        "total_imp_prob": round(tot_imp, 4) if tot_imp is not None else None,
        "total_ev": round(tot_ev, 4) if tot_ev is not None else None,
        "total_sweet": tot_sweet,
        "total_lean": tot_lean,
        "total_lean_ev": round(tot_lean_ev, 4) if tot_lean_ev is not None else None,
        "p1_pick": p1_pick,
        "p1_odds": p1_over_odds if "OVER" in p1_pick.upper() else p1_under_odds,
        "p1_prob": round(p1_over_prob if "OVER" in p1_pick.upper() else p1_under_prob, 4),
        "p1_imp_prob": round(p1_over_imp if "OVER" in p1_pick.upper() else p1_under_imp, 4),
        "p1_ev": round(p1_over_ev if "OVER" in p1_pick.upper() else p1_under_ev, 4) if p1_pick != "PASS" else None,
        "p1_lean": p1_lean,
        "p1_lean_ev": round(p1_lean_ev, 4) if p1_lean_ev is not None else None,
    }


def project_slate(
    feat_df: pd.DataFrame,
    target_date_et: str,
    use_dailyfaceoff: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    slate = feat_df[feat_df["game_date_et"].astype(str) == str(target_date_et)].copy()
    if slate.empty:
        return pd.DataFrame(), {}

    slate = slate.sort_values(
        by=["commence_time_utc", "game_id"], ascending=[True, True]
    ).reset_index(drop=True)

    unified_goal_pipe, _, model_total, model_ml = model.load_models()
    cal = load_calibration_params()

    b2b_teams: Dict[str, bool] = {}
    for _, r in slate.iterrows():
        b2b_teams[str(r["home_team"])] = bool(float(r.get("home_is_b2b", 0.0)) >= 0.5)
        b2b_teams[str(r["away_team"])] = bool(float(r.get("away_is_b2b", 0.0)) >= 0.5)

    inj_report = injuries.compute_team_injury_report(target_date_et, b2b_teams=b2b_teams)
    goalie_map = goalies.resolve_slate_goalies(
        slate, target_date_et, inj_report, use_dailyfaceoff=use_dailyfaceoff
    )

    X_home = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
    X_away = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
    X_tot = features.get_total_feature_matrix(slate)[model.TOTAL_TRAIN_COLS].copy()

    for idx, row in slate.iterrows():
        home = str(row["home_team"])
        away = str(row["away_team"])
        h_sv = float((goalie_map.get(home) or {}).get("goalie_sv_pct", 0.902))
        a_sv = float((goalie_map.get(away) or {}).get("goalie_sv_pct", 0.902))
        X_home.loc[idx, "def_goalie_sv_pct"] = a_sv
        X_away.loc[idx, "def_goalie_sv_pct"] = h_sv
        X_tot.loc[idx, "tot_goalie_sv_combined"] = h_sv + a_sv

    Xh_u = X_home.copy()
    Xh_u["is_home"] = 1.0
    Xa_u = X_away.copy()
    Xa_u["is_home"] = 0.0
    X_diff = (X_home - X_away).astype(float)

    raw_lam_h = unified_goal_pipe.predict(Xh_u)
    raw_lam_a = unified_goal_pipe.predict(Xa_u)
    raw_lam_t = model_total.predict(X_tot)
    p_logit_ml = model_ml.predict_proba(X_diff)[:, 1]

    w_log = cal["w_logit_ml"]
    t_a = cal["temp_a"]
    t_b = cal["temp_b"]
    proj_rows: List[Dict[str, Any]] = []

    for idx, row in slate.iterrows():
        home = str(row["home_team"])
        away = str(row["away_team"])

        h_inj = inj_report.get(home, {})
        a_inj = inj_report.get(away, {})
        h_g = goalie_map.get(home, {})
        a_g = goalie_map.get(away, {})

        h_off_loss = float(h_inj.get("off_loss", 0.0))
        h_def_loss = float(h_inj.get("def_loss", 0.0))
        a_off_loss = float(a_inj.get("off_loss", 0.0))
        a_def_loss = float(a_inj.get("def_loss", 0.0))

        h_goalie_adj = float(h_g.get("goalie_ga_adj", 0.0))
        a_goalie_adj = float(a_g.get("goalie_ga_adj", 0.0))

        rh_base = float(raw_lam_h[idx])
        ra_base = float(raw_lam_a[idx])
        lam_sum = rh_base + ra_base
        cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (rh_base - ra_base)
        cal_h_base = float(np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        cal_a_base = float(np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))

        lam_h = float(
            np.clip(
                cal_h_base - h_off_loss + a_def_loss + a_goalie_adj,
                config.MIN_EXPECTED_GOALS,
                config.MAX_EXPECTED_GOALS,
            )
        )
        lam_a = float(
            np.clip(
                cal_a_base - a_off_loss + h_def_loss + h_goalie_adj,
                config.MIN_EXPECTED_GOALS,
                config.MAX_EXPECTED_GOALS,
            )
        )
        lam_t = float(
            np.clip(
                float(raw_lam_t[idx])
                + cal["tot_mean_shift"]
                - 0.50 * (h_off_loss + a_off_loss)
                + (h_def_loss + a_def_loss)
                + (h_goalie_adj + a_goalie_adj),
                3.50,
                9.50,
            )
        )

        base_grid = build_poisson_grid(
            cal_h_base, cal_a_base, tau_tie=cal["tau_tie_pull"], eps_en=cal["eps_empty_net"]
        )
        adj_grid = build_poisson_grid(
            lam_h, lam_a, tau_tie=cal["tau_tie_pull"], eps_en=cal["eps_empty_net"]
        )
        raw_blend = float(np.clip(w_log * float(p_logit_ml[idx]) + (1.0 - w_log) * base_grid["home_win_prob"], 0.01, 0.99))
        temp_cal_prob = float(np.clip(expit(t_a + t_b * logit(raw_blend)), 0.02, 0.98))
        live_delta = adj_grid["home_win_prob"] - base_grid["home_win_prob"]
        blended_home_ml = float(np.clip(temp_cal_prob + live_delta, 0.02, 0.98))

        mkt = _evaluate_matchup_markets(
            row,
            lam_h,
            lam_a,
            lam_t,
            cal["tau_tie_pull"],
            cal["eps_empty_net"],
            cal["tot_platt_a"],
            cal["tot_platt_b"],
            blended_home_win_prob=blended_home_ml,
        )

        proj_rows.append(
            {
                "game_id": str(row["game_id"]),
                "game_date_et": str(row["game_date_et"]),
                "commence_time_utc": str(row.get("commence_time_utc") or ""),
                "commence_time_ct": str(row.get("commence_time_ct") or "TBD CT"),
                "game_state": str(row.get("game_state") or "pre"),
                "status_desc": str(row.get("status_desc") or ""),
                "home_score": espn_client.safe_int(row.get("home_score")),
                "away_score": espn_client.safe_int(row.get("away_score")),
                "home_p1_goals": espn_client.safe_int(row.get("home_p1_goals")),
                "away_p1_goals": espn_client.safe_int(row.get("away_p1_goals")),
                "is_ot_so": espn_client.safe_int(row.get("is_ot_so")) or 0,
                "away_team": away,
                "home_team": home,
                "odds_provider": str(row.get("odds_provider") or ""),
                "away_goalie": str(a_g.get("goalie_short") or "TBD"),
                "away_goalie_status": str(a_g.get("goalie_status") or "Projected"),
                "away_goalie_icon": str(a_g.get("status_icon") or "🔄"),
                "away_goalie_sv": float(a_g.get("goalie_sv_pct", 0.902)),
                "away_goalie_gsax": float(a_g.get("goalie_gsax_60", 0.0)),
                "away_goalie_adj": a_goalie_adj,
                "home_goalie": str(h_g.get("goalie_short") or "TBD"),
                "home_goalie_status": str(h_g.get("goalie_status") or "Projected"),
                "home_goalie_icon": str(h_g.get("status_icon") or "🔄"),
                "home_goalie_sv": float(h_g.get("goalie_sv_pct", 0.902)),
                "home_goalie_gsax": float(h_g.get("goalie_gsax_60", 0.0)),
                "home_goalie_adj": h_goalie_adj,
                "raw_lambda_home": round(rh_base, 3),
                "raw_lambda_away": round(ra_base, 3),
                "raw_lambda_total": round(float(raw_lam_t[idx]), 3),
                "home_inj_off": round(h_off_loss, 3),
                "home_inj_def": round(h_def_loss, 3),
                "away_inj_off": round(a_off_loss, 3),
                "away_inj_def": round(a_def_loss, 3),
                "home_is_b2b": int(float(row.get("home_is_b2b", 0.0)) >= 0.5),
                "away_is_b2b": int(float(row.get("away_is_b2b", 0.0)) >= 0.5),
                "home_sv_pct_10g": round(float(row.get("home_sv_pct_10g", 0.900)), 4),
                "away_sv_pct_10g": round(float(row.get("away_sv_pct_10g", 0.900)), 4),
                "home_xg_pct_5v5": round(float(row.get("home_xg_pct_5v5", 0.500)), 4),
                "away_xg_pct_5v5": round(float(row.get("away_xg_pct_5v5", 0.500)), 4),
                "home_shot_share": round(float(row.get("home_shot_share_side", 0.500)), 4),
                "away_shot_share": round(float(row.get("home_shot_share_side", 0.500)), 4),
                **mkt,
            }
        )

    return proj_df, inj_report
