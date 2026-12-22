from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson

import config
import espn_client
import features
import goalies
import injuries
import model

# Single source of truth imported from config.py
W_MKT_SIDE = config.W_MKT_SIDE
W_MKT_TOTAL = config.W_MKT_TOTAL

TRUE_EV_ML_MIN = config.TRUE_EV_ML_MIN
PROB_EDGE_ML_MIN = config.PROB_EDGE_ML_MIN
ML_MIN_WIN_PROB = config.ML_MIN_WIN_PROB

TRUE_EV_PL_MIN = config.TRUE_EV_PL_MIN
PROB_EDGE_PL_MIN = config.PROB_EDGE_PL_MIN

TRUE_EV_TOTAL_MIN = config.TRUE_EV_TOTAL_MIN
PROB_EDGE_TOTAL_MIN = config.PROB_EDGE_TOTAL_MIN

STRONG_TRUE_EV_MIN = config.STRONG_TRUE_EV_MIN
SWEET_SPOT_TRUE_EV_MIN = config.SWEET_SPOT_TRUE_EV_MIN
DIAMOND_TRUE_EV_MIN = config.DIAMOND_TRUE_EV_MIN

LEAN_TRUE_EV_MIN = config.LEAN_TRUE_EV_MIN
LEAN_PROB_EDGE_MIN = config.LEAN_PROB_EDGE_MIN
LEAN_ML_MIN_WIN_PROB = config.LEAN_ML_MIN_WIN_PROB


def load_calibration_params() -> Dict[str, float]:
    """Load empirical out-of-fold calibration parameters from model_meta.json."""
    defaults = {
        "margin_slope": 1.0,
        "margin_intercept": 0.0,
        "tau_tie_pull": 0.0,
        "eps_empty_net": 0.0,
        "w_logit_ml": 0.30,
        "temp_a": 0.0,
        "temp_b": 1.0,
        "tot_w_sum": 0.0,
        "tot_mean_shift": 0.0,
        "tot_disp": 1.0,
        "tot_platt_a": 0.0,
        "tot_platt_b": 1.0,
    }
    if not config.MODEL_META_JSON.exists():
        return defaults
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cal = meta.get("calibration") or {}
        return {k: float(cal.get(k, v)) for k, v in defaults.items()}
    except Exception:
        return defaults


def _extract_learned_b2b_def_effect(goal_pipe: Any) -> float:
    """Extract exact unstandardized goal impact of def_is_b2b from Unified Goal Ridge."""
    try:
        scaler = goal_pipe.named_steps["scaler"]
        ridge = goal_pipe.named_steps["ridge"]
        col_names = list(model.SIDE_TRAIN_COLS) + ["is_home"]
        idx = col_names.index("def_is_b2b")
        scale = float(scaler.scale_[idx])
        if scale <= 1e-9:
            return goalies.AVG_B2B_BACKUP_PENALTY
        effect = float(ridge.coef_[idx]) / scale
        return float(np.clip(max(0.0, effect), 0.0, 0.15))
    except Exception:
        return goalies.AVG_B2B_BACKUP_PENALTY


def american_to_implied_prob(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return abs(parsed) / (abs(parsed) + 100.0)
    return 100.0 / (parsed + 100.0)


def american_to_profit_per_unit(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return 100.0 / abs(parsed)
    return parsed / 100.0


def devig_two_way(
    imp_a: Optional[float], imp_b: Optional[float]
) -> Tuple[Optional[float], Optional[float]]:
    if imp_a is None or imp_b is None:
        return (None, None)
    vig_sum = imp_a + imp_b
    if vig_sum <= 1e-6:
        return (None, None)
    return (float(imp_a / vig_sum), float(imp_b / vig_sum))


def _bayes_market_shrink(
    p_model: float, p_mkt_novig: Optional[float], w_mkt: float
) -> float:
    """Exact logit-space Bayesian pooling of model probability with no-vig market prior."""
    pm = float(np.clip(p_model, 0.005, 0.995))
    if p_mkt_novig is None or w_mkt <= 0.0:
        return float(np.clip(pm, 0.01, 0.99))
    pk = float(np.clip(p_mkt_novig, 0.005, 0.995))
    return float(np.clip(expit((1.0 - w_mkt) * logit(pm) + w_mkt * logit(pk)), 0.01, 0.99))


def compute_true_ev(
    p_win_decisive: Optional[float],
    odds: Optional[int],
    p_push: float = 0.0,
) -> Optional[float]:
    """Expected profit per unit risked (Expected ROI), push-discounted on integer lines."""
    if p_win_decisive is None:
        return None
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    b = (100.0 / abs(parsed)) if parsed < 0 else (parsed / 100.0)
    p_dec = float(np.clip(1.0 - p_push, 0.0, 1.0))
    p_w = float(np.clip(p_win_decisive, 0.0, 1.0))
    return float(p_dec * (p_w * b - (1.0 - p_w)))


def compute_kelly_stake(
    p_win_decisive: Optional[float],
    odds: Optional[int],
    p_push: float = 0.0,
    kelly_fraction: float = config.KELLY_FRACTION,
    min_risk_units: float = config.KELLY_MIN_RISK_UNITS,
    max_risk_units: float = config.KELLY_MAX_RISK_UNITS,
    step_units: float = config.KELLY_STEP_UNITS,
) -> Tuple[float, float]:
    """
    Return (risk_units, win_profit_units) using capped Fractional Kelly (1.00u = 1% bankroll).
    Push-invariant single-bet optimum on decisive outcome; hard-capped at max_risk_units.
    """
    ev = compute_true_ev(p_win_decisive, odds, p_push=p_push)
    b = american_to_profit_per_unit(odds)
    if ev is None or ev <= 0.0 or b is None or b <= 0.0 or p_win_decisive is None:
        return (0.0, 0.0)

    p_d = float(np.clip(p_win_decisive, 0.0, 1.0))
    f_full = (p_d * b - (1.0 - p_d)) / b
    if f_full <= 0.0:
        return (0.0, 0.0)

    raw_u = 100.0 * float(kelly_fraction) * f_full
    clamped = float(np.clip(raw_u, min_risk_units, max_risk_units))
    risk_u = round(round(clamped / step_units) * step_units, 2)
    risk_u = float(np.clip(risk_u, min_risk_units, max_risk_units))
    win_u = round(risk_u * b, 2)
    return (risk_u, win_u)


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
    margin = k[:, None] - k[None, :]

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

    ot_home_share = float(np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_home - p_reg_away), 0.38, 0.62))
    home_win_prob = p_reg_home + ot_home_share * p_reg_tie
    away_win_prob = 1.0 - home_win_prob

    return {
        "grid": grid,
        "p_reg_home": p_reg_home,
        "p_reg_away": p_reg_away,
        "p_reg_tie": p_reg_tie,
        "home_win_prob": home_win_prob,
        "away_win_prob": away_win_prob,
        "p_home_minus_1_5": p_home_minus_1_5,
        "p_away_plus_1_5": 1.0 - p_home_minus_1_5,
        "p_away_minus_1_5": p_away_minus_1_5,
        "p_home_plus_1_5": 1.0 - p_away_minus_1_5,
        "p_h1_cal": p_h1_cal,
        "p_a1_cal": p_a1_cal,
        "ot_home_share": ot_home_share,
        "tau": tau,
        "eps": eps,
    }


def _solve_coherent_lambdas(
    lam_home_init: float,
    lam_away_init: float,
    target_home_win_prob: float,
    tau: float,
    eps: float,
) -> Tuple[float, float, Dict[str, Any]]:
    lam_sum = float(
        np.clip(
            lam_home_init + lam_away_init,
            2.0 * config.MIN_EXPECTED_GOALS,
            2.0 * config.MAX_EXPECTED_GOALS,
        )
    )
    max_diff = min(
        lam_sum - 2.0 * config.MIN_EXPECTED_GOALS,
        2.0 * config.MAX_EXPECTED_GOALS - lam_sum,
    )
    lo, hi = -max_diff, max_diff
    target = float(np.clip(target_home_win_prob, 0.02, 0.98))

    p_lo = build_poisson_grid(0.5 * (lam_sum + lo), 0.5 * (lam_sum - lo), tau_tie=tau, eps_en=eps)["home_win_prob"]
    p_hi = build_poisson_grid(0.5 * (lam_sum + hi), 0.5 * (lam_sum - hi), tau_tie=tau, eps_en=eps)["home_win_prob"]

    if target <= p_lo:
        best_diff = lo
    elif target >= p_hi:
        best_diff = hi
    else:
        a_d, b_d = lo, hi
        for _ in range(24):
            mid = 0.5 * (a_d + b_d)
            g_mid = build_poisson_grid(0.5 * (lam_sum + mid), 0.5 * (lam_sum - mid), tau_tie=tau, eps_en=eps)
            if g_mid["home_win_prob"] < target:
                a_d = mid
            else:
                b_d = mid
        best_diff = 0.5 * (a_d + b_d)

    lh = float(np.clip(0.5 * (lam_sum + best_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
    la = float(np.clip(0.5 * (lam_sum - best_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
    return lh, la, build_poisson_grid(lh, la, tau_tie=tau, eps_en=eps)


def puck_line_prob_and_push_for_spread(
    grid_info: Dict[str, Any], spread: float, is_home: bool
) -> Tuple[float, float]:
    """Return (decisive_cover_prob, push_prob) for a given spread and side."""
    if abs(spread + 1.5) < 1e-6:
        return (grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"], 0.0)
    if abs(spread - 1.5) < 1e-6:
        return (grid_info["p_home_plus_1_5"] if is_home else grid_info["p_away_plus_1_5"], 0.0)

    if abs(spread + 1.0) < 1e-6:
        p_2plus = grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"]
        p_reg1 = grid_info["p_h1_cal"] if is_home else grid_info["p_a1_cal"]
        ot_w = grid_info["ot_home_share"] if is_home else (1.0 - grid_info["ot_home_share"])
        p_push = p_reg1 + ot_w * grid_info["p_reg_tie"]
        p_loss = 1.0 - p_2plus - p_push
        dec = max(p_2plus + p_loss, 1e-9)
        return (float(np.clip(p_2plus / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))
    if abs(spread - 1.0) < 1e-6:
        p_opp_2plus = grid_info["p_away_minus_1_5"] if is_home else grid_info["p_home_minus_1_5"]
        p_opp_reg1 = grid_info["p_a1_cal"] if is_home else grid_info["p_h1_cal"]
        opp_ot_w = (1.0 - grid_info["ot_home_share"]) if is_home else grid_info["ot_home_share"]
        p_push = p_opp_reg1 + opp_ot_w * grid_info["p_reg_tie"]
        p_win = 1.0 - p_opp_2plus - p_push
        dec = max(p_win + p_opp_2plus, 1e-9)
        return (float(np.clip(p_win / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))

    grid = grid_info["grid"]
    k = np.arange(0, grid.shape[0])
    margin = (k[:, None] - k[None, :]) if is_home else (k[None, :] - k[:, None])

    if spread < 0:
        req_margin = math.floor(abs(spread)) + 1
        return (float(grid[margin >= req_margin].sum()), 0.0)
    if spread < 1.0:
        return (grid_info["home_win_prob"] if is_home else grid_info["away_win_prob"], 0.0)
    opp_req = math.floor(spread) + 1
    return (1.0 - float(grid[margin <= -opp_req].sum()), 0.0)


def puck_line_prob_for_spread(grid_info: Dict[str, Any], spread: float, is_home: bool) -> float:
    prob, _ = puck_line_prob_and_push_for_spread(grid_info, spread, is_home)
    return prob


def discrete_total_probs(
    lambda_total: float,
    book_total: float,
    platt_a: Optional[float] = None,
    platt_b: Optional[float] = None,
    disp: Optional[float] = None,
    max_total: int = 25,
) -> Dict[str, float]:
    if platt_a is None or platt_b is None or disp is None:
        cal = load_calibration_params()
        pa = cal["tot_platt_a"] if platt_a is None else float(platt_a)
        pb = cal["tot_platt_b"] if platt_b is None else float(platt_b)
        dp = cal["tot_disp"] if disp is None else float(disp)
    else:
        pa, pb, dp = float(platt_a), float(platt_b), float(disp)

    t = np.arange(0, max_total + 1)
    mu_c = float(max(lambda_total, 1.0))
    if dp <= 1.005:
        pmf = poisson.pmf(t, mu_c)
    else:
        pmf = nbinom.pmf(t, mu_c / (dp - 1.0), 1.0 / dp)
    pmf = pmf / max(float(pmf.sum()), 1e-12)

    p_over_raw = float(pmf[t > book_total + 1e-9].sum())
    p_under_raw = float(pmf[t < book_total - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_total) <= 1e-9].sum())

    decisive = p_over_raw + p_under_raw
    if decisive > 1e-9:
        p_over_nopush_raw = min(max(p_over_raw / decisive, 0.005), 0.995)
        p_over_cal = float(np.clip(expit(pa + pb * logit(p_over_nopush_raw)), 0.01, 0.99))
        p_under_cal = 1.0 - p_over_cal
    else:
        p_over_cal, p_under_cal = 0.5, 0.5

    return {
        "p_over_raw": p_over_raw,
        "p_under_raw": p_under_raw,
        "p_push": p_push,
        "over_prob": p_over_cal,
        "under_prob": p_under_cal,
    }


def _evaluate_matchup_markets(
    row: pd.Series,
    lambda_home: float,
    lambda_away: float,
    lambda_total: float,
    grid_info: Dict[str, Any],
    platt_a: float,
    platt_b: float,
    tot_disp: float = 1.0,
) -> Dict[str, Any]:
    home = str(row["home_team"])
    away = str(row["away_team"])

    home_win_raw = float(grid_info["home_win_prob"])
    away_win_raw = float(grid_info["away_win_prob"])

    # 1. Moneyline (Bayesian No-Vig Market-Prior Shrinkage + Fractional Kelly)
    home_ml = espn_client.parse_american_odds(row.get("home_ml"))
    away_ml = espn_client.parse_american_odds(row.get("away_ml"))
    home_ml_imp = american_to_implied_prob(home_ml)
    away_ml_imp = american_to_implied_prob(away_ml)
    home_ml_nv, away_ml_nv = devig_two_way(home_ml_imp, away_ml_imp)

    home_win_prob = _bayes_market_shrink(home_win_raw, home_ml_nv, W_MKT_SIDE)
    away_win_prob = 1.0 - home_win_prob

    home_ml_edge = (home_win_prob - home_ml_imp) if home_ml_imp is not None else None
    away_ml_edge = (away_win_prob - away_ml_imp) if away_ml_imp is not None else None
    home_ml_ev = compute_true_ev(home_win_prob, home_ml)
    away_ml_ev = compute_true_ev(away_win_prob, away_ml)

    ml_candidates: List[Tuple[float, float, str, str, int, float, float]] = []
    ml_lean_candidates: List[Tuple[float, str]] = []
    ml_all_eval: List[Tuple[float, float, Optional[float]]] = []

    for ev_val, p_edge, t_abbr, side_nm, odds_v, m_prob, imp_p in [
        (home_ml_ev, home_ml_edge, home, "home", home_ml, home_win_prob, home_ml_imp),
        (away_ml_ev, away_ml_edge, away, "away", away_ml, away_win_prob, away_ml_imp),
    ]:
        if ev_val is None or p_edge is None or odds_v is None or imp_p is None:
            continue
        ml_all_eval.append((ev_val, m_prob, imp_p))
        if ev_val >= TRUE_EV_ML_MIN and p_edge >= PROB_EDGE_ML_MIN and m_prob >= ML_MIN_WIN_PROB:
            ml_candidates.append((ev_val, p_edge, t_abbr, side_nm, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_TRUE_EV_MIN and p_edge >= LEAN_PROB_EDGE_MIN and m_prob >= LEAN_ML_MIN_WIN_PROB:
            ml_lean_candidates.append((ev_val, f"{t_abbr} ML ({format_american(odds_v)})"))

    if ml_candidates:
        ml_candidates.sort(key=lambda x: x[0], reverse=True)
        ml_ev, _, ml_team, ml_side, ml_odds, ml_prob, ml_imp = ml_candidates[0]
        ml_pick = f"{ml_team} ML ({format_american(ml_odds)})"
        ml_sweet = int(ml_ev >= SWEET_SPOT_TRUE_EV_MIN)
        ml_stake, _ = compute_kelly_stake(ml_prob, ml_odds)
        ml_lean, ml_lean_ev = "", None
    else:
        ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
        if ml_all_eval:
            ml_all_eval.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_prob, ml_imp = ml_all_eval[0]
        else:
            ml_ev, ml_prob, ml_imp = None, max(home_win_prob, away_win_prob), None
        if ml_lean_candidates:
            ml_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            ml_lean_ev, ml_lean = ml_lean_candidates[0]
        else:
            ml_lean, ml_lean_ev = "", None

    # 2. Puck Line (Bayesian No-Vig Market-Prior Shrinkage + Push-Aware Kelly)
    home_spread = espn_client.safe_float(row.get("home_spread"))
    away_spread = espn_client.safe_float(row.get("away_spread"))
    if home_spread is not None and away_spread is None:
        away_spread = round(-home_spread, 2)
    elif away_spread is not None and home_spread is None:
        home_spread = round(-away_spread, 2)

    home_sp_odds = espn_client.parse_american_odds(row.get("home_spread_odds"))
    away_sp_odds = espn_client.parse_american_odds(row.get("away_spread_odds"))

    if home_spread is not None:
        home_pl_raw, home_pl_push = puck_line_prob_and_push_for_spread(grid_info, home_spread, is_home=True)
    else:
        home_pl_raw, home_pl_push = grid_info["p_home_minus_1_5"], 0.0

    if away_spread is not None:
        away_pl_raw, away_pl_push = puck_line_prob_and_push_for_spread(grid_info, away_spread, is_home=False)
    else:
        away_pl_raw, away_pl_push = grid_info["p_away_plus_1_5"], 0.0

    home_pl_imp = american_to_implied_prob(home_sp_odds)
    away_pl_imp = american_to_implied_prob(away_sp_odds)
    home_pl_nv, away_pl_nv = devig_two_way(home_pl_imp, away_pl_imp)

    home_pl_prob = _bayes_market_shrink(home_pl_raw, home_pl_nv, W_MKT_SIDE)
    away_pl_prob = (
        1.0 - home_pl_prob
        if (home_spread is not None and away_spread is not None and abs(home_spread + away_spread) < 1e-6)
        else _bayes_market_shrink(away_pl_raw, away_pl_nv, W_MKT_SIDE)
    )

    home_pl_edge = (home_pl_prob - home_pl_imp) if home_pl_imp is not None else None
    away_pl_edge = (away_pl_prob - away_pl_imp) if away_pl_imp is not None else None
    home_pl_ev = compute_true_ev(home_pl_prob, home_sp_odds, p_push=home_pl_push)
    away_pl_ev = compute_true_ev(away_pl_prob, away_sp_odds, p_push=away_pl_push)

    pl_candidates: List[Tuple[float, float, str, str, float, int, float, float, float]] = []
    pl_lean_candidates: List[Tuple[float, str]] = []
    pl_all_eval: List[Tuple[float, Optional[float], float, Optional[float]]] = []

    for ev_val, p_edge, t_abbr, side_nm, sp_ln, odds_v, m_prob, imp_p, push_p in [
        (home_pl_ev, home_pl_edge, home, "home", home_spread, home_sp_odds, home_pl_prob, home_pl_imp, home_pl_push),
        (away_pl_ev, away_pl_edge, away, "away", away_spread, away_sp_odds, away_pl_prob, away_pl_imp, away_pl_push),
    ]:
        if ev_val is None or p_edge is None or sp_ln is None or odds_v is None or imp_p is None:
            continue
        pl_all_eval.append((ev_val, sp_ln, m_prob, imp_p))
        sign_str = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
        label = f"{t_abbr} {sign_str} ({format_american(odds_v)})"
        if ev_val >= TRUE_EV_PL_MIN and p_edge >= PROB_EDGE_PL_MIN:
            pl_candidates.append((ev_val, p_edge, t_abbr, side_nm, sp_ln, odds_v, m_prob, imp_p, push_p))
        elif ev_val >= LEAN_TRUE_EV_MIN and p_edge >= LEAN_PROB_EDGE_MIN:
            pl_lean_candidates.append((ev_val, label))

    if pl_candidates:
        pl_candidates.sort(key=lambda x: x[0], reverse=True)
        pl_ev, _, pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp, pl_push_sel = pl_candidates[0]
        pl_sign = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
        pl_pick = f"{pl_team} {pl_sign} ({format_american(pl_odds)})"
        pl_sweet = int(pl_ev >= SWEET_SPOT_TRUE_EV_MIN)
        pl_stake, _ = compute_kelly_stake(pl_prob, pl_odds, p_push=pl_push_sel)
        pl_lean, pl_lean_ev = "", None
    else:
        pl_pick, pl_team, pl_side, pl_odds, pl_sweet, pl_stake = "PASS", "", "", None, 0, 0.0
        if pl_all_eval:
            pl_all_eval.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_line, pl_prob, pl_imp = pl_all_eval[0]
        else:
            pl_ev, pl_line, pl_prob, pl_imp = None, home_spread, None, None
        if pl_lean_candidates:
            pl_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            pl_lean_ev, pl_lean = pl_lean_candidates[0]
        else:
            pl_lean, pl_lean_ev = "", None

    # Single-Best-Side Rule: Never double-bet correlated ML + PL on the same team
    if ml_pick != "PASS" and pl_pick != "PASS" and ml_team == pl_team:
        if (pl_ev or 0.0) >= (ml_ev or 0.0):
            ml_lean, ml_lean_ev = ml_pick, ml_ev
            ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
        else:
            pl_lean, pl_lean_ev = pl_pick, pl_ev
            pl_pick, pl_team, pl_side, pl_odds, pl_sweet, pl_stake = "PASS", "", "", None, 0, 0.0

    # 3. Game Totals (Negative Binomial + Bayesian No-Vig Shrinkage + Kelly)
    total_line = espn_client.safe_float(row.get("total_line"))
    over_odds = espn_client.parse_american_odds(row.get("over_odds"))
    under_odds = espn_client.parse_american_odds(row.get("under_odds"))

    eval_line = total_line if total_line is not None else 6.0
    tot_probs = discrete_total_probs(
        lambda_total, eval_line, platt_a=platt_a, platt_b=platt_b, disp=tot_disp
    )
    over_raw = tot_probs["over_prob"]
    under_raw = 1.0 - over_raw
    push_prob = tot_probs["p_push"]

    over_imp = american_to_implied_prob(over_odds)
    under_imp = american_to_implied_prob(under_odds)
    over_nv, _ = devig_two_way(over_imp, under_imp)

    over_prob = _bayes_market_shrink(over_raw, over_nv, W_MKT_TOTAL) if total_line is not None else over_raw
    under_prob = 1.0 - over_prob

    over_edge = (over_prob - over_imp) if (total_line is not None and over_imp is not None) else None
    under_edge = (under_prob - under_imp) if (total_line is not None and under_imp is not None) else None
    over_ev = compute_true_ev(over_prob, over_odds, p_push=push_prob) if total_line is not None else None
    under_ev = compute_true_ev(under_prob, under_odds, p_push=push_prob) if total_line is not None else None

    tot_candidates: List[Tuple[float, float, str, float, int, float, float]] = []
    tot_lean_candidates: List[Tuple[float, str]] = []
    tot_all_eval: List[Tuple[float, float, Optional[float]]] = []

    for ev_val, p_edge, side_nm, odds_v, m_prob, imp_p in [
        (over_ev, over_edge, "OVER", over_odds, over_prob, over_imp),
        (under_ev, under_edge, "UNDER", under_odds, under_prob, under_imp),
    ]:
        if ev_val is None or p_edge is None or total_line is None or odds_v is None or imp_p is None:
            continue
        tot_all_eval.append((ev_val, m_prob, imp_p))
        label = f"{side_nm} {total_line:g} ({format_american(odds_v)})"
        if ev_val >= TRUE_EV_TOTAL_MIN and p_edge >= PROB_EDGE_TOTAL_MIN:
            tot_candidates.append((ev_val, p_edge, side_nm, total_line, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_TRUE_EV_MIN and p_edge >= LEAN_PROB_EDGE_MIN:
            tot_lean_candidates.append((ev_val, label))

    if tot_candidates:
        tot_candidates.sort(key=lambda x: x[0], reverse=True)
        tot_ev, _, tot_side, tot_ln, tot_odds, tot_prob, tot_imp = tot_candidates[0]
        tot_pick = f"{tot_side} {tot_ln:g} ({format_american(tot_odds)})"
        tot_sweet = int(tot_ev >= SWEET_SPOT_TRUE_EV_MIN)
        tot_stake, _ = compute_kelly_stake(tot_prob, tot_odds, p_push=push_prob)
        tot_lean, tot_lean_ev = "", None
    else:
        tot_pick, tot_side, tot_ln, tot_odds, tot_sweet, tot_stake = "PASS", "", total_line, None, 0, 0.0
        if tot_all_eval:
            tot_all_eval.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_prob, tot_imp = tot_all_eval[0]
        else:
            tot_ev, tot_prob, tot_imp = None, None, None
        if tot_lean_candidates:
            tot_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            tot_lean_ev, tot_lean = tot_lean_candidates[0]
        else:
            tot_lean, tot_lean_ev = "", None

    return {
        "regime": config.REGIME_VERSION,
        "lambda_home": round(lambda_home, 3),
        "lambda_away": round(lambda_away, 3),
        "lambda_total": round(lambda_total, 3),
        "reg_tie_prob": round(grid_info["p_reg_tie"], 4),
        "raw_home_win_prob": round(home_win_raw, 4),
        "raw_away_win_prob": round(away_win_raw, 4),
        "raw_home_pl_prob": round(home_pl_raw, 4),
        "raw_away_pl_prob": round(away_pl_raw, 4),
        "raw_over_prob": round(over_raw, 4),
        "raw_under_prob": round(under_raw, 4),
        "mkt_home_nv": round(home_ml_nv, 4) if home_ml_nv is not None else None,
        "mkt_home_pl_nv": round(home_pl_nv, 4) if home_pl_nv is not None else None,
        "mkt_over_nv": round(over_nv, 4) if over_nv is not None else None,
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
        "ml_pick": ml_pick,
        "ml_team": ml_team,
        "ml_side": ml_side,
        "ml_odds": ml_odds,
        "ml_prob": round(ml_prob, 4) if ml_prob is not None else None,
        "ml_imp_prob": round(ml_imp, 4) if ml_imp is not None else None,
        "ml_ev": round(ml_ev, 4) if ml_ev is not None else None,
        "ml_sweet": ml_sweet,
        "ml_stake": ml_stake,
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
        "pl_stake": pl_stake,
        "pl_lean": pl_lean,
        "pl_lean_ev": round(pl_lean_ev, 4) if pl_lean_ev is not None else None,
        "total_pick": tot_pick,
        "total_side": tot_side,
        "total_odds": tot_odds,
        "total_prob": round(tot_prob, 4) if tot_prob is not None else None,
        "total_imp_prob": round(tot_imp, 4) if tot_imp is not None else None,
        "total_ev": round(tot_ev, 4) if tot_ev is not None else None,
        "total_sweet": tot_sweet,
        "total_stake": tot_stake,
        "total_lean": tot_lean,
        "total_lean_ev": round(tot_lean_ev, 4) if tot_lean_ev is not None else None,
    }


def _apply_daily_heat_cap(df: pd.DataFrame) -> pd.DataFrame:
    """Proportionally scale open pre-game Kelly stakes if slate exceeds MAX_DAILY_EXPOSURE_UNITS."""
    if df.empty:
        return df
    pre_mask = df["game_state"].astype(str).str.lower() == "pre"
    if not pre_mask.any():
        return df

    stake_cols = ("ml_stake", "pl_stake", "total_stake")
    total_open = sum(float(pd.to_numeric(df.loc[pre_mask, c], errors="coerce").fillna(0.0).sum()) for c in stake_cols)
    cap = float(config.MAX_DAILY_EXPOSURE_UNITS)
    if total_open <= cap + 1e-6 or total_open <= 0.0:
        return df

    scale = cap / total_open
    step = float(config.KELLY_STEP_UNITS)
    floor_u = float(config.KELLY_MIN_RISK_UNITS)
    out = df.copy()
    for c in stake_cols:
        vals = pd.to_numeric(out.loc[pre_mask, c], errors="coerce").fillna(0.0)
        scaled = vals.apply(
            lambda v: round(max(floor_u, round((v * scale) / step) * step), 2) if v > 0.0 else 0.0
        )
        out.loc[pre_mask, c] = scaled
    return out


def project_slate(
    feat_df: pd.DataFrame,
    target_date_et: str,
    use_dailyfaceoff: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Generate calibrated v19 projections with Bayesian shrinkage & capped Fractional Kelly."""
    slate = feat_df[feat_df["game_date_et"].astype(str) == str(target_date_et)].copy()
    if slate.empty:
        return pd.DataFrame(), {}

    slate = slate.sort_values(
        by=["commence_time_utc", "game_id"], ascending=[True, True]
    ).reset_index(drop=True)

    unified_goal_pipe, _, model_total, model_ml = model.load_models()
    cal = load_calibration_params()
    b2b_def_eff = _extract_learned_b2b_def_effect(unified_goal_pipe)

    X_home = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
    X_away = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
    X_tot = features.get_total_feature_matrix(slate)[model.TOTAL_TRAIN_COLS].copy()

    Xh_u = X_home.copy()
    Xh_u["is_home"] = 1.0
    Xa_u = X_away.copy()
    Xa_u["is_home"] = 0.0
    X_diff = (X_home - X_away)[model.ML_DIFF_COLS].astype(float)

    raw_lam_h = unified_goal_pipe.predict(Xh_u)
    raw_lam_a = unified_goal_pipe.predict(Xa_u)
    raw_lam_t = model_total.predict(X_tot)
    p_logit_ml = model_ml.predict_proba(X_diff)[:, 1]

    b2b_teams: Dict[str, bool] = {}
    for _, r in slate.iterrows():
        b2b_teams[str(r["home_team"])] = bool(float(r.get("home_is_b2b", 0.0)) >= 0.5)
        b2b_teams[str(r["away_team"])] = bool(float(r.get("away_is_b2b", 0.0)) >= 0.5)

    inj_report = injuries.compute_team_injury_report(target_date_et, b2b_teams=b2b_teams)
    goalie_map = goalies.resolve_slate_goalies(
        slate,
        target_date_et,
        inj_report,
        use_dailyfaceoff=use_dailyfaceoff,
        model_b2b_def_effect=b2b_def_eff,
    )

    w_log = cal["w_logit_ml"]
    t_a, t_b = cal["temp_a"], cal["temp_b"]
    tau, eps = cal["tau_tie_pull"], cal["eps_empty_net"]
    tot_w_sum = cal.get("tot_w_sum", 0.0)
    tot_disp = cal.get("tot_disp", 1.0)
    proj_rows: List[Dict[str, Any]] = []

    for idx, row in slate.iterrows():
        home, away = str(row["home_team"]), str(row["away_team"])
        h_inj, a_inj = inj_report.get(home, {}), inj_report.get(away, {})
        h_g, a_g = goalie_map.get(home, {}), goalie_map.get(away, {})

        h_off_loss = float(h_inj.get("off_loss", 0.0))
        h_def_loss = float(h_inj.get("def_loss", 0.0))
        a_off_loss = float(a_inj.get("off_loss", 0.0))
        a_def_loss = float(a_inj.get("def_loss", 0.0))

        h_goalie_adj = float(h_g.get("goalie_ga_adj", 0.0))
        a_goalie_adj = float(a_g.get("goalie_ga_adj", 0.0))
        h_goalie_adj_raw = float(h_g.get("goalie_ga_adj_raw", h_goalie_adj))
        a_goalie_adj_raw = float(a_g.get("goalie_ga_adj_raw", a_goalie_adj))

        rh_base, ra_base = float(raw_lam_h[idx]), float(raw_lam_a[idx])
        lam_sum = rh_base + ra_base
        cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (rh_base - ra_base)
        cal_h_base = float(np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        cal_a_base = float(np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))

        lam_h_init = float(
            np.clip(cal_h_base - h_off_loss + a_def_loss + a_goalie_adj, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        )
        lam_a_init = float(
            np.clip(cal_a_base - a_off_loss + h_def_loss + h_goalie_adj, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        )

        raw_tot_blend = (1.0 - tot_w_sum) * float(raw_lam_t[idx]) + tot_w_sum * lam_sum
        lam_t = float(
            np.clip(
                raw_tot_blend
                + cal["tot_mean_shift"]
                - 0.70 * (h_off_loss + a_off_loss)
                + 0.80 * (h_def_loss + a_def_loss)
                + 0.75 * (h_goalie_adj_raw + a_goalie_adj_raw),
                3.50,
                9.50,
            )
        )

        base_grid = build_poisson_grid(cal_h_base, cal_a_base, tau_tie=tau, eps_en=eps)
        adj_grid_raw = build_poisson_grid(lam_h_init, lam_a_init, tau_tie=tau, eps_en=eps)

        raw_blend = float(np.clip(w_log * float(p_logit_ml[idx]) + (1.0 - w_log) * base_grid["home_win_prob"], 0.01, 0.99))
        temp_cal_prob = float(np.clip(expit(t_a + t_b * logit(raw_blend)), 0.02, 0.98))

        p_base_c = float(np.clip(base_grid["home_win_prob"], 0.02, 0.98))
        p_adj_c = float(np.clip(adj_grid_raw["home_win_prob"], 0.02, 0.98))
        blended_home_ml = float(np.clip(expit(logit(temp_cal_prob) + float(logit(p_adj_c) - logit(p_base_c))), 0.02, 0.98))

        lam_h, lam_a, coherent_grid = _solve_coherent_lambdas(
            lam_h_init, lam_a_init, blended_home_ml, tau=tau, eps=eps
        )
        mkt = _evaluate_matchup_markets(
            row, lam_h, lam_a, lam_t, coherent_grid, cal["tot_platt_a"], cal["tot_platt_b"], tot_disp=tot_disp
        )

        a_st = str(a_g.get("goalie_status") or "Projected")
        h_st = str(h_g.get("goalie_status") or "Projected")
        a_ready = int(a_st in ("Confirmed", "Likely"))
        h_ready = int(h_st in ("Confirmed", "Likely"))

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
                "is_so": espn_client.safe_int(row.get("is_so")) or 0,
                "is_ot_so": espn_client.safe_int(row.get("is_ot_so")) or 0,
                "away_team": away,
                "home_team": home,
                "odds_provider": str(row.get("odds_provider") or ""),
                "away_goalie": str(a_g.get("goalie_short") or "TBD"),
                "away_goalie_status": a_st,
                "away_goalie_icon": str(a_g.get("status_icon") or "🔄"),
                "away_goalie_ready": a_ready,
                "away_goalie_sv": float(a_g.get("goalie_sv_pct", 0.902)),
                "away_goalie_gsax": float(a_g.get("goalie_gsax_60", 0.0)),
                "away_goalie_adj": a_goalie_adj,
                "away_goalie_adj_raw": a_goalie_adj_raw,
                "home_goalie": str(h_g.get("goalie_short") or "TBD"),
                "home_goalie_status": h_st,
                "home_goalie_icon": str(h_g.get("status_icon") or "🔄"),
                "home_goalie_ready": h_ready,
                "home_goalie_sv": float(h_g.get("goalie_sv_pct", 0.902)),
                "home_goalie_gsax": float(h_g.get("goalie_gsax_60", 0.0)),
                "home_goalie_adj": h_goalie_adj,
                "home_goalie_adj_raw": h_goalie_adj_raw,
                "goalies_ready": int(a_ready == 1 and h_ready == 1),
                "raw_lambda_home": round(rh_base, 3),
                "raw_lambda_away": round(ra_base, 3),
                "raw_lambda_total": round(raw_tot_blend, 3),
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
                "away_shot_share": round(float(row.get("away_shot_share_side", 0.500)), 4),
                **mkt,
            }
        )

    out_df = pd.DataFrame(proj_rows)
    return _apply_daily_heat_cap(out_df), inj_report
