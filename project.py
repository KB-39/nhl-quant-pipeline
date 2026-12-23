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
import exchanges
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
OUTLIER_EV_ALERT_MIN = config.OUTLIER_EV_ALERT_MIN

LEAN_TRUE_EV_MIN = config.LEAN_TRUE_EV_MIN
LEAN_PROB_EDGE_MIN = config.LEAN_PROB_EDGE_MIN
LEAN_ML_MIN_WIN_PROB = config.LEAN_ML_MIN_WIN_PROB


def load_calibration_params() -> Dict[str, float]:
    defaults = {
        "margin_slope": 1.0, "margin_intercept": 0.0,
        "tau_tie_pull": 0.0, "eps_empty_net": 0.0,
        "w_logit_ml": 0.30, "temp_a": 0.0, "temp_b": 1.0,
        "tot_w_sum": 0.0, "tot_mean_shift": 0.0, "tot_disp": 1.0,
        "tot_platt_a": 0.0, "tot_platt_b": 1.0,
    }
    if not config.MODEL_META_JSON.exists():
        return defaults
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            cal = (json.load(f).get("calibration") or {})
        return {k: float(cal.get(k, v)) for k, v in defaults.items()}
    except Exception:
        return defaults


def _extract_learned_b2b_def_effect(goal_pipe: Any) -> float:
    try:
        scaler = goal_pipe.named_steps["scaler"]
        ridge = goal_pipe.named_steps["ridge"]
        idx = (list(model.SIDE_TRAIN_COLS) + ["is_home"]).index("def_is_b2b")
        scale = float(scaler.scale_[idx])
        if scale <= 1e-9:
            return goalies.AVG_B2B_BACKUP_PENALTY
        return float(np.clip(max(0.0, float(ridge.coef_[idx]) / scale), 0.0, 0.15))
    except Exception:
        return goalies.AVG_B2B_BACKUP_PENALTY


def american_to_implied_prob(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    return abs(parsed) / (abs(parsed) + 100.0) if parsed < 0 else 100.0 / (parsed + 100.0)


def american_to_profit_per_unit(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    return (100.0 / abs(parsed)) if parsed < 0 else (parsed / 100.0)


def devig_two_way(
    imp_a: Optional[float], imp_b: Optional[float]
) -> Tuple[Optional[float], Optional[float]]:
    if imp_a is None or imp_b is None or (imp_a + imp_b) <= 1e-6:
        return (None, None)
    s = imp_a + imp_b
    return (float(imp_a / s), float(imp_b / s))


def _bayes_market_shrink(p_model: float, p_mkt_novig: Optional[float], w_mkt: float) -> float:
    pm = float(np.clip(p_model, 0.005, 0.995))
    if p_mkt_novig is None or w_mkt <= 0.0:
        return float(np.clip(pm, 0.01, 0.99))
    pk = float(np.clip(p_mkt_novig, 0.005, 0.995))
    return float(np.clip(expit((1.0 - w_mkt) * logit(pm) + w_mkt * logit(pk)), 0.01, 0.99))


def compute_true_ev(
    p_win_decisive: Optional[float], odds: Optional[int], p_push: float = 0.0
) -> Optional[float]:
    if p_win_decisive is None:
        return None
    b = american_to_profit_per_unit(odds)
    if b is None:
        return None
    p_dec = float(np.clip(1.0 - p_push, 0.0, 1.0))
    p_w = float(np.clip(p_win_decisive, 0.0, 1.0))
    return float(p_dec * (p_w * b - (1.0 - p_w)))


def compute_min_playable_odds(
    p_win_decisive: Optional[float], min_ev: float, p_push: float = 0.0
) -> Optional[int]:
    if p_win_decisive is None or p_win_decisive <= 0.01 or p_win_decisive >= 0.99:
        return None
    p_dec = max(1.0 - float(p_push), 1e-6)
    p_w = float(p_win_decisive)
    b_min = ((float(min_ev) / p_dec) + (1.0 - p_w)) / p_w
    if b_min <= 0.01:
        return None
    if b_min >= 1.0:
        return int(math.ceil(b_min * 100.0))
    return int(math.ceil(-100.0 / b_min))


def compute_kelly_stake_from_b(
    p_win_decisive: Optional[float],
    b: Optional[float],
    kelly_fraction: float = config.KELLY_FRACTION,
    min_risk_units: float = config.KELLY_MIN_RISK_UNITS,
    max_risk_units: float = config.KELLY_MAX_RISK_UNITS,
    step_units: float = config.KELLY_STEP_UNITS,
) -> Tuple[float, float]:
    if p_win_decisive is None or b is None or b <= 0.0:
        return (0.0, 0.0)
    p_d = float(np.clip(p_win_decisive, 0.0, 1.0))
    f_full = (p_d * b - (1.0 - p_d)) / b
    if f_full <= 0.0:
        return (0.0, 0.0)
    raw_u = 100.0 * float(kelly_fraction) * f_full
    clamped = float(np.clip(raw_u, min_risk_units, max_risk_units))
    risk_u = float(np.clip(round(round(clamped / step_units) * step_units, 2), min_risk_units, max_risk_units))
    return (risk_u, round(risk_u * b, 2))


def compute_kelly_stake(
    p_win_decisive: Optional[float], odds: Optional[int], p_push: float = 0.0
) -> Tuple[float, float]:
    _ = p_push
    return compute_kelly_stake_from_b(p_win_decisive, american_to_profit_per_unit(odds))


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
        tau, eps = float(tau_tie), float(eps_en)

    k = np.arange(0, max_goals + 1)
    p_h = poisson.pmf(k, lambda_home)
    p_a = poisson.pmf(k, lambda_away)
    grid = np.outer(p_h / p_h.sum(), p_a / p_a.sum())
    margin = k[:, None] - k[None, :]

    raw_h2p = float(grid[margin >= 2].sum())
    raw_a2p = float(grid[margin <= -2].sum())
    raw_h1 = float(grid[margin == 1].sum())
    raw_a1 = float(grid[margin == -1].sum())
    raw_tie = float(grid[margin == 0].sum())

    p_home_m15 = raw_h2p + eps * raw_h1
    p_away_m15 = raw_a2p + eps * raw_a1
    p_h1_cal = (1.0 - eps - tau) * raw_h1
    p_a1_cal = (1.0 - eps - tau) * raw_a1
    p_reg_tie = raw_tie + tau * (raw_h1 + raw_a1)
    p_reg_home, p_reg_away = p_home_m15 + p_h1_cal, p_away_m15 + p_a1_cal
    ot_home_share = float(np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_home - p_reg_away), 0.38, 0.62))
    home_win_prob = p_reg_home + ot_home_share * p_reg_tie

    return {
        "grid": grid, "p_reg_home": p_reg_home, "p_reg_away": p_reg_away, "p_reg_tie": p_reg_tie,
        "home_win_prob": home_win_prob, "away_win_prob": 1.0 - home_win_prob,
        "p_home_minus_1_5": p_home_m15, "p_away_plus_1_5": 1.0 - p_home_m15,
        "p_away_minus_1_5": p_away_m15, "p_home_plus_1_5": 1.0 - p_away_m15,
        "p_h1_cal": p_h1_cal, "p_a1_cal": p_a1_cal, "ot_home_share": ot_home_share,
        "tau": tau, "eps": eps,
    }


def _solve_coherent_lambdas(
    lam_home_init: float, lam_away_init: float, target_home_win_prob: float, tau: float, eps: float
) -> Tuple[float, float, Dict[str, Any]]:
    lam_sum = float(np.clip(lam_home_init + lam_away_init, 2.0 * config.MIN_EXPECTED_GOALS, 2.0 * config.MAX_EXPECTED_GOALS))
    max_diff = min(lam_sum - 2.0 * config.MIN_EXPECTED_GOALS, 2.0 * config.MAX_EXPECTED_GOALS - lam_sum)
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
            if build_poisson_grid(0.5 * (lam_sum + mid), 0.5 * (lam_sum - mid), tau_tie=tau, eps_en=eps)["home_win_prob"] < target:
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
    if abs(spread + 1.5) < 1e-6:
        return (grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"], 0.0)
    if abs(spread - 1.5) < 1e-6:
        return (grid_info["p_home_plus_1_5"] if is_home else grid_info["p_away_plus_1_5"], 0.0)
    if abs(spread + 1.0) < 1e-6:
        p_2p = grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"]
        p_r1 = grid_info["p_h1_cal"] if is_home else grid_info["p_a1_cal"]
        ot_w = grid_info["ot_home_share"] if is_home else (1.0 - grid_info["ot_home_share"])
        p_push = p_r1 + ot_w * grid_info["p_reg_tie"]
        dec = max(1.0 - p_push, 1e-9)
        return (float(np.clip(p_2p / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))
    if abs(spread - 1.0) < 1e-6:
        p_o2 = grid_info["p_away_minus_1_5"] if is_home else grid_info["p_home_minus_1_5"]
        p_o1 = grid_info["p_a1_cal"] if is_home else grid_info["p_h1_cal"]
        ot_o = (1.0 - grid_info["ot_home_share"]) if is_home else grid_info["ot_home_share"]
        p_push = p_o1 + ot_o * grid_info["p_reg_tie"]
        dec = max(1.0 - p_push, 1e-9)
        return (float(np.clip((1.0 - p_o2 - p_push) / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))
    grid = grid_info["grid"]
    k = np.arange(0, grid.shape[0])
    margin = (k[:, None] - k[None, :]) if is_home else (k[None, :] - k[:, None])
    if spread < 0:
        return (float(grid[margin >= math.floor(abs(spread)) + 1].sum()), 0.0)
    if spread < 1.0:
        return (grid_info["home_win_prob"] if is_home else grid_info["away_win_prob"], 0.0)
    return (1.0 - float(grid[margin <= -(math.floor(spread) + 1)].sum()), 0.0)


def puck_line_prob_for_spread(grid_info: Dict[str, Any], spread: float, is_home: bool) -> float:
    return puck_line_prob_and_push_for_spread(grid_info, spread, is_home)[0]


def discrete_total_probs(
    lambda_total: float, book_total: float,
    platt_a: Optional[float] = None, platt_b: Optional[float] = None,
    disp: Optional[float] = None, max_total: int = 25,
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
    pmf = poisson.pmf(t, mu_c) if dp <= 1.005 else nbinom.pmf(t, mu_c / (dp - 1.0), 1.0 / dp)
    pmf = pmf / max(float(pmf.sum()), 1e-12)
    p_over_raw = float(pmf[t > book_total + 1e-9].sum())
    p_under_raw = float(pmf[t < book_total - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_total) <= 1e-9].sum())
    dec = p_over_raw + p_under_raw
    if dec > 1e-9:
        p_ov = float(np.clip(expit(pa + pb * logit(min(max(p_over_raw / dec, 0.005), 0.995))), 0.01, 0.99))
    else:
        p_ov = 0.5
    return {"p_over_raw": p_over_raw, "p_under_raw": p_under_raw, "p_push": p_push, "over_prob": p_ov, "under_prob": 1.0 - p_ov}


def _empty_ex_meta(prefix: str) -> Dict[str, Any]:
    return {
        f"{prefix}_venue": "", f"{prefix}_exec_mode": "", f"{prefix}_contract": "",
        f"{prefix}_price": None, f"{prefix}_max_price": None, f"{prefix}_fee_c": None,
        f"{prefix}_taker_ev": None, f"{prefix}_taker_price": None, f"{prefix}_taker_venue": "", f"{prefix}_taker_max_price": None,
        f"{prefix}_maker_ev": None, f"{prefix}_maker_price": None, f"{prefix}_maker_venue": "", f"{prefix}_maker_max_price": None,
        f"{prefix}_min_odds": None, f"{prefix}_outlier": 0,
    }


def _eval_exchange_quotes(
    win_prob: float, quotes: List[Dict[str, Any]], min_ev: float, min_edge: float,
) -> Optional[Dict[str, Any]]:
    """
    Evaluate fee-adjusted Taker (Quick/Market) & Maker (Limit) across venues.
    Returns best executable summary or None if no tight exchange quote exists.
    """
    tight = [q for q in quotes if float(q["spread"]) <= config.EXCHANGE_MAX_SPREAD_PRIOR and config.EXCHANGE_MIN_PRICE <= float(q["ask"]) <= config.EXCHANGE_MAX_PRICE]
    if not tight:
        return None

    best_taker: Optional[Dict[str, Any]] = None
    best_maker: Optional[Dict[str, Any]] = None
    for q in tight:
        t_ev, t_edge, t_cost = exchanges.calc_ev_for_price(win_prob, q["ask"], q["taker_coef"])
        t_max = exchanges.solve_max_buy_price(win_prob, q["taker_coef"], min_ev)
        t_rec = {
            "venue": q["venue"], "contract": q["contract"], "price": round(float(q["ask"]), 2),
            "ev": float(t_ev), "edge": float(t_edge), "cost": float(t_cost),
            "fee_c": round(exchanges.calc_fee_per_contract(q["ask"], q["taker_coef"]) * 100.0, 2),
            "max_price": t_max,
        }
        if best_taker is None or t_ev > best_taker["ev"]:
            best_taker = t_rec

        mk_px = exchanges.maker_limit_price(q["bid"], q["ask"])
        m_ev, m_edge, m_cost = exchanges.calc_ev_for_price(win_prob, mk_px, q["maker_coef"])
        m_max = exchanges.solve_max_buy_price(win_prob, q["maker_coef"], min_ev)
        m_rec = {
            "venue": q["venue"], "contract": q["contract"], "price": round(float(mk_px), 2),
            "ev": float(m_ev), "edge": float(m_edge), "cost": float(m_cost),
            "fee_c": round(exchanges.calc_fee_per_contract(mk_px, q["maker_coef"]) * 100.0, 2),
            "max_price": m_max,
        }
        if best_maker is None or m_ev > best_maker["ev"]:
            best_maker = m_rec

    assert best_taker is not None and best_maker is not None
    t_pass = best_taker["ev"] >= min_ev and best_taker["edge"] >= min_edge
    m_pass = best_maker["ev"] >= min_ev and best_maker["edge"] >= min_edge

    if t_pass:
        active = best_taker
        mode = "QUICK_OK"
    elif m_pass:
        active = best_maker
        mode = "LIMIT_ONLY"
    else:
        active = best_maker
        mode = ""

    return {
        "qualifies": bool(t_pass or m_pass),
        "mode": mode,
        "active": active,
        "taker": best_taker,
        "maker": best_maker,
    }


def _pack_ex_meta(prefix: str, res: Dict[str, Any]) -> Dict[str, Any]:
    act, tk, mk = res["active"], res["taker"], res["maker"]
    return {
        f"{prefix}_venue": act["venue"],
        f"{prefix}_exec_mode": res["mode"],
        f"{prefix}_contract": act["contract"],
        f"{prefix}_price": act["price"],
        f"{prefix}_max_price": act["max_price"],
        f"{prefix}_fee_c": act["fee_c"],
        f"{prefix}_taker_ev": round(tk["ev"], 4),
        f"{prefix}_taker_price": tk["price"],
        f"{prefix}_taker_venue": tk["venue"],
        f"{prefix}_taker_max_price": tk["max_price"],
        f"{prefix}_maker_ev": round(mk["ev"], 4),
        f"{prefix}_maker_price": mk["price"],
        f"{prefix}_maker_venue": mk["venue"],
        f"{prefix}_maker_max_price": mk["max_price"],
        f"{prefix}_min_odds": exchanges.price_to_american(act["max_price"]) if act["max_price"] else None,
        f"{prefix}_outlier": int(res["qualifies"] and act["ev"] >= OUTLIER_EV_ALERT_MIN),
    }


def _game_exchange_bundle(
    ex_map: Optional[Dict[Tuple[str, str], Dict[str, Any]]], away: str, home: str
) -> Dict[str, Any]:
    if not ex_map:
        return {}
    return ex_map.get((away, home)) or ex_map.get((home, away)) or {}


def _evaluate_matchup_markets(
    row: pd.Series,
    lambda_home: float,
    lambda_away: float,
    lambda_total: float,
    grid_info: Dict[str, Any],
    platt_a: float,
    platt_b: float,
    tot_disp: float = 1.0,
    ex_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    home, away = str(row["home_team"]), str(row["away_team"])
    bundle = ex_bundle or {}
    home_win_raw, away_win_raw = float(grid_info["home_win_prob"]), float(grid_info["away_win_prob"])

    # DraftKings fallback baselines
    home_ml_dk = espn_client.parse_american_odds(row.get("home_ml"))
    away_ml_dk = espn_client.parse_american_odds(row.get("away_ml"))
    home_ml_imp_dk, away_ml_imp_dk = american_to_implied_prob(home_ml_dk), american_to_implied_prob(away_ml_dk)
    dk_home_nv, _ = devig_two_way(home_ml_imp_dk, away_ml_imp_dk)

    # 1. MONEYLINE — Exchange tight midpoint prior -> DK fallback
    ml_mids: List[float] = []
    ml_venues_seen: List[str] = []
    ml_quotes_by_team: Dict[str, List[Dict[str, Any]]] = {home: [], away: []}
    for venue in ("KAL", "PMUS"):
        vml = (bundle.get(venue) or {}).get("ml") or {}
        if home in vml:
            q = vml[home]
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                ml_mids.append(q["yes_mid"])
                ml_venues_seen.append(venue)
            ml_quotes_by_team[home].append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            ml_quotes_by_team[away].append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
        if away in vml:
            q = vml[away]
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                ml_mids.append(round(1.0 - q["yes_mid"], 4))
                ml_venues_seen.append(venue)
            ml_quotes_by_team[away].append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            ml_quotes_by_team[home].append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})

    if ml_mids:
        home_ml_nv = float(np.mean(ml_mids))
        mkt_source_ml = "+".join(dict.fromkeys(ml_venues_seen))
    else:
        home_ml_nv = dk_home_nv
        mkt_source_ml = "DK" if dk_home_nv is not None else ""

    home_win_prob = _bayes_market_shrink(home_win_raw, home_ml_nv, W_MKT_SIDE)
    away_win_prob = 1.0 - home_win_prob

    ml_meta = _empty_ex_meta("ml")
    ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
    ml_prob, ml_imp, ml_ev, ml_lean, ml_lean_ev = max(home_win_prob, away_win_prob), None, None, "", None

    ex_ml_cands: List[Tuple[float, str, str, float, Dict[str, Any]]] = []
    ex_ml_leans: List[Tuple[float, str]] = []
    ex_ml_all: List[Tuple[float, float, float, Dict[str, Any]]] = []
    for t_abbr, side_nm, p_w in ((home, "home", home_win_prob), (away, "away", away_win_prob)):
        res = _eval_exchange_quotes(p_w, ml_quotes_by_team[t_abbr], TRUE_EV_ML_MIN, PROB_EDGE_ML_MIN)
        if res is None:
            continue
        act = res["active"]
        ex_ml_all.append((act["ev"], p_w, act["cost"], res))
        if res["qualifies"] and p_w >= ML_MIN_WIN_PROB:
            ex_ml_cands.append((act["ev"], t_abbr, side_nm, p_w, res))
        elif act["ev"] >= LEAN_TRUE_EV_MIN and act["edge"] >= LEAN_PROB_EDGE_MIN and p_w >= LEAN_ML_MIN_WIN_PROB:
            ex_ml_leans.append((act["ev"], f"{t_abbr} ML ({int(round(act['price']*100))}¢ {act['venue']})"))

    if ex_ml_all:
        if ex_ml_cands:
            ex_ml_cands.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_team, ml_side, ml_prob, sel = ex_ml_cands[0]
            act = sel["active"]
            ml_odds = exchanges.price_to_american(act["price"])
            ml_imp = round(act["cost"], 4)
            ml_pick = f"{ml_team} ML ({int(round(act['price']*100))}¢ {act['venue']})"
            ml_sweet = int(ml_ev >= SWEET_SPOT_TRUE_EV_MIN)
            ml_stake, _ = compute_kelly_stake_from_b(ml_prob, (1.0 - act["cost"]) / act["cost"])
            ml_meta = _pack_ex_meta("ml", sel)
        else:
            ex_ml_all.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_prob, ml_imp, sel = ex_ml_all[0]
            ml_meta = _pack_ex_meta("ml", sel)
            if ex_ml_leans:
                ex_ml_leans.sort(key=lambda x: x[0], reverse=True)
                ml_lean_ev, ml_lean = ex_ml_leans[0]
    else:
        # Silent fallback to DraftKings ML if exchanges unavailable
        dk_cands = []
        dk_leans = []
        dk_all = []
        for t_abbr, side_nm, odds_v, p_w, imp_p in ((home, "home", home_ml_dk, home_win_prob, home_ml_imp_dk), (away, "away", away_ml_dk, away_win_prob, away_ml_imp_dk)):
            ev_v = compute_true_ev(p_w, odds_v)
            if ev_v is None or odds_v is None or imp_p is None:
                continue
            edge_v = p_w - imp_p
            dk_all.append((ev_v, p_w, imp_p))
            if ev_v >= TRUE_EV_ML_MIN and edge_v >= PROB_EDGE_ML_MIN and p_w >= ML_MIN_WIN_PROB:
                dk_cands.append((ev_v, t_abbr, side_nm, odds_v, p_w, imp_p))
            elif ev_v >= LEAN_TRUE_EV_MIN and edge_v >= LEAN_PROB_EDGE_MIN and p_w >= LEAN_ML_MIN_WIN_PROB:
                dk_leans.append((ev_v, f"{t_abbr} ML ({format_american(odds_v)})"))
        if dk_cands:
            dk_cands.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_team, ml_side, ml_odds, ml_prob, ml_imp = dk_cands[0]
            ml_pick = f"{ml_team} ML ({format_american(ml_odds)})"
            ml_sweet = int(ml_ev >= SWEET_SPOT_TRUE_EV_MIN)
            ml_stake, _ = compute_kelly_stake(ml_prob, ml_odds)
            ml_meta.update({"ml_venue": "DK", "ml_exec_mode": "BOOK", "ml_min_odds": compute_min_playable_odds(ml_prob, TRUE_EV_ML_MIN), "ml_outlier": int(ml_ev >= OUTLIER_EV_ALERT_MIN)})
        elif dk_all:
            dk_all.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_prob, ml_imp = dk_all[0]
            if dk_leans:
                dk_leans.sort(key=lambda x: x[0], reverse=True)
                ml_lean_ev, ml_lean = dk_leans[0]

    # 2. PUCK LINE (-1.5 / +1.5 standard NHL half-point strike)
    home_spread_dk = espn_client.safe_float(row.get("home_spread"))
    away_spread_dk = espn_client.safe_float(row.get("away_spread"))
    if home_spread_dk is not None and away_spread_dk is None:
        away_spread_dk = round(-home_spread_dk, 2)
    elif away_spread_dk is not None and home_spread_dk is None:
        home_spread_dk = round(-away_spread_dk, 2)
    home_sp_odds_dk = espn_client.parse_american_odds(row.get("home_spread_odds"))
    away_sp_odds_dk = espn_client.parse_american_odds(row.get("away_spread_odds"))
    home_pl_imp_dk, away_pl_imp_dk = american_to_implied_prob(home_sp_odds_dk), american_to_implied_prob(away_sp_odds_dk)
    dk_home_pl_nv, _ = devig_two_way(home_pl_imp_dk, away_pl_imp_dk)

    # Collect tight ±1.5 exchange spread quotes
    pl_quotes: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    pl_mids_h_m15: List[float] = []
    pl_mids_h_p15: List[float] = []
    pl_venues_seen: List[str] = []
    for venue in ("KAL", "PMUS"):
        vsp = (bundle.get(venue) or {}).get("spreads") or {}
        for (fav_t, ln), q in vsp.items():
            if abs(abs(ln) - 1.5) > 1e-4:
                continue
            opp_t = away if fav_t == home else home
            pl_quotes.setdefault((fav_t, -1.5), []).append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            pl_quotes.setdefault((opp_t, 1.5), []).append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                pl_venues_seen.append(venue)
                if fav_t == home:
                    pl_mids_h_m15.append(q["yes_mid"])
                else:
                    pl_mids_h_p15.append(round(1.0 - q["yes_mid"], 4))

    # Determine primary half-point spread orientation for dashboard/prior
    if pl_mids_h_m15 and not pl_mids_h_p15:
        eff_home_sp = -1.5
        home_pl_nv = float(np.mean(pl_mids_h_m15))
        mkt_source_pl = "+".join(dict.fromkeys(pl_venues_seen))
    elif pl_mids_h_p15 and not pl_mids_h_m15:
        eff_home_sp = 1.5
        home_pl_nv = float(np.mean(pl_mids_h_p15))
        mkt_source_pl = "+".join(dict.fromkeys(pl_venues_seen))
    elif pl_mids_h_m15 and pl_mids_h_p15:
        if home_spread_dk is not None and home_spread_dk > 0:
            eff_home_sp, home_pl_nv = 1.5, float(np.mean(pl_mids_h_p15))
        else:
            eff_home_sp, home_pl_nv = -1.5, float(np.mean(pl_mids_h_m15))
        mkt_source_pl = "+".join(dict.fromkeys(pl_venues_seen))
    else:
        eff_home_sp = home_spread_dk if home_spread_dk is not None else -1.5
        home_pl_nv = dk_home_pl_nv
        mkt_source_pl = "DK" if dk_home_pl_nv is not None else ""

    eff_away_sp = round(-eff_home_sp, 2)
    home_pl_raw, home_pl_push = puck_line_prob_and_push_for_spread(grid_info, eff_home_sp, is_home=True)
    away_pl_raw, away_pl_push = puck_line_prob_and_push_for_spread(grid_info, eff_away_sp, is_home=False)
    home_pl_prob = _bayes_market_shrink(home_pl_raw, home_pl_nv, W_MKT_SIDE)
    away_pl_prob = 1.0 - home_pl_prob

    pl_meta = _empty_ex_meta("pl")
    pl_pick, pl_team, pl_side, pl_line, pl_odds, pl_sweet, pl_stake = "PASS", "", "", eff_home_sp, None, 0, 0.0
    pl_prob, pl_imp, pl_ev, pl_lean, pl_lean_ev = None, None, None, "", None

    ex_pl_cands: List[Tuple[float, str, str, float, float, Dict[str, Any]]] = []
    ex_pl_leans: List[Tuple[float, str]] = []
    ex_pl_all: List[Tuple[float, float, float, float, Dict[str, Any]]] = []
    for (t_abbr, sp_ln), qlist in pl_quotes.items():
        is_h = t_abbr == home
        side_nm = "home" if is_h else "away"
        p_raw_s, _ = puck_line_prob_and_push_for_spread(grid_info, sp_ln, is_home=is_h)
        tight_mids = [q["bid"] + 0.5 * q["spread"] for q in qlist if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR]
        nv_s = float(np.mean(tight_mids)) if tight_mids else None
        p_shr = _bayes_market_shrink(p_raw_s, nv_s, W_MKT_SIDE)
        res = _eval_exchange_quotes(p_shr, qlist, TRUE_EV_PL_MIN, PROB_EDGE_PL_MIN)
        if res is None:
            continue
        act = res["active"]
        sign_s = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
        ex_pl_all.append((act["ev"], sp_ln, p_shr, act["cost"], res))
        if res["qualifies"]:
            ex_pl_cands.append((act["ev"], t_abbr, side_nm, sp_ln, p_shr, res))
        elif act["ev"] >= LEAN_TRUE_EV_MIN and act["edge"] >= LEAN_PROB_EDGE_MIN:
            ex_pl_leans.append((act["ev"], f"{t_abbr} {sign_s} ({int(round(act['price']*100))}¢ {act['venue']})"))

    if ex_pl_all:
        if ex_pl_cands:
            ex_pl_cands.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_team, pl_side, pl_line, pl_prob, sel = ex_pl_cands[0]
            act = sel["active"]
            pl_odds = exchanges.price_to_american(act["price"])
            pl_imp = round(act["cost"], 4)
            sign_s = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
            pl_pick = f"{pl_team} {sign_s} ({int(round(act['price']*100))}¢ {act['venue']})"
            pl_sweet = int(pl_ev >= SWEET_SPOT_TRUE_EV_MIN)
            pl_stake, _ = compute_kelly_stake_from_b(pl_prob, (1.0 - act["cost"]) / act["cost"])
            pl_meta = _pack_ex_meta("pl", sel)
        else:
            ex_pl_all.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_line, pl_prob, pl_imp, sel = ex_pl_all[0]
            pl_meta = _pack_ex_meta("pl", sel)
            if ex_pl_leans:
                ex_pl_leans.sort(key=lambda x: x[0], reverse=True)
                pl_lean_ev, pl_lean = ex_pl_leans[0]
    else:
        # DK fallback
        dk_cands, dk_leans, dk_all = [], [], []
        for t_abbr, side_nm, sp_ln, odds_v, p_w, imp_p, push_p in (
            (home, "home", home_spread_dk, home_sp_odds_dk, home_pl_prob, home_pl_imp_dk, home_pl_push),
            (away, "away", away_spread_dk, away_sp_odds_dk, away_pl_prob, away_pl_imp_dk, away_pl_push),
        ):
            ev_v = compute_true_ev(p_w, odds_v, p_push=push_p)
            if ev_v is None or sp_ln is None or odds_v is None or imp_p is None:
                continue
            edge_v = p_w - imp_p
            sign_s = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
            dk_all.append((ev_v, sp_ln, p_w, imp_p))
            if ev_v >= TRUE_EV_PL_MIN and edge_v >= PROB_EDGE_PL_MIN:
                dk_cands.append((ev_v, t_abbr, side_nm, sp_ln, odds_v, p_w, imp_p, push_p))
            elif ev_v >= LEAN_TRUE_EV_MIN and edge_v >= LEAN_PROB_EDGE_MIN:
                dk_leans.append((ev_v, f"{t_abbr} {sign_s} ({format_american(odds_v)})"))
        if dk_cands:
            dk_cands.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp, push_sel = dk_cands[0]
            sign_s = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
            pl_pick = f"{pl_team} {sign_s} ({format_american(pl_odds)})"
            pl_sweet = int(pl_ev >= SWEET_SPOT_TRUE_EV_MIN)
            pl_stake, _ = compute_kelly_stake(pl_prob, pl_odds, p_push=push_sel)
            pl_meta.update({"pl_venue": "DK", "pl_exec_mode": "BOOK", "pl_min_odds": compute_min_playable_odds(pl_prob, TRUE_EV_PL_MIN, push_sel), "pl_outlier": int(pl_ev >= OUTLIER_EV_ALERT_MIN)})
        elif dk_all:
            dk_all.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_line, pl_prob, pl_imp = dk_all[0]
            if dk_leans:
                dk_leans.sort(key=lambda x: x[0], reverse=True)
                pl_lean_ev, pl_lean = dk_leans[0]

    # Single-Best-Side Rule: Never double-bet correlated ML + PL on the same team
    if ml_pick != "PASS" and pl_pick != "PASS" and ml_team == pl_team:
        if (pl_ev or 0.0) >= (ml_ev or 0.0):
            ml_lean, ml_lean_ev = ml_pick, ml_ev
            ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
            ml_meta = _empty_ex_meta("ml")
        else:
            pl_lean, pl_lean_ev = pl_pick, pl_ev
            pl_pick, pl_team, pl_side, pl_odds, pl_sweet, pl_stake = "PASS", "", "", None, 0, 0.0
            pl_meta = _empty_ex_meta("pl")

    # 3. GAME TOTALS — Strict half-point 5.5 / 6.5 on exchanges -> DK fallback
    tot_line_dk = espn_client.safe_float(row.get("total_line"))
    over_odds_dk = espn_client.parse_american_odds(row.get("over_odds"))
    under_odds_dk = espn_client.parse_american_odds(row.get("under_odds"))
    over_imp_dk, under_imp_dk = american_to_implied_prob(over_odds_dk), american_to_implied_prob(under_odds_dk)
    dk_over_nv, _ = devig_two_way(over_imp_dk, under_imp_dk)

    tot_quotes: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    tot_mids_by_line: Dict[float, List[float]] = {}
    tot_venues_by_line: Dict[float, List[str]] = {}
    for venue in ("KAL", "PMUS"):
        vtot = (bundle.get(venue) or {}).get("totals") or {}
        for ln, q in vtot.items():
            if ln not in (5.5, 6.5):
                continue
            tot_quotes.setdefault(("OVER", ln), []).append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            tot_quotes.setdefault(("UNDER", ln), []).append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                tot_mids_by_line.setdefault(ln, []).append(q["yes_mid"])
                tot_venues_by_line.setdefault(ln, []).append(venue)

    if tot_mids_by_line:
        if tot_line_dk in tot_mids_by_line:
            eval_line = float(tot_line_dk)
        else:
            eval_line = min(tot_mids_by_line.keys(), key=lambda x: abs(float(np.mean(tot_mids_by_line[x])) - 0.50))
        over_nv = float(np.mean(tot_mids_by_line[eval_line]))
        mkt_source_tot = "+".join(dict.fromkeys(tot_venues_by_line[eval_line]))
    else:
        eval_line = float(tot_line_dk) if tot_line_dk is not None else 6.0
        over_nv = dk_over_nv
        mkt_source_tot = "DK" if dk_over_nv is not None else ""

    tot_probs_base = discrete_total_probs(lambda_total, eval_line, platt_a=platt_a, platt_b=platt_b, disp=tot_disp)
    over_raw, push_prob = tot_probs_base["over_prob"], tot_probs_base["p_push"]
    over_prob = _bayes_market_shrink(over_raw, over_nv, W_MKT_TOTAL) if over_nv is not None else over_raw
    under_prob = 1.0 - over_prob

    tot_meta = _empty_ex_meta("total")
    tot_pick, tot_side, tot_ln, tot_odds, tot_sweet, tot_stake = "PASS", "", eval_line, None, 0, 0.0
    tot_prob, tot_imp, tot_ev, tot_lean, tot_lean_ev = None, None, None, "", None

    ex_t_cands: List[Tuple[float, str, float, float, Dict[str, Any]]] = []
    ex_t_leans: List[Tuple[float, str]] = []
    ex_t_all: List[Tuple[float, float, float, float, Dict[str, Any]]] = []
    for (side_nm, ln), qlist in tot_quotes.items():
        tp = discrete_total_probs(lambda_total, ln, platt_a=platt_a, platt_b=platt_b, disp=tot_disp)
        p_raw_s = tp["over_prob"] if side_nm == "OVER" else tp["under_prob"]
        tight_mids = [q["bid"] + 0.5 * q["spread"] for q in qlist if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR]
        nv_s = float(np.mean(tight_mids)) if tight_mids else None
        p_shr = _bayes_market_shrink(p_raw_s, nv_s, W_MKT_TOTAL)
        res = _eval_exchange_quotes(p_shr, qlist, TRUE_EV_TOTAL_MIN, PROB_EDGE_TOTAL_MIN)
        if res is None:
            continue
        act = res["active"]
        ex_t_all.append((act["ev"], ln, p_shr, act["cost"], res))
        if res["qualifies"]:
            ex_t_cands.append((act["ev"], side_nm, ln, p_shr, res))
        elif act["ev"] >= LEAN_TRUE_EV_MIN and act["edge"] >= LEAN_PROB_EDGE_MIN:
            ex_t_leans.append((act["ev"], f"{side_nm} {ln:g} ({int(round(act['price']*100))}¢ {act['venue']})"))

    if ex_t_all:
        if ex_t_cands:
            ex_t_cands.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_side, tot_ln, tot_prob, sel = ex_t_cands[0]
            act = sel["active"]
            tot_odds = exchanges.price_to_american(act["price"])
            tot_imp = round(act["cost"], 4)
            tot_pick = f"{tot_side} {tot_ln:g} ({int(round(act['price']*100))}¢ {act['venue']})"
            tot_sweet = int(tot_ev >= SWEET_SPOT_TRUE_EV_MIN)
            tot_stake, _ = compute_kelly_stake_from_b(tot_prob, (1.0 - act["cost"]) / act["cost"])
            tot_meta = _pack_ex_meta("total", sel)
        else:
            ex_t_all.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_ln, tot_prob, tot_imp, sel = ex_t_all[0]
            tot_meta = _pack_ex_meta("total", sel)
            if ex_t_leans:
                ex_t_leans.sort(key=lambda x: x[0], reverse=True)
                tot_lean_ev, tot_lean = ex_t_leans[0]
    else:
        # DK fallback
        dk_cands, dk_leans, dk_all = [], [], []
        for side_nm, odds_v, p_w, imp_p in (("OVER", over_odds_dk, over_prob, over_imp_dk), ("UNDER", under_odds_dk, under_prob, under_imp_dk)):
            ev_v = compute_true_ev(p_w, odds_v, p_push=push_prob) if tot_line_dk is not None else None
            if ev_v is None or tot_line_dk is None or odds_v is None or imp_p is None:
                continue
            edge_v = p_w - imp_p
            dk_all.append((ev_v, p_w, imp_p))
            if ev_v >= TRUE_EV_TOTAL_MIN and edge_v >= PROB_EDGE_TOTAL_MIN:
                dk_cands.append((ev_v, side_nm, tot_line_dk, odds_v, p_w, imp_p))
            elif ev_v >= LEAN_TRUE_EV_MIN and edge_v >= LEAN_PROB_EDGE_MIN:
                dk_leans.append((ev_v, f"{side_nm} {tot_line_dk:g} ({format_american(odds_v)})"))
        if dk_cands:
            dk_cands.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_side, tot_ln, tot_odds, tot_prob, tot_imp = dk_cands[0]
            tot_pick = f"{tot_side} {tot_ln:g} ({format_american(tot_odds)})"
            tot_sweet = int(tot_ev >= SWEET_SPOT_TRUE_EV_MIN)
            tot_stake, _ = compute_kelly_stake(tot_prob, tot_odds, p_push=push_prob)
            tot_meta.update({"total_venue": "DK", "total_exec_mode": "BOOK", "total_min_odds": compute_min_playable_odds(tot_prob, TRUE_EV_TOTAL_MIN, push_prob), "total_outlier": int(tot_ev >= OUTLIER_EV_ALERT_MIN)})
        elif dk_all:
            dk_all.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_prob, tot_imp = dk_all[0]
            if dk_leans:
                dk_leans.sort(key=lambda x: x[0], reverse=True)
                tot_lean_ev, tot_lean = dk_leans[0]

    return {
        "regime": config.REGIME_VERSION,
        "lambda_home": round(lambda_home, 3), "lambda_away": round(lambda_away, 3), "lambda_total": round(lambda_total, 3),
        "reg_tie_prob": round(grid_info["p_reg_tie"], 4),
        "raw_home_win_prob": round(home_win_raw, 4), "raw_away_win_prob": round(away_win_raw, 4),
        "raw_home_pl_prob": round(home_pl_raw, 4), "raw_away_pl_prob": round(away_pl_raw, 4),
        "raw_over_prob": round(over_raw, 4), "raw_under_prob": round(1.0 - over_raw, 4),
        "mkt_home_nv": round(home_ml_nv, 4) if home_ml_nv is not None else None,
        "mkt_home_pl_nv": round(home_pl_nv, 4) if home_pl_nv is not None else None,
        "mkt_over_nv": round(over_nv, 4) if over_nv is not None else None,
        "mkt_source_ml": mkt_source_ml, "mkt_source_pl": mkt_source_pl, "mkt_source_tot": mkt_source_tot,
        "home_win_prob": round(home_win_prob, 4), "away_win_prob": round(away_win_prob, 4),
        "home_pl_prob": round(home_pl_prob, 4), "away_pl_prob": round(away_pl_prob, 4),
        "p_home_minus_1_5": round(grid_info["p_home_minus_1_5"], 4), "p_away_minus_1_5": round(grid_info["p_away_minus_1_5"], 4),
        "over_prob": round(over_prob, 4), "under_prob": round(under_prob, 4), "total_push_prob": round(push_prob, 4),
        "home_ml": home_ml_dk, "away_ml": away_ml_dk,
        "home_spread": home_spread_dk, "away_spread": away_spread_dk,
        "home_spread_odds": home_sp_odds_dk, "away_spread_odds": away_sp_odds_dk,
        "total_line": tot_ln, "over_odds": over_odds_dk, "under_odds": under_odds_dk,
        "ml_pick": ml_pick, "ml_team": ml_team, "ml_side": ml_side, "ml_odds": ml_odds,
        "ml_prob": round(ml_prob, 4) if ml_prob is not None else None,
        "ml_imp_prob": round(ml_imp, 4) if ml_imp is not None else None,
        "ml_ev": round(ml_ev, 4) if ml_ev is not None else None,
        "ml_sweet": ml_sweet, "ml_stake": ml_stake, "ml_lean": ml_lean,
        "ml_lean_ev": round(ml_lean_ev, 4) if ml_lean_ev is not None else None,
        "pl_pick": pl_pick, "pl_team": pl_team, "pl_side": pl_side, "pl_line": pl_line, "pl_odds": pl_odds,
        "pl_prob": round(pl_prob, 4) if pl_prob is not None else None,
        "pl_imp_prob": round(pl_imp, 4) if pl_imp is not None else None,
        "pl_ev": round(pl_ev, 4) if pl_ev is not None else None,
        "pl_sweet": pl_sweet, "pl_stake": pl_stake, "pl_lean": pl_lean,
        "pl_lean_ev": round(pl_lean_ev, 4) if pl_lean_ev is not None else None,
        "total_pick": tot_pick, "total_side": tot_side, "total_odds": tot_odds,
        "total_prob": round(tot_prob, 4) if tot_prob is not None else None,
        "total_imp_prob": round(tot_imp, 4) if tot_imp is not None else None,
        "total_ev": round(tot_ev, 4) if tot_ev is not None else None,
        "total_sweet": tot_sweet, "total_stake": tot_stake, "total_lean": tot_lean,
        "total_lean_ev": round(tot_lean_ev, 4) if tot_lean_ev is not None else None,
        **ml_meta, **pl_meta, **tot_meta,
    }


def _apply_heat_caps(df: pd.DataFrame) -> pd.DataFrame:
    """Enforce per-game 1.75u heat cap, then daily slate 8.00u portfolio cap."""
    if df.empty:
        return df
    out = df.copy()
    stake_cols = ("ml_stake", "pl_stake", "total_stake")
    step = float(config.KELLY_STEP_UNITS)
    floor_u = float(config.KELLY_MIN_RISK_UNITS)
    game_cap = float(config.MAX_GAME_EXPOSURE_UNITS)
    day_cap = float(config.MAX_DAILY_EXPOSURE_UNITS)
    pre_mask = out["game_state"].astype(str).str.lower() == "pre"
    if not pre_mask.any():
        return out

    # 1. Per-game cap
    for idx in out.index[pre_mask]:
        vals = [float(espn_client.safe_float(out.at[idx, c]) or 0.0) for c in stake_cols]
        g_sum = sum(vals)
        if g_sum > game_cap + 1e-6:
            sc = game_cap / g_sum
            for c, v in zip(stake_cols, vals):
                out.at[idx, c] = round(max(floor_u, round((v * sc) / step) * step), 2) if v > 0 else 0.0

    # 2. Daily slate cap
    total_open = sum(float(pd.to_numeric(out.loc[pre_mask, c], errors="coerce").fillna(0.0).sum()) for c in stake_cols)
    if total_open > day_cap + 1e-6 and total_open > 0.0:
        sc = day_cap / total_open
        for c in stake_cols:
            vals = pd.to_numeric(out.loc[pre_mask, c], errors="coerce").fillna(0.0)
            out.loc[pre_mask, c] = vals.apply(lambda v: round(max(floor_u, round((v * sc) / step) * step), 2) if v > 0 else 0.0)
    return out


def project_slate(
    feat_df: pd.DataFrame,
    target_date_et: str,
    use_dailyfaceoff: bool = True,
    exchange_quotes: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Generate calibrated v19 projections priced across Kalshi & Polymarket US (DK fallback)."""
    slate = feat_df[feat_df["game_date_et"].astype(str) == str(target_date_et)].copy()
    if slate.empty:
        return pd.DataFrame(), {}
    slate = slate.sort_values(by=["commence_time_utc", "game_id"], ascending=[True, True]).reset_index(drop=True)

    unified_goal_pipe, _, model_total, model_ml = model.load_models()
    cal = load_calibration_params()
    b2b_def_eff = _extract_learned_b2b_def_effect(unified_goal_pipe)

    X_home = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
    X_away = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
    X_tot = features.get_total_feature_matrix(slate)[model.TOTAL_TRAIN_COLS].copy()
    Xh_u, Xa_u = X_home.copy(), X_away.copy()
    Xh_u["is_home"], Xa_u["is_home"] = 1.0, 0.0
    raw_lam_h = unified_goal_pipe.predict(Xh_u)
    raw_lam_a = unified_goal_pipe.predict(Xa_u)
    raw_lam_t = model_total.predict(X_tot)
    p_logit_ml = model_ml.predict_proba((X_home - X_away)[model.ML_DIFF_COLS].astype(float))[:, 1]

    b2b_teams = {str(r[f"{s}_team"]): bool(float(r.get(f"{s}_is_b2b", 0.0)) >= 0.5) for _, r in slate.iterrows() for s in ("home", "away")}
    inj_report = injuries.compute_team_injury_report(target_date_et, b2b_teams=b2b_teams)
    goalie_map = goalies.resolve_slate_goalies(slate, target_date_et, inj_report, use_dailyfaceoff=use_dailyfaceoff, model_b2b_def_effect=b2b_def_eff)

    w_log, t_a, t_b, tau, eps = cal["w_logit_ml"], cal["temp_a"], cal["temp_b"], cal["tau_tie_pull"], cal["eps_empty_net"]
    tot_w_sum, tot_disp = cal.get("tot_w_sum", 0.0), cal.get("tot_disp", 1.0)
    proj_rows: List[Dict[str, Any]] = []

    for idx, row in slate.iterrows():
        home, away = str(row["home_team"]), str(row["away_team"])
        h_inj, a_inj = inj_report.get(home, {}), inj_report.get(away, {})
        h_g, a_g = goalie_map.get(home, {}), goalie_map.get(away, {})
        h_off, h_def = float(h_inj.get("off_loss", 0.0)), float(h_inj.get("def_loss", 0.0))
        a_off, a_def = float(a_inj.get("off_loss", 0.0)), float(a_inj.get("def_loss", 0.0))
        h_ga, a_ga = float(h_g.get("goalie_ga_adj", 0.0)), float(a_g.get("goalie_ga_adj", 0.0))
        h_ga_r, a_ga_r = float(h_g.get("goalie_ga_adj_raw", h_ga)), float(a_g.get("goalie_ga_adj_raw", a_ga))

        rh_b, ra_b = float(raw_lam_h[idx]), float(raw_lam_a[idx])
        lam_sum = rh_b + ra_b
        cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (rh_b - ra_b)
        cal_h_b = float(np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        cal_a_b = float(np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        lam_h_i = float(np.clip(cal_h_b - h_off + a_def + a_ga, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        lam_a_i = float(np.clip(cal_a_b - a_off + h_def + h_ga, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))

        raw_tot_b = (1.0 - tot_w_sum) * float(raw_lam_t[idx]) + tot_w_sum * lam_sum
        lam_t = float(np.clip(raw_tot_b + cal["tot_mean_shift"] - 0.70 * (h_off + a_off) + 0.80 * (h_def + a_def) + 0.75 * (h_ga_r + a_ga_r), 3.50, 9.50))

        base_g = build_poisson_grid(cal_h_b, cal_a_b, tau_tie=tau, eps_en=eps)
        adj_g = build_poisson_grid(lam_h_i, lam_a_i, tau_tie=tau, eps_en=eps)
        raw_blend = float(np.clip(w_log * float(p_logit_ml[idx]) + (1.0 - w_log) * base_g["home_win_prob"], 0.01, 0.99))
        temp_p = float(np.clip(expit(t_a + t_b * logit(raw_blend)), 0.02, 0.98))
        blended_ml = float(np.clip(expit(logit(temp_p) + float(logit(np.clip(adj_g["home_win_prob"], 0.02, 0.98)) - logit(np.clip(base_g["home_win_prob"], 0.02, 0.98)))), 0.02, 0.98))

        lam_h, lam_a, coh_g = _solve_coherent_lambdas(lam_h_i, lam_a_i, blended_ml, tau=tau, eps=eps)
        ex_bundle = _game_exchange_bundle(exchange_quotes, away, home)
        mkt = _evaluate_matchup_markets(row, lam_h, lam_a, lam_t, coh_g, cal["tot_platt_a"], cal["tot_platt_b"], tot_disp=tot_disp, ex_bundle=ex_bundle)

        a_st, h_st = str(a_g.get("goalie_status") or "Projected"), str(h_g.get("goalie_status") or "Projected")
        a_ready, h_ready = int(a_st in ("Confirmed", "Likely")), int(h_st in ("Confirmed", "Likely"))

        proj_rows.append({
            "game_id": str(row["game_id"]), "game_date_et": str(row["game_date_et"]),
            "commence_time_utc": str(row.get("commence_time_utc") or ""),
            "commence_time_ct": str(row.get("commence_time_ct") or "TBD CT"),
            "game_state": str(row.get("game_state") or "pre"), "status_desc": str(row.get("status_desc") or ""),
            "home_score": espn_client.safe_int(row.get("home_score")), "away_score": espn_client.safe_int(row.get("away_score")),
            "is_so": espn_client.safe_int(row.get("is_so")) or 0, "is_ot_so": espn_client.safe_int(row.get("is_ot_so")) or 0,
            "away_team": away, "home_team": home, "odds_provider": str(row.get("odds_provider") or ""),
            "away_goalie": str(a_g.get("goalie_short") or "TBD"), "away_goalie_status": a_st,
            "away_goalie_icon": str(a_g.get("status_icon") or "🔄"), "away_goalie_ready": a_ready,
            "away_goalie_sv": float(a_g.get("goalie_sv_pct", 0.902)), "away_goalie_gsax": float(a_g.get("goalie_gsax_60", 0.0)),
            "away_goalie_adj": a_ga, "away_goalie_adj_raw": a_ga_r,
            "home_goalie": str(h_g.get("goalie_short") or "TBD"), "home_goalie_status": h_st,
            "home_goalie_icon": str(h_g.get("status_icon") or "🔄"), "home_goalie_ready": h_ready,
            "home_goalie_sv": float(h_g.get("goalie_sv_pct", 0.902)), "home_goalie_gsax": float(h_g.get("goalie_gsax_60", 0.0)),
            "home_goalie_adj": h_ga, "home_goalie_adj_raw": h_ga_r,
            "goalies_ready": int(a_ready == 1 and h_ready == 1),
            "raw_lambda_home": round(rh_b, 3), "raw_lambda_away": round(ra_b, 3), "raw_lambda_total": round(raw_tot_b, 3),
            "home_inj_off": round(h_off, 3), "home_inj_def": round(h_def, 3),
            "away_inj_off": round(a_off, 3), "away_inj_def": round(a_def, 3),
            "home_is_b2b": int(float(row.get("home_is_b2b", 0.0)) >= 0.5),
            "away_is_b2b": int(float(row.get("away_is_b2b", 0.0)) >= 0.5),
            "home_sv_pct_10g": round(float(row.get("home_sv_pct_10g", 0.900)), 4),
            "away_sv_pct_10g": round(float(row.get("away_sv_pct_10g", 0.900)), 4),
            "home_xg_pct_5v5": round(float(row.get("home_xg_pct_5v5", 0.500)), 4),
            "away_xg_pct_5v5": round(float(row.get("away_xg_pct_5v5", 0.500)), 4),
            "home_shot_share": round(float(row.get("home_shot_share_side", 0.500)), 4),
            "away_shot_share": round(float(row.get("away_shot_share_side", 0.500)), 4),
            **mkt,
        })

    return _apply_heat_caps(pd.DataFrame(proj_rows)), inj_report
