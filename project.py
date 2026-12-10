from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import poisson

import config
import espn_client
import features
import injuries
import model


def load_calibration_params() -> Tuple[float, float]:
    """Load empirical out-of-fold goalie-pull calibration (tau, eps) from model_meta.json."""
    if not config.MODEL_META_JSON.exists():
        return (0.0, 0.0)
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cal = meta.get("calibration") or {}
        tau = float(cal.get("tau_tie_pull", 0.0))
        eps = float(cal.get("eps_empty_net", 0.0))
        return (tau, eps)
    except Exception:
        return (0.0, 0.0)


def american_to_implied_prob(odds: Optional[int]) -> Optional[float]:
    """Convert valid American odds (abs >= 100) to implied probability [0, 1]."""
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return abs(parsed) / (abs(parsed) + 100.0)
    return 100.0 / (parsed + 100.0)


def american_to_profit_per_unit(odds: Optional[int]) -> Optional[float]:
    """Return net profit for a 1.0u risk bet at American odds."""
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return 100.0 / abs(parsed)
    return parsed / 100.0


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
    """
    Construct the exact (max_goals+1) x (max_goals+1) joint Poisson regulation score matrix
    with empirical out-of-fold goalie-pull calibration (tau -> OT ties, eps -> empty-netters)
    and derive Moneyline and Puck Line probabilities.
    """
    if tau_tie is None or eps_en is None:
        loaded_tau, loaded_eps = load_calibration_params()
        tau = loaded_tau if tau_tie is None else float(tau_tie)
        eps = loaded_eps if eps_en is None else float(eps_en)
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

    # Apply probability-conserving late-game goalie-pull calibration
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
    p_home_plus_1_5 = 1.0 - p_away_minus_1_5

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
    """Calculate exact cover probability for any NHL Puck Line spread."""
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
    lambda_total: float, book_total: float, max_total: int = 24
) -> Dict[str, float]:
    """
    Compute exact discrete Poisson Over/Under probabilities for book lines (5.5, 6.0, 6.5).
    On integer lines like 6.0, excludes pushes when computing conditional Over/Under win probs.
    """
    t = np.arange(0, max_total + 1)
    pmf = poisson.pmf(t, lambda_total)
    pmf = pmf / pmf.sum()

    p_over_raw = float(pmf[t > book_total + 1e-9].sum())
    p_under_raw = float(pmf[t < book_total - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_total) <= 1e-9].sum())

    decisive = p_over_raw + p_under_raw
    if decisive > 1e-9:
        p_over_nopush = p_over_raw / decisive
        p_under_nopush = p_under_raw / decisive
    else:
        p_over_nopush = 0.5
        p_under_nopush = 0.5

    return {
        "p_over_raw": p_over_raw,
        "p_under_raw": p_under_raw,
        "p_push": p_push,
        "over_prob": p_over_nopush,
        "under_prob": p_under_nopush,
    }


def _evaluate_matchup_markets(
    row: pd.Series,
    lambda_home: float,
    lambda_away: float,
    lambda_total: float,
    tau: float,
    eps: float,
) -> Dict[str, Any]:
    """Evaluate Moneyline (+EV), Puck Line (-1.5/+1.5), and Totals (5.5/6.0/6.5) via EV_Edge%."""
    home = str(row["home_team"])
    away = str(row["away_team"])

    grid_info = build_poisson_grid(lambda_home, lambda_away, tau_tie=tau, eps_en=eps)
    home_win_prob = grid_info["home_win_prob"]
    away_win_prob = grid_info["away_win_prob"]

    # 1. Moneyline +EV Evaluation (EV_Edge >= +4.0% AND Model Win Prob >= 45.0%)
    home_ml = espn_client.parse_american_odds(row.get("home_ml"))
    away_ml = espn_client.parse_american_odds(row.get("away_ml"))
    home_ml_imp = american_to_implied_prob(home_ml)
    away_ml_imp = american_to_implied_prob(away_ml)

    home_ml_ev = (home_win_prob - home_ml_imp) if home_ml_imp is not None else None
    away_ml_ev = (away_win_prob - away_ml_imp) if away_ml_imp is not None else None

    ml_candidates: List[Tuple[float, str, str, int, float, float]] = []
    if (
        home_ml_ev is not None
        and home_ml is not None
        and home_ml_ev >= config.EV_EDGE_ML_MIN
        and home_win_prob >= config.ML_MIN_WIN_PROB
    ):
        ml_candidates.append(
            (home_ml_ev, home, "home", home_ml, home_win_prob, home_ml_imp or 0.0)
        )
    if (
        away_ml_ev is not None
        and away_ml is not None
        and away_ml_ev >= config.EV_EDGE_ML_MIN
        and away_win_prob >= config.ML_MIN_WIN_PROB
    ):
        ml_candidates.append(
            (away_ml_ev, away, "away", away_ml, away_win_prob, away_ml_imp or 0.0)
        )

    if ml_candidates:
        ml_candidates.sort(key=lambda x: x[0], reverse=True)
        ml_ev, ml_team, ml_side, ml_odds, ml_prob, ml_imp = ml_candidates[0]
        ml_pick = f"{ml_team} ML ({format_american(ml_odds)})"
        ml_sweet = int(ml_ev >= config.SWEET_SPOT_EV_MIN)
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

    # 2. Puck Line (-1.5 / +1.5) Evaluation purely by EV_Edge%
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
    if (
        home_pl_ev is not None
        and home_spread is not None
        and home_sp_odds is not None
        and home_pl_ev >= config.EV_EDGE_PL_MIN
    ):
        pl_candidates.append(
            (home_pl_ev, home, "home", home_spread, home_sp_odds, home_pl_prob, home_pl_imp or 0.0)
        )
    if (
        away_pl_ev is not None
        and away_spread is not None
        and away_sp_odds is not None
        and away_pl_ev >= config.EV_EDGE_PL_MIN
    ):
        pl_candidates.append(
            (away_pl_ev, away, "away", away_spread, away_sp_odds, away_pl_prob, away_pl_imp or 0.0)
        )

    if pl_candidates:
        pl_candidates.sort(key=lambda x: x[0], reverse=True)
        pl_ev, pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp = pl_candidates[0]
        pl_sign = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
        pl_pick = f"{pl_team} {pl_sign} ({format_american(pl_odds)})"
        pl_sweet = int(pl_ev >= config.SWEET_SPOT_EV_MIN)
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

    # 3. Exact Discrete Totals (5.5 / 6.0 / 6.5) Evaluation purely by EV_Edge%
    total_line = espn_client.safe_float(row.get("total_line"))
    over_odds = espn_client.parse_american_odds(row.get("over_odds"))
    under_odds = espn_client.parse_american_odds(row.get("under_odds"))

    if total_line is not None:
        tot_probs = discrete_total_probs(lambda_total, total_line)
        over_prob = tot_probs["over_prob"]
        under_prob = tot_probs["under_prob"]
        push_prob = tot_probs["p_push"]
    else:
        tot_probs = discrete_total_probs(lambda_total, 6.0)
        over_prob = tot_probs["over_prob"]
        under_prob = tot_probs["under_prob"]
        push_prob = tot_probs["p_push"]

    over_imp = american_to_implied_prob(over_odds)
    under_imp = american_to_implied_prob(under_odds)
    over_ev = (over_prob - over_imp) if (total_line is not None and over_imp is not None) else None
    under_ev = (under_prob - under_imp) if (total_line is not None and under_imp is not None) else None

    tot_candidates: List[Tuple[float, str, float, int, float, float]] = []
    if (
        over_ev is not None
        and total_line is not None
        and over_odds is not None
        and over_ev >= config.EV_EDGE_TOTAL_MIN
    ):
        tot_candidates.append(
            (over_ev, "OVER", total_line, over_odds, over_prob, over_imp or 0.0)
        )
    if (
        under_ev is not None
        and total_line is not None
        and under_odds is not None
        and under_ev >= config.EV_EDGE_TOTAL_MIN
    ):
        tot_candidates.append(
            (under_ev, "UNDER", total_line, under_odds, under_prob, under_imp or 0.0)
        )

    if tot_candidates:
        tot_candidates.sort(key=lambda x: x[0], reverse=True)
        tot_ev, tot_side, tot_ln, tot_odds, tot_prob, tot_imp = tot_candidates[0]
        tot_pick = f"{tot_side} {tot_ln:g} ({format_american(tot_odds)})"
        tot_sweet = int(tot_ev >= config.SWEET_SPOT_EV_MIN)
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

    return {
        "lambda_home": round(lambda_home, 3),
        "lambda_away": round(lambda_away, 3),
        "lambda_total": round(lambda_total, 3),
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
        "ml_pick": ml_pick,
        "ml_team": ml_team,
        "ml_side": ml_side,
        "ml_odds": ml_odds,
        "ml_prob": round(ml_prob, 4) if ml_prob is not None else None,
        "ml_imp_prob": round(ml_imp, 4) if ml_imp is not None else None,
        "ml_ev": round(ml_ev, 4) if ml_ev is not None else None,
        "ml_sweet": ml_sweet,
        "pl_pick": pl_pick,
        "pl_team": pl_team,
        "pl_side": pl_side,
        "pl_line": pl_line,
        "pl_odds": pl_odds,
        "pl_prob": round(pl_prob, 4) if pl_prob is not None else None,
        "pl_imp_prob": round(pl_imp, 4) if pl_imp is not None else None,
        "pl_ev": round(pl_ev, 4) if pl_ev is not None else None,
        "pl_sweet": pl_sweet,
        "total_pick": tot_pick,
        "total_side": tot_side,
        "total_odds": tot_odds,
        "total_prob": round(tot_prob, 4) if tot_prob is not None else None,
        "total_imp_prob": round(tot_imp, 4) if tot_imp is not None else None,
        "total_ev": round(tot_ev, 4) if tot_ev is not None else None,
        "total_sweet": tot_sweet,
    }


def project_slate(
    feat_df: pd.DataFrame,
    target_date_et: str,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """
    Generate live Poisson projections & +EV signals for all games on target_date_et.
    Returns (projections_df, injury_report_by_team).
    """
    slate = feat_df[feat_df["game_date_et"].astype(str) == str(target_date_et)].copy()
    if slate.empty:
        return pd.DataFrame(), {}

    slate = slate.sort_values(
        by=["commence_time_utc", "game_id"], ascending=[True, True]
    ).reset_index(drop=True)

    model_home, model_away, model_total = model.load_models()
    tau, eps = load_calibration_params()

    X_home = features.get_side_feature_matrix(slate, "home")
    X_away = features.get_side_feature_matrix(slate, "away")
    X_tot = features.get_total_feature_matrix(slate)

    raw_lam_h = model_home.predict(X_home)
    raw_lam_a = model_away.predict(X_away)
    raw_lam_t = model_total.predict(X_tot)

    b2b_teams: Dict[str, bool] = {}
    for _, r in slate.iterrows():
        b2b_teams[str(r["home_team"])] = bool(float(r.get("home_is_b2b", 0.0)) >= 0.5)
        b2b_teams[str(r["away_team"])] = bool(float(r.get("away_is_b2b", 0.0)) >= 0.5)

    inj_report = injuries.compute_team_injury_report(target_date_et, b2b_teams=b2b_teams)

    proj_rows: List[Dict[str, Any]] = []
    for idx, row in slate.iterrows():
        home = str(row["home_team"])
        away = str(row["away_team"])

        h_inj = inj_report.get(home, {})
        a_inj = inj_report.get(away, {})

        h_off_loss = float(h_inj.get("off_loss", 0.0))
        h_def_loss = float(h_inj.get("def_loss", 0.0)) + float(
            h_inj.get("b2b_goalie_adj", 0.0)
        )
        a_off_loss = float(a_inj.get("off_loss", 0.0))
        a_def_loss = float(a_inj.get("def_loss", 0.0)) + float(
            a_inj.get("b2b_goalie_adj", 0.0)
        )

        lam_h = float(
            np.clip(
                float(raw_lam_h[idx]) - h_off_loss + a_def_loss,
                config.MIN_EXPECTED_GOALS,
                config.MAX_EXPECTED_GOALS,
            )
        )
        lam_a = float(
            np.clip(
                float(raw_lam_a[idx]) - a_off_loss + h_def_loss,
                config.MIN_EXPECTED_GOALS,
                config.MAX_EXPECTED_GOALS,
            )
        )
        lam_t = float(
            np.clip(
                float(raw_lam_t[idx]) - h_off_loss - a_off_loss + h_def_loss + a_def_loss,
                3.50,
                9.50,
            )
        )

        mkt = _evaluate_matchup_markets(row, lam_h, lam_a, lam_t, tau, eps)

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
                "is_ot_so": espn_client.safe_int(row.get("is_ot_so")) or 0,
                "away_team": away,
                "home_team": home,
                "odds_provider": str(row.get("odds_provider") or ""),
                "raw_lambda_home": round(float(raw_lam_h[idx]), 3),
                "raw_lambda_away": round(float(raw_lam_a[idx]), 3),
                "raw_lambda_total": round(float(raw_lam_t[idx]), 3),
                "home_inj_off": round(h_off_loss, 3),
                "home_inj_def": round(h_def_loss, 3),
                "away_inj_off": round(a_off_loss, 3),
                "away_inj_def": round(a_def_loss, 3),
                "home_is_b2b": int(float(row.get("home_is_b2b", 0.0)) >= 0.5),
                "away_is_b2b": int(float(row.get("away_is_b2b", 0.0)) >= 0.5),
                "home_sv_pct_10g": round(float(row.get("home_sv_pct_10g", 0.900)), 4),
                "away_sv_pct_10g": round(float(row.get("away_sv_pct_10g", 0.900)), 4),
                "home_shot_share": round(float(row.get("home_shot_share_side", 0.500)), 4),
                "away_shot_share": round(float(row.get("away_shot_share_side", 0.500)), 4),
                **mkt,
            }
        )

    return pd.DataFrame(proj_rows), inj_report
