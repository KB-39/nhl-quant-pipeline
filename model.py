from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

CAL_VERSION = 20
ALPHA_GRID = np.logspace(1.5, 4.5, 28)
C_GRID = np.logspace(-3.5, -0.3, 18)
MODEL_ML_PKL = config.MODELS_DIR / "model_ml.pkl"
TRAIN_DECAY_SCALE_GAMES = 1600.0
CAL_DECAY_SCALE_GAMES = 750.0
TOT_SHIFT_DECAY_SCALE_GAMES = 450.0
HOME_UNPEN_SCALE = 10.0

SIDE_TRAIN_COLS = [c for c in features.SIDE_FEATURE_COLS if c != "def_goalie_sv_pct"]
TOTAL_TRAIN_COLS = [c for c in features.TOTAL_FEATURE_COLS if c != "tot_goalie_sv_combined"]

# Drop exact -1x mirror pairs inside (X_home - X_away) so L2 doesn't double-weight them
_MIRROR_DROP_COLS = {"def_xg_pct_5v5_side", "def_corsi_5v5_side", "def_is_b2b"}
ML_DIFF_COLS = [c for c in SIDE_TRAIN_COLS if c not in _MIRROR_DROP_COLS]


def _interleave_home_away(
    X_h: pd.DataFrame, y_h: pd.Series, X_a: pd.DataFrame, y_a: pd.Series, w_games: np.ndarray
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    xh = X_h.copy()
    xh["is_home"] = 1.0
    xh["_g_idx"] = np.arange(len(xh))
    xh["_side_ord"] = 0

    xa = X_a.copy()
    xa["is_home"] = 0.0
    xa["_g_idx"] = np.arange(len(xa))
    xa["_side_ord"] = 1

    yh = pd.Series(y_h.to_numpy(dtype=float), index=xh.index)
    ya = pd.Series(y_a.to_numpy(dtype=float), index=xa.index)
    w_comb = np.concatenate([w_games, w_games])

    comb_X = pd.concat([xh, xa], ignore_index=True)
    comb_y = pd.concat([yh, ya], ignore_index=True)
    order = np.lexsort((comb_X["_side_ord"].to_numpy(), comb_X["_g_idx"].to_numpy()))

    comb_X = comb_X.iloc[order].drop(columns=["_g_idx", "_side_ord"]).reset_index(drop=True)
    comb_y = comb_y.iloc[order].reset_index(drop=True)
    w_comb = w_comb[order]
    return comb_X, comb_y, w_comb


def _fit_weighted_ridge_ts(
    X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray
) -> Tuple[Pipeline, float]:
    tscv = TimeSeriesSplit(n_splits=4)
    best_alpha = float(ALPHA_GRID[len(ALPHA_GRID) // 2])
    best_loss = float("inf")

    y_arr = y.to_numpy(dtype=float)
    n_full = max(float(sample_weight.sum()), 1.0)

    for alpha in ALPHA_GRID:
        fold_errs, fold_ws = [], []
        for tr, va in tscv.split(X):
            alpha_fold = float(alpha) * (max(float(sample_weight[tr].sum()), 1.0) / n_full)
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            reg = Ridge(alpha=alpha_fold)
            reg.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            pred = reg.predict(X_va)
            fold_errs.append(float(np.average((y_arr[va] - pred) ** 2, weights=sample_weight[va])))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_err = float(np.average(fold_errs, weights=fold_ws))
        if avg_err < best_loss:
            best_loss = avg_err
            best_alpha = float(alpha)

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))])
    pipe.fit(X, y_arr, ridge__sample_weight=sample_weight)
    return pipe, best_alpha


def _fit_unpenalized_home_goal_model(
    X_u: pd.DataFrame, y_u: pd.Series, sample_weight: np.ndarray
) -> Tuple[Dict[str, Any], float]:
    """
    Fit 2xN Unified Team-Goal Ridge with is_home effectively unpenalized (scaled 10x after
    standardization -> 100x lower L2 shrinkage). Stored as a pure pickle-safe dict bundle.
    """
    cols_nh = [c for c in X_u.columns if c != "is_home"]
    y_arr = y_u.to_numpy(dtype=float)
    ih_all = (X_u["is_home"].to_numpy(dtype=float) - 0.5) * HOME_UNPEN_SCALE

    tscv = TimeSeriesSplit(n_splits=4)
    best_alpha = float(ALPHA_GRID[len(ALPHA_GRID) // 2])
    best_loss = float("inf")
    n_full = max(float(sample_weight.sum()), 1.0)

    for alpha in ALPHA_GRID:
        fold_errs, fold_ws = [], []
        for tr, va in tscv.split(X_u):
            alpha_fold = float(alpha) * (max(float(sample_weight[tr].sum()), 1.0) / n_full)
            scaler = StandardScaler()
            X_tr = np.column_stack([scaler.fit_transform(X_u.iloc[tr][cols_nh]), ih_all[tr]])
            X_va = np.column_stack([scaler.transform(X_u.iloc[va][cols_nh]), ih_all[va]])
            reg = Ridge(alpha=alpha_fold)
            reg.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            pred = reg.predict(X_va)
            fold_errs.append(float(np.average((y_arr[va] - pred) ** 2, weights=sample_weight[va])))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_err = float(np.average(fold_errs, weights=fold_ws))
        if avg_err < best_loss:
            best_loss = avg_err
            best_alpha = float(alpha)

    scaler_full = StandardScaler()
    X_full = np.column_stack([scaler_full.fit_transform(X_u[cols_nh]), ih_all])
    reg_full = Ridge(alpha=best_alpha)
    reg_full.fit(X_full, y_arr, sample_weight=sample_weight)
    bundle: Dict[str, Any] = {
        "kind": "unpen_home",
        "scaler": scaler_full,
        "ridge": reg_full,
        "cols_nh": cols_nh,
        "home_scale": HOME_UNPEN_SCALE,
    }
    return bundle, best_alpha


def predict_goal_model(goal_bundle: Any, X_df: pd.DataFrame) -> np.ndarray:
    """Predict expected regulation goals from either v20 dict bundle or legacy Pipeline."""
    if isinstance(goal_bundle, dict) and goal_bundle.get("kind") == "unpen_home":
        cols_nh = goal_bundle["cols_nh"]
        h_scale = float(goal_bundle.get("home_scale", HOME_UNPEN_SCALE))
        Xn = goal_bundle["scaler"].transform(X_df[cols_nh])
        ih = (X_df["is_home"].to_numpy(dtype=float) - 0.5) * h_scale
        return goal_bundle["ridge"].predict(np.column_stack([Xn, ih]))
    return goal_bundle.predict(X_df)


def extract_b2b_def_effect(goal_bundle: Any, fallback: float = 0.036) -> float:
    """Extract exact unstandardized goal impact of def_is_b2b from Unified Goal Ridge."""
    try:
        if isinstance(goal_bundle, dict) and goal_bundle.get("kind") == "unpen_home":
            cols_nh = list(goal_bundle["cols_nh"])
            idx = cols_nh.index("def_is_b2b")
            scale = float(goal_bundle["scaler"].scale_[idx])
            coef = float(goal_bundle["ridge"].coef_[idx])
        else:
            col_names = list(SIDE_TRAIN_COLS) + ["is_home"]
            idx = col_names.index("def_is_b2b")
            scale = float(goal_bundle.named_steps["scaler"].scale_[idx])
            coef = float(goal_bundle.named_steps["ridge"].coef_[idx])
        if scale <= 1e-9:
            return fallback
        return float(np.clip(max(0.0, coef / scale), 0.0, 0.15))
    except Exception:
        return fallback


def _fit_weighted_logit_ts(
    X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray
) -> Tuple[Pipeline, float]:
    tscv = TimeSeriesSplit(n_splits=4)
    best_c = 0.02
    best_ll = float("inf")

    y_arr = y.to_numpy(dtype=int)
    n_full = max(float(sample_weight.sum()), 1.0)

    for c_val in C_GRID:
        fold_lls, fold_ws = [], []
        for tr, va in tscv.split(X):
            c_fold = float(c_val) * (n_full / max(float(sample_weight[tr].sum()), 1.0))
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            clf = LogisticRegression(C=c_fold, max_iter=500)
            clf.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            prob = np.clip(clf.predict_proba(X_va)[:, 1], 0.005, 0.995)
            fold_lls.append(float(log_loss(y_arr[va], prob, sample_weight=sample_weight[va])))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_ll = float(np.average(fold_lls, weights=fold_ws))
        if avg_ll < best_ll:
            best_ll = avg_ll
            best_c = float(c_val)

    pipe = Pipeline([("scaler", StandardScaler()), ("logit", LogisticRegression(C=best_c, max_iter=500))])
    pipe.fit(X, y_arr, logit__sample_weight=sample_weight)
    return pipe, best_c


def _walk_forward_unified_and_tot(
    X_home: pd.DataFrame,
    y_home: pd.Series,
    X_away: pd.DataFrame,
    y_away: pd.Series,
    X_tot: pd.DataFrame,
    y_tot: pd.Series,
    y_win: pd.Series,
    w_games: np.ndarray,
    n_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    n_games = len(X_home)
    X_diff = (X_home - X_away)[ML_DIFF_COLS].astype(float)

    oof_home = np.full(n_games, np.nan, dtype=float)
    oof_away = np.full(n_games, np.nan, dtype=float)
    oof_tot = np.full(n_games, np.nan, dtype=float)
    oof_logit = np.full(n_games, np.nan, dtype=float)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    for tr_idx, te_idx in tscv.split(X_home):
        w_tr = w_games[tr_idx] / np.mean(w_games[tr_idx])
        X_u_tr, y_u_tr, w_u_tr = _interleave_home_away(
            X_home.iloc[tr_idx], y_home.iloc[tr_idx], X_away.iloc[tr_idx], y_away.iloc[tr_idx], w_tr
        )
        goal_bundle, _ = _fit_unpenalized_home_goal_model(X_u_tr, y_u_tr, w_u_tr)
        Xh_te, Xa_te = X_home.iloc[te_idx].copy(), X_away.iloc[te_idx].copy()
        Xh_te["is_home"], Xa_te["is_home"] = 1.0, 0.0
        oof_home[te_idx] = predict_goal_model(goal_bundle, Xh_te)
        oof_away[te_idx] = predict_goal_model(goal_bundle, Xa_te)

        ml_pipe, _ = _fit_weighted_logit_ts(X_diff.iloc[tr_idx], y_win.iloc[tr_idx], w_tr)
        oof_logit[te_idx] = ml_pipe.predict_proba(X_diff.iloc[te_idx])[:, 1]

        tot_pipe, _ = _fit_weighted_ridge_ts(X_tot.iloc[tr_idx], y_tot.iloc[tr_idx], w_tr)
        oof_tot[te_idx] = tot_pipe.predict(X_tot.iloc[te_idx])

    valid = ~np.isnan(oof_home)
    yh_v, ya_v, yt_v = y_home.to_numpy(dtype=float)[valid], y_away.to_numpy(dtype=float)[valid], y_tot.to_numpy(dtype=float)[valid]
    ph_v, pa_v, pt_v = oof_home[valid], oof_away[valid], oof_tot[valid]

    side_mae = 0.5 * (mean_absolute_error(yh_v, ph_v) + mean_absolute_error(ya_v, pa_v))
    side_rmse = 0.5 * (np.sqrt(mean_squared_error(yh_v, ph_v)) + np.sqrt(mean_squared_error(ya_v, pa_v)))
    metrics = {
        "home_cv": {"cv_mae": round(float(mean_absolute_error(yh_v, ph_v)), 4), "cv_rmse": round(float(np.sqrt(mean_squared_error(yh_v, ph_v))), 4), "cv_samples": int(valid.sum())},
        "away_cv": {"cv_mae": round(float(mean_absolute_error(ya_v, pa_v)), 4), "cv_rmse": round(float(np.sqrt(mean_squared_error(ya_v, pa_v))), 4), "cv_samples": int(valid.sum())},
        "tot_cv": {"cv_mae": round(float(mean_absolute_error(yt_v, pt_v)), 4), "cv_rmse": round(float(np.sqrt(mean_squared_error(yt_v, pt_v))), 4), "cv_samples": int(valid.sum())},
        "side_cv_mae": round(float(side_mae), 4),
        "side_cv_rmse": round(float(side_rmse), 4),
    }
    return oof_home, oof_away, oof_tot, oof_logit, metrics


def _extract_feature_weights(coefs: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
    pairs = sorted(zip(feature_names, coefs), key=lambda x: abs(float(x[1])), reverse=True)
    return {name: round(float(val), 4) for name, val in pairs}


def ot_adjusted_total_pmf(
    lh: np.ndarray, la: np.ndarray, tau: float, eps: float, scale: float = 1.0, max_total: int = 25
) -> np.ndarray:
    """
    Physical NHL official final-total PMF (T=0..25) directly from the 11x11 regulation Poisson grid:
      - Natural ties (i == j) go to OT/SO (+1 goal -> 2i + 1)
      - 1-goal games (|i - j| == 1): (1-eps-tau) stay i+j, eps empty-net -> i+j+1,
        tau goalie-pull tie + OT -> i+j+2
      - 2+ goal regulation games stay i+j
    Captures NHL's true odd-total spikes (T=5, 7, 9) without NegBin phantom tails.
    """
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    lh_s = np.clip(np.asarray(lh, dtype=float) * float(scale), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    la_s = np.clip(np.asarray(la, dtype=float) * float(scale), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    ph = poisson.pmf(k[None, :], lh_s[:, None]); ph /= ph.sum(axis=1, keepdims=True)
    pa = poisson.pmf(k[None, :], la_s[:, None]); pa /= pa.sum(axis=1, keepdims=True)
    g = ph[:, :, None] * pa[:, None, :]

    n_k = len(k)
    pmf = np.zeros((len(lh_s), max_total + 1), dtype=float)
    for i in range(n_k):
        for j in range(n_k):
            pij = g[:, i, j]
            s = i + j
            diff = abs(i - j)
            if diff == 0:
                if s + 1 <= max_total:
                    pmf[:, s + 1] += pij
            elif diff == 1:
                if s <= max_total:
                    pmf[:, s] += (1.0 - eps - tau) * pij
                if s + 1 <= max_total:
                    pmf[:, s + 1] += eps * pij
                if s + 2 <= max_total:
                    pmf[:, s + 2] += tau * pij
            else:
                if s <= max_total:
                    pmf[:, s] += pij
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return pmf


def _over_prob_from_pmf(pmf: np.ndarray, line: float) -> np.ndarray:
    t = np.arange(pmf.shape[1])
    po = pmf[:, t > line + 1e-9].sum(axis=1)
    pu = pmf[:, t < line - 1e-9].sum(axis=1)
    return np.clip(po / np.maximum(po + pu, 1e-9), 0.01, 0.99)


def _fit_calibration_params(
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    p_logit: np.ndarray,
    y_home_win: np.ndarray,
    y_is_ot: np.ndarray,
    h_sc: np.ndarray,
    a_sc: np.ndarray,
) -> Dict[str, float]:
    n = len(raw_h)
    age = np.arange(n - 1, -1, -1, dtype=float)
    rec_w = np.exp(-age / CAL_DECAY_SCALE_GAMES); rec_w /= np.mean(rec_w)
    rec_w_shift = np.exp(-age / TOT_SHIFT_DECAY_SCALE_GAMES); rec_w_shift /= np.mean(rec_w_shift)

    lam_sum = raw_h + raw_a
    raw_diff = raw_h - raw_a
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    m_h2p, m_a2p = margin >= 2, margin <= -2
    m_h1, m_a1, m_eq = margin == 1, margin == -1, margin == 0

    obs_tie = float(np.average(y_is_ot, weights=rec_w))
    obs_2plus = float(np.average((np.abs(h_sc - a_sc) >= 2.0).astype(float), weights=rec_w))

    def _grid_comp(b0: float, b1: float):
        cd = b0 + b1 * raw_diff
        lh = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        ph = poisson.pmf(k[None, :], lh[:, None]); pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
        g = ph[:, :, None] * pa[:, None, :]
        return g[:, m_h2p].sum(axis=1), g[:, m_a2p].sum(axis=1), g[:, m_h1].sum(axis=1), g[:, m_a1].sum(axis=1), g[:, m_eq].sum(axis=1)

    tau, eps, intercept, slope = 0.0, 0.0, 0.0, 1.15
    for _ in range(2):
        def ml_obj(params: np.ndarray, cur_tau: float = tau, cur_eps: float = eps) -> float:
            rh2p, ra2p, rh1, ra1, rtie = _grid_comp(float(params[0]), float(params[1]))
            ch2p, ca2p = rh2p + cur_eps * rh1, ra2p + cur_eps * ra1
            ch1, ca1 = (1.0 - cur_eps - cur_tau) * rh1, (1.0 - cur_eps - cur_tau) * ra1
            ctie = rtie + cur_tau * (rh1 + ra1)
            hr, ar = ch2p + ch1, ca2p + ca1
            ot_s = np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62)
            return float(log_loss(y_home_win, np.clip(hr + ot_s * ctie, 0.01, 0.99), sample_weight=rec_w))

        opt = minimize(ml_obj, x0=np.array([intercept, slope]), bounds=[(-0.06, 0.06), (0.95, 1.35)], method="L-BFGS-B")
        if opt.success:
            intercept, slope = float(opt.x[0]), float(opt.x[1])
        rh2p, ra2p, rh1, ra1, rtie = _grid_comp(intercept, slope)
        mean_1g = float(np.average(rh1 + ra1, weights=rec_w))
        tau = float(np.clip((obs_tie - float(np.average(rtie, weights=rec_w))) / max(mean_1g, 0.05), 0.0, 0.28))
        eps = float(np.clip((obs_2plus - float(np.average(rh2p + ra2p, weights=rec_w))) / max(mean_1g, 0.05), 0.0, 0.34))
        if tau + eps > 0.58:
            sc = 0.58 / (tau + eps)
            tau *= sc; eps *= sc

    rh2p, ra2p, rh1, ra1, rtie = _grid_comp(intercept, slope)
    ch2p, ca2p = rh2p + eps * rh1, ra2p + eps * ra1
    ch1, ca1 = (1.0 - eps - tau) * rh1, (1.0 - eps - tau) * ra1
    ctie = rtie + tau * (rh1 + ra1)
    hr, ar = ch2p + ch1, ca2p + ca1
    p_grid_ml = np.clip(hr + np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62) * ctie, 0.01, 0.99)
    p_log_c = np.clip(p_logit, 0.01, 0.99)

    b_opt = minimize(
        lambda p: float(log_loss(y_home_win, np.clip(expit(float(p[1]) + float(p[2]) * logit(np.clip(float(p[0]) * p_log_c + (1.0 - float(p[0])) * p_grid_ml, 0.01, 0.99))), 0.01, 0.99), sample_weight=rec_w)),
        x0=np.array([0.35, 0.0, 1.00]),
        bounds=[(0.0, 0.65), (-0.06, 0.06), (0.80, 1.15)],
        method="L-BFGS-B",
    )
    w_logit, temp_a, temp_b = (float(b_opt.x[0]), float(b_opt.x[1]), float(b_opt.x[2])) if b_opt.success else (0.35, 0.0, 1.00)

    # Fit 1 single physical scoring-level scalar so E[OT-Adjusted Grid PMF] == recent actual NHL total
    obs_tot = h_sc + a_sc
    target_mean = float(np.average(obs_tot, weights=rec_w_shift))
    t_arr = np.arange(26)

    def _mean_diff_sq(sc_v: float) -> float:
        pmf_s = ot_adjusted_total_pmf(raw_h, raw_a, tau, eps, scale=float(sc_v))
        exp_m = (pmf_s * t_arr[None, :]).sum(axis=1)
        return float((np.average(exp_m, weights=rec_w_shift) - target_mean) ** 2)

    s_opt = minimize_scalar(_mean_diff_sq, bounds=(0.92, 1.12), method="bounded")
    tot_grid_scale = float(s_opt.x) if s_opt.success else 1.0
    pmf_fit = ot_adjusted_total_pmf(raw_h, raw_a, tau, eps, scale=tot_grid_scale)
    mean_shift = float(np.average((pmf_fit * t_arr[None, :]).sum(axis=1) - lam_sum, weights=rec_w_shift))

    return {
        "margin_slope": round(slope, 4),
        "margin_intercept": round(intercept, 4),
        "tau_tie_pull": round(tau, 4),
        "eps_empty_net": round(eps, 4),
        "w_logit_ml": round(w_logit, 4),
        "temp_a": round(temp_a, 4),
        "temp_b": round(temp_b, 4),
        "tot_grid_scale": round(tot_grid_scale, 4),
        "tot_w_sum": 1.0,
        "tot_mean_shift": round(mean_shift, 4),
        "tot_disp": 1.0,
        "tot_platt_a": 0.0,
        "tot_platt_b": 1.0,
    }


def _evaluate_calibrated_oos(
    sub: pd.DataFrame,
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    p_logit: np.ndarray,
    cal: Dict[str, float],
) -> Dict[str, Any]:
    y_home_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    y_is_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)

    lam_sum = raw_h + raw_a
    cd = cal["margin_intercept"] + cal["margin_slope"] * (raw_h - raw_a)
    lam_h = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    tau, eps = cal["tau_tie_pull"], cal["eps_empty_net"]

    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    ph = poisson.pmf(k[None, :], lam_h[:, None]); pa = poisson.pmf(k[None, :], lam_a[:, None])
    ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
    grids = ph[:, :, None] * pa[:, None, :]

    rh2, ra2 = grids[:, margin >= 2].sum(axis=1), grids[:, margin <= -2].sum(axis=1)
    rh1, ra1, rtie = grids[:, margin == 1].sum(axis=1), grids[:, margin == -1].sum(axis=1), grids[:, margin == 0].sum(axis=1)
    cal_h2p, cal_a2p = rh2 + eps * rh1, ra2 + eps * ra1
    cal_h1, cal_a1 = (1.0 - eps - tau) * rh1, (1.0 - eps - tau) * ra1
    cal_tie = rtie + tau * (rh1 + ra1)
    h_reg, a_reg = cal_h2p + cal_h1, cal_a2p + cal_a1
    p_grid_ml = np.clip(h_reg + np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62) * cal_tie, 0.01, 0.99)

    p_blend = np.clip(cal["w_logit_ml"] * p_logit + (1.0 - cal["w_logit_ml"]) * p_grid_ml, 0.01, 0.99)
    cal_home_ml = np.clip(expit(cal["temp_a"] + cal["temp_b"] * logit(p_blend)), 0.01, 0.99)

    ml_acc = float(np.mean((cal_home_ml >= 0.50).astype(int) == y_home_win))
    ml_brier = float(brier_score_loss(y_home_win, cal_home_ml))
    ml_logloss = float(log_loss(y_home_win, cal_home_ml))
    home_bias_pp = round(float((cal_home_ml.mean() - y_home_win.mean()) * 100.0), 2)

    pl_h_brier = float(brier_score_loss(((h_sc - a_sc) >= 2.0).astype(int), np.clip(cal_h2p, 0.01, 0.99)))
    pl_a_brier = float(brier_score_loss(((a_sc - h_sc) >= 2.0).astype(int), np.clip(cal_a2p, 0.01, 0.99)))

    buckets = []
    for lo, hi, lbl in ((0.0, 0.42, "<42%"), (0.42, 0.50, "42–50%"), (0.50, 0.58, "50–58%"), (0.58, 1.01, "58%+")):
        mask = (cal_home_ml >= lo) & (cal_home_ml < hi)
        if mask.any():
            buckets.append({"bucket": lbl, "n": int(mask.sum()), "pred_win_pct": round(float(cal_home_ml[mask].mean() * 100.0), 1), "actual_win_pct": round(float(y_home_win[mask].mean() * 100.0), 1)})

    tot_actual = h_sc + a_sc
    pmf = ot_adjusted_total_pmf(lam_h, lam_a, tau, eps, scale=float(cal.get("tot_grid_scale", 1.0)))
    exp_tot = (pmf * np.arange(pmf.shape[1])[None, :]).sum(axis=1)
    total_bias_goals = round(float(exp_tot.mean() - tot_actual.mean()), 3)

    p55 = _over_prob_from_pmf(pmf, 5.5)
    p60 = _over_prob_from_pmf(pmf, 6.0)
    p65 = _over_prob_from_pmf(pmf, 6.5)
    m60 = tot_actual != 6.0
    ou_summary = [
        {"line": "O/U 5.5", "pred_over_pct": round(float(p55.mean() * 100.0), 1), "actual_over_pct": round(float((tot_actual > 5.5).mean() * 100.0), 1), "acc_pct": round(float(np.mean((p55 >= 0.50) == (tot_actual > 5.5)) * 100.0), 1)},
        {"line": "O/U 6.0", "pred_over_pct": round(float(p60[m60].mean() * 100.0), 1), "actual_over_pct": round(float((tot_actual[m60] > 6.0).mean() * 100.0), 1), "acc_pct": round(float(np.mean((p60[m60] >= 0.50) == (tot_actual[m60] > 6.0)) * 100.0), 1)},
        {"line": "O/U 6.5", "pred_over_pct": round(float(p65.mean() * 100.0), 1), "actual_over_pct": round(float((tot_actual > 6.5).mean() * 100.0), 1), "acc_pct": round(float(np.mean((p65 >= 0.50) == (tot_actual > 6.5)) * 100.0), 1)},
    ]

    return {
        "calibration_check": {
            "obs_ot_so_pct": round(float(y_is_ot.mean() * 100.0), 1),
            "cal_ot_so_pct": round(float(cal_tie.mean() * 100.0), 1),
            "obs_2plus_margin_pct": round(float((np.abs(h_sc - a_sc) >= 2.0).mean() * 100.0), 1),
            "cal_2plus_margin_pct": round(float((cal_h2p + cal_a2p).mean() * 100.0), 1),
            "home_bias_pp": home_bias_pp,
            "total_bias_goals": total_bias_goals,
        },
        "validation": {
            "oof_games": int(len(sub)),
            "ml_accuracy_pct": round(ml_acc * 100.0, 1),
            "ml_brier": round(ml_brier, 4),
            "ml_log_loss": round(ml_logloss, 4),
            "home_bias_pp": home_bias_pp,
            "total_bias_goals": total_bias_goals,
            "pl_home_m15_brier": round(pl_h_brier, 4),
            "pl_away_m15_brier": round(pl_a_brier, 4),
            "ou55_accuracy_pct": ou_summary[0]["acc_pct"],
            "ml_buckets": buckets,
            "ou_calibration": ou_summary,
        },
    }


def _fit_poisson_grid_calibration_and_audit(
    train_df: pd.DataFrame,
    oof_home: np.ndarray,
    oof_away: np.ndarray,
    oof_logit: np.ndarray,
) -> Dict[str, Any]:
    valid = (~np.isnan(oof_home)) & (~np.isnan(oof_away)) & (~np.isnan(oof_logit))
    sub = train_df.loc[valid].copy().reset_index(drop=True)
    rh, ra, pl = oof_home[valid], oof_away[valid], oof_logit[valid]
    y_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    y_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)

    split_idx = max(len(sub) // 2, 100)
    fit_cal = _fit_calibration_params(rh[:split_idx], ra[:split_idx], pl[:split_idx], y_win[:split_idx], y_ot[:split_idx], h_sc[:split_idx], a_sc[:split_idx])
    audit = _evaluate_calibrated_oos(sub.iloc[split_idx:].reset_index(drop=True), rh[split_idx:], ra[split_idx:], pl[split_idx:], fit_cal)

    prod_cal = _fit_calibration_params(rh, ra, pl, y_win, y_ot, h_sc, a_sc)
    prod_cal.update(audit["calibration_check"])
    prod_cal["cal_version"] = CAL_VERSION
    return {"calibration": prod_cal, "validation": audit["validation"]}


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train v20 modern (season >= 2025) time-decayed Unified Goal Ridge (unpenalized is_home)
    + deduplicated ML Logistic + Physical OT-Adjusted Score-Grid Totals calibration.
    """
    config.ensure_directories()
    train = feat_df[(feat_df["game_state"] == "post") & (pd.to_numeric(feat_df["season"], errors="coerce") >= 2025)].copy()
    train = train.dropna(subset=["target_home_reg", "target_away_reg", "target_official_total"]).copy()
    train = train.sort_values(by=["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)
    if len(train) < 200:
        raise RuntimeError(f"Insufficient real historical training rows ({len(train)}). Need at least 200.")

    X_home = features.get_side_feature_matrix(train, "home")[SIDE_TRAIN_COLS].copy()
    y_home = train["target_home_reg"].astype(float)
    X_away = features.get_side_feature_matrix(train, "away")[SIDE_TRAIN_COLS].copy()
    y_away = train["target_away_reg"].astype(float)
    X_tot = features.get_total_feature_matrix(train)[TOTAL_TRAIN_COLS].copy()
    y_tot = train["target_official_total"].astype(float)
    y_win = pd.to_numeric(train["home_winner"], errors="coerce").fillna(0).astype(int)

    n = len(train)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w_games = np.exp(-age / TRAIN_DECAY_SCALE_GAMES); w_games /= np.mean(w_games)

    print(f"[model] Training v{CAL_VERSION} Unpenalized-is_home Unified Ridge ({2 * n} team-games) + ML Logit + Physical OT Grid on {n} games...")
    oof_home, oof_away, oof_tot, oof_logit, cv_metrics = _walk_forward_unified_and_tot(X_home, y_home, X_away, y_away, X_tot, y_tot, y_win, w_games)
    audit = _fit_poisson_grid_calibration_and_audit(train, oof_home, oof_away, oof_logit)

    X_u_all, y_u_all, w_u_all = _interleave_home_away(X_home, y_home, X_away, y_away, w_games)
    goal_bundle, alpha_goal = _fit_unpenalized_home_goal_model(X_u_all, y_u_all, w_u_all)
    X_diff_all = (X_home - X_away)[ML_DIFF_COLS].astype(float)
    ml_pipe, best_c = _fit_weighted_logit_ts(X_diff_all, y_win, w_games)
    model_total, alpha_total = _fit_weighted_ridge_ts(X_tot, y_tot, w_games)

    Xh_in, Xa_in = X_home.copy(), X_away.copy()
    Xh_in["is_home"], Xa_in["is_home"] = 1.0, 0.0
    pred_h_in = np.clip(predict_goal_model(goal_bundle, Xh_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_a_in = np.clip(predict_goal_model(goal_bundle, Xa_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_t_in = np.clip(model_total.predict(X_tot), 3.5, 9.5)

    joblib.dump(goal_bundle, config.MODEL_HOME_PKL)
    joblib.dump(goal_bundle, config.MODEL_AWAY_PKL)
    joblib.dump(model_total, config.MODEL_TOTAL_PKL)
    joblib.dump(ml_pipe, MODEL_ML_PKL)

    # Convert unpenalized is_home coef to std=0.5 scale so weights remain 1:1 comparable
    raw_coefs = goal_bundle["ridge"].coef_.copy()
    raw_coefs[-1] = raw_coefs[-1] * (HOME_UNPEN_SCALE * 0.5)
    goal_cols = list(goal_bundle["cols_nh"]) + ["is_home"]
    goal_weights = _extract_feature_weights(raw_coefs, goal_cols)
    ml_weights = _extract_feature_weights(ml_pipe.named_steps["logit"].coef_[0], list(X_diff_all.columns))
    tot_weights = _extract_feature_weights(model_total.named_steps["ridge"].coef_, list(X_tot.columns))

    meta = {
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "n_games": int(n),
        "date_min": str(train["game_date_et"].min()),
        "date_max": str(train["game_date_et"].max()),
        "home_model": {"alpha": round(alpha_goal, 4), "target": "unified_reg_goals_unpen_home", "train_mean_target": round(float(y_home.mean()), 4), "train_mean_pred": round(float(pred_h_in.mean()), 4), **cv_metrics["home_cv"], "features": goal_cols, "weights": goal_weights},
        "away_model": {"alpha": round(alpha_goal, 4), "target": "unified_reg_goals_unpen_home", "train_mean_target": round(float(y_away.mean()), 4), "train_mean_pred": round(float(pred_a_in.mean()), 4), **cv_metrics["away_cv"], "features": goal_cols, "weights": goal_weights},
        "ml_model": {"c": round(best_c, 5), "target": "home_winner_logit", "train_win_rate": round(float(y_win.mean()), 4), "features": list(X_diff_all.columns), "weights": ml_weights},
        "total_model": {"alpha": round(alpha_total, 4), "target": "ot_grid_diagnostic_only", "train_mean_target": round(float(y_tot.mean()), 4), "train_mean_pred": round(float(pred_t_in.mean()), 4), **cv_metrics["tot_cv"], "features": list(X_tot.columns), "weights": tot_weights},
        **audit,
    }
    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    val, cal = audit["validation"], audit["calibration"]
    print(
        f"[model] v{CAL_VERSION} Side CV MAE={cv_metrics['side_cv_mae']} (a={alpha_goal:.1f}) | "
        f"OOS ML={val['ml_accuracy_pct']}% (LL={val['ml_log_loss']}, Brier={val['ml_brier']}, "
        f"HomeBias={val['home_bias_pp']:+.2f}pp, TotBias={val['total_bias_goals']:+.3f}g) | "
        f"OT-Grid scale={cal['tot_grid_scale']} tau={cal['tau_tie_pull']} eps={cal['eps_empty_net']}"
    )
    return meta


def load_models() -> Tuple[Any, Any, Pipeline, Pipeline]:
    if not (config.MODEL_HOME_PKL.exists() and config.MODEL_TOTAL_PKL.exists() and MODEL_ML_PKL.exists()):
        raise FileNotFoundError("Trained model artifacts not found in models/.")
    return joblib.load(config.MODEL_HOME_PKL), joblib.load(config.MODEL_AWAY_PKL), joblib.load(config.MODEL_TOTAL_PKL), joblib.load(MODEL_ML_PKL)


if __name__ == "__main__":
    if not config.GAMES_CSV.exists():
        raise SystemExit("Run ingest.py first to populate data/nhl_games.csv.")
    train_models(features.build_feature_table(pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})))
