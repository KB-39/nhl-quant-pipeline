from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

CAL_VERSION = 19
ALPHA_GRID = np.logspace(1.5, 4.5, 28)
C_GRID = np.logspace(-3.5, -0.3, 18)
MODEL_ML_PKL = config.MODELS_DIR / "model_ml.pkl"
TRAIN_DECAY_SCALE_GAMES = 1600.0
TOT_SHIFT_DECAY_SCALE_GAMES = 450.0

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
        fold_errs = []
        fold_ws = []
        for tr, va in tscv.split(X):
            w_tr_sum = max(float(sample_weight[tr].sum()), 1.0)
            alpha_fold = float(alpha) * (w_tr_sum / n_full)

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            reg = Ridge(alpha=alpha_fold)
            reg.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            pred = reg.predict(X_va)
            mse_w = np.average((y_arr[va] - pred) ** 2, weights=sample_weight[va])
            fold_errs.append(float(mse_w))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_err = float(np.average(fold_errs, weights=fold_ws))
        if avg_err < best_loss:
            best_loss = avg_err
            best_alpha = float(alpha)

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))])
    pipe.fit(X, y_arr, ridge__sample_weight=sample_weight)
    return pipe, best_alpha


def _fit_weighted_logit_ts(
    X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray
) -> Tuple[Pipeline, float]:
    tscv = TimeSeriesSplit(n_splits=4)
    best_c = 0.02
    best_ll = float("inf")

    y_arr = y.to_numpy(dtype=int)
    n_full = max(float(sample_weight.sum()), 1.0)

    for c_val in C_GRID:
        fold_lls = []
        fold_ws = []
        for tr, va in tscv.split(X):
            w_tr_sum = max(float(sample_weight[tr].sum()), 1.0)
            c_fold = float(c_val) * (n_full / w_tr_sum)

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            clf = LogisticRegression(C=c_fold, max_iter=500)
            clf.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            prob = np.clip(clf.predict_proba(X_va)[:, 1], 0.005, 0.995)
            ll_w = log_loss(y_arr[va], prob, sample_weight=sample_weight[va])
            fold_lls.append(float(ll_w))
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
        w_tr = w_games[tr_idx]
        w_tr = w_tr / np.mean(w_tr)

        X_u_tr, y_u_tr, w_u_tr = _interleave_home_away(
            X_home.iloc[tr_idx], y_home.iloc[tr_idx], X_away.iloc[tr_idx], y_away.iloc[tr_idx], w_tr
        )
        goal_pipe, _ = _fit_weighted_ridge_ts(X_u_tr, y_u_tr, w_u_tr)

        Xh_te = X_home.iloc[te_idx].copy()
        Xh_te["is_home"] = 1.0
        Xa_te = X_away.iloc[te_idx].copy()
        Xa_te["is_home"] = 0.0
        oof_home[te_idx] = goal_pipe.predict(Xh_te)
        oof_away[te_idx] = goal_pipe.predict(Xa_te)

        ml_pipe, _ = _fit_weighted_logit_ts(X_diff.iloc[tr_idx], y_win.iloc[tr_idx], w_tr)
        oof_logit[te_idx] = ml_pipe.predict_proba(X_diff.iloc[te_idx])[:, 1]

        tot_pipe, _ = _fit_weighted_ridge_ts(X_tot.iloc[tr_idx], y_tot.iloc[tr_idx], w_tr)
        oof_tot[te_idx] = tot_pipe.predict(X_tot.iloc[te_idx])

    valid = ~np.isnan(oof_home)
    yh_v = y_home.to_numpy(dtype=float)[valid]
    ya_v = y_away.to_numpy(dtype=float)[valid]
    yt_v = y_tot.to_numpy(dtype=float)[valid]
    ph_v = oof_home[valid]
    pa_v = oof_away[valid]
    pt_v = oof_tot[valid]

    side_mae = 0.5 * (mean_absolute_error(yh_v, ph_v) + mean_absolute_error(ya_v, pa_v))
    side_rmse = 0.5 * (
        np.sqrt(mean_squared_error(yh_v, ph_v)) + np.sqrt(mean_squared_error(ya_v, pa_v))
    )

    metrics = {
        "home_cv": {
            "cv_mae": round(float(mean_absolute_error(yh_v, ph_v)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(yh_v, ph_v))), 4),
            "cv_samples": int(valid.sum()),
        },
        "away_cv": {
            "cv_mae": round(float(mean_absolute_error(ya_v, pa_v)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(ya_v, pa_v))), 4),
            "cv_samples": int(valid.sum()),
        },
        "tot_cv": {
            "cv_mae": round(float(mean_absolute_error(yt_v, pt_v)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(yt_v, pt_v))), 4),
            "cv_samples": int(valid.sum()),
        },
        "side_cv_mae": round(float(side_mae), 4),
        "side_cv_rmse": round(float(side_rmse), 4),
    }
    return oof_home, oof_away, oof_tot, oof_logit, metrics


def _extract_feature_weights(coefs: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
    pairs = sorted(
        zip(feature_names, coefs),
        key=lambda x: abs(float(x[1])),
        reverse=True,
    )
    return {name: round(float(val), 4) for name, val in pairs}


def _nb_pmf_matrix(lam_t: np.ndarray, disp: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, 26)
    mu = np.clip(lam_t, 1.0, 12.0)[:, None]
    if disp <= 1.005:
        pmf = poisson.pmf(t[None, :], mu)
    else:
        p = 1.0 / float(disp)
        r = mu / (float(disp) - 1.0)
        pmf = nbinom.pmf(t[None, :], r, p)
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return t, pmf


def _over_prob_from_pmf(t: np.ndarray, pmf: np.ndarray, line: float) -> np.ndarray:
    p_over = pmf[:, t > line + 1e-9].sum(axis=1)
    p_under = pmf[:, t < line - 1e-9].sum(axis=1)
    dec = np.maximum(p_over + p_under, 1e-9)
    return np.clip(p_over / dec, 0.01, 0.99)


def _platt_calibrated_over_probs(
    lam_t: np.ndarray, line: float, platt_a: float, platt_b: float, disp: float = 1.0
) -> np.ndarray:
    t, pmf = _nb_pmf_matrix(lam_t, disp=disp)
    p_raw = _over_prob_from_pmf(t, pmf, line)
    z = platt_a + platt_b * logit(np.clip(p_raw, 0.005, 0.995))
    return np.clip(expit(z), 0.01, 0.99)


def _fit_calibration_params(
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    raw_t: np.ndarray,
    p_logit: np.ndarray,
    y_home_win: np.ndarray,
    y_is_ot: np.ndarray,
    h_sc: np.ndarray,
    a_sc: np.ndarray,
) -> Dict[str, float]:
    n = len(raw_h)
    age = np.arange(n - 1, -1, -1, dtype=float)
    rec_w = np.exp(-age / 750.0)
    rec_w = rec_w / np.mean(rec_w)

    # Faster recency solely for 1-parameter scalar scoring-environment level shift
    rec_w_shift = np.exp(-age / TOT_SHIFT_DECAY_SCALE_GAMES)
    rec_w_shift = rec_w_shift / np.mean(rec_w_shift)

    lam_sum = raw_h + raw_a
    raw_diff = raw_h - raw_a
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    m_h2p = margin >= 2
    m_a2p = margin <= -2
    m_h1 = margin == 1
    m_a1 = margin == -1
    m_eq = margin == 0

    obs_tie = float(np.average(y_is_ot, weights=rec_w))
    obs_2plus = float(np.average((np.abs(h_sc - a_sc) >= 2.0).astype(float), weights=rec_w))

    def _grid_components(b0: float, b1: float):
        cal_diff = b0 + b1 * raw_diff
        lh = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)

        ph = poisson.pmf(k[None, :], lh[:, None])
        pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True)
        pa /= pa.sum(axis=1, keepdims=True)
        grids = ph[:, :, None] * pa[:, None, :]

        return (
            grids[:, m_h2p].sum(axis=1),
            grids[:, m_a2p].sum(axis=1),
            grids[:, m_h1].sum(axis=1),
            grids[:, m_a1].sum(axis=1),
            grids[:, m_eq].sum(axis=1),
        )

    def _compute_tau_eps(
        rh2p: np.ndarray, ra2p: np.ndarray, rh1: np.ndarray, ra1: np.ndarray, rtie: np.ndarray
    ) -> Tuple[float, float]:
        mean_1goal = float(np.average(rh1 + ra1, weights=rec_w))
        raw_tie_mean = float(np.average(rtie, weights=rec_w))
        raw_2plus_mean = float(np.average(rh2p + ra2p, weights=rec_w))

        tau_v = float(np.clip((obs_tie - raw_tie_mean) / max(mean_1goal, 0.05), 0.0, 0.28))
        eps_v = float(np.clip((obs_2plus - raw_2plus_mean) / max(mean_1goal, 0.05), 0.0, 0.34))
        if tau_v + eps_v > 0.58:
            sc = 0.58 / (tau_v + eps_v)
            tau_v *= sc
            eps_v *= sc
        return tau_v, eps_v

    tau, eps = 0.0, 0.0
    intercept, slope = 0.0, 1.15
    for _ in range(2):
        def ml_obj(params: np.ndarray, cur_tau: float = tau, cur_eps: float = eps) -> float:
            b0, b1 = float(params[0]), float(params[1])
            rh2p, ra2p, rh1, ra1, rtie = _grid_components(b0, b1)
            ch2p = rh2p + cur_eps * rh1
            ca2p = ra2p + cur_eps * ra1
            ch1 = (1.0 - cur_eps - cur_tau) * rh1
            ca1 = (1.0 - cur_eps - cur_tau) * ra1
            ctie = rtie + cur_tau * (rh1 + ra1)
            h_reg = ch2p + ch1
            a_reg = ca2p + ca1
            ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62)
            p_ml = np.clip(h_reg + ot_share * ctie, 0.01, 0.99)
            return float(log_loss(y_home_win, p_ml, sample_weight=rec_w))

        opt = minimize(
            ml_obj,
            x0=np.array([intercept, slope]),
            bounds=[(-0.06, 0.06), (0.95, 1.35)],
            method="L-BFGS-B",
        )
        if opt.success:
            intercept = float(opt.x[0])
            slope = float(opt.x[1])
        rh2p, ra2p, rh1, ra1, rtie = _grid_components(intercept, slope)
        tau, eps = _compute_tau_eps(rh2p, ra2p, rh1, ra1, rtie)

    raw_h2p, raw_a2p, raw_h1, raw_a1, raw_tie = _grid_components(intercept, slope)
    ch2p = raw_h2p + eps * raw_h1
    ca2p = raw_a2p + eps * raw_a1
    ch1 = (1.0 - eps - tau) * raw_h1
    ca1 = (1.0 - eps - tau) * raw_a1
    ctie = raw_tie + tau * (raw_h1 + raw_a1)
    h_reg = ch2p + ch1
    a_reg = ca2p + ca1
    ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62)
    p_grid_ml = np.clip(h_reg + ot_share * ctie, 0.01, 0.99)
    p_log_c = np.clip(p_logit, 0.01, 0.99)

    def blend_obj(params: np.ndarray) -> float:
        w, t_a, t_b = float(params[0]), float(params[1]), float(params[2])
        p_b = np.clip(w * p_log_c + (1.0 - w) * p_grid_ml, 0.01, 0.99)
        p_t = np.clip(expit(t_a + t_b * logit(p_b)), 0.01, 0.99)
        return float(log_loss(y_home_win, p_t, sample_weight=rec_w))

    b_opt = minimize(
        blend_obj,
        x0=np.array([0.30, 0.0, 1.00]),
        bounds=[(0.0, 0.65), (-0.06, 0.06), (0.80, 1.15)],
        method="L-BFGS-B",
    )
    w_logit = float(b_opt.x[0]) if b_opt.success else 0.30
    temp_a = float(b_opt.x[1]) if b_opt.success else 0.0
    temp_b = float(b_opt.x[2]) if b_opt.success else 1.00

    obs_tot = h_sc + a_sc
    y55 = (obs_tot > 5.5).astype(int)
    y65 = (obs_tot > 6.5).astype(int)
    mask60 = obs_tot != 6.0
    y60 = (obs_tot[mask60] > 6.0).astype(int)
    rec_w60 = rec_w[mask60]

    def _tot_shift_for_w(w_sum: float) -> float:
        comb_raw = (1.0 - w_sum) * raw_t + w_sum * lam_sum
        return float(np.clip(np.average(obs_tot - comb_raw, weights=rec_w_shift), -0.75, 0.75))

    def tot_obj(params: np.ndarray) -> float:
        w_sum, disp_v, a_p, b_p = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
        )
        comb_raw = (1.0 - w_sum) * raw_t + w_sum * lam_sum
        sh_v = float(np.clip(np.average(obs_tot - comb_raw, weights=rec_w_shift), -0.75, 0.75))
        lam_c = np.clip(comb_raw + sh_v, 3.5, 9.5)

        t_arr, pmf = _nb_pmf_matrix(lam_c, disp=disp_v)
        p55_raw = logit(_over_prob_from_pmf(t_arr, pmf, 5.5))
        p60_raw = logit(_over_prob_from_pmf(t_arr, pmf, 6.0))
        p65_raw = logit(_over_prob_from_pmf(t_arr, pmf, 6.5))

        q55 = np.clip(expit(a_p + b_p * p55_raw), 0.01, 0.99)
        q60 = np.clip(expit(a_p + b_p * p60_raw[mask60]), 0.01, 0.99)
        q65 = np.clip(expit(a_p + b_p * p65_raw), 0.01, 0.99)
        return float(
            log_loss(y55, q55, sample_weight=rec_w)
            + log_loss(y60, q60, sample_weight=rec_w60)
            + log_loss(y65, q65, sample_weight=rec_w)
        )

    t_opt = minimize(
        tot_obj,
        x0=np.array([0.40, 1.25, 0.0, 1.0]),
        bounds=[(0.0, 1.0), (1.00, 2.20), (-0.55, 0.55), (0.75, 1.80)],
        method="L-BFGS-B",
    )
    tot_w_sum = float(t_opt.x[0]) if t_opt.success else 0.0
    tot_disp = float(t_opt.x[1]) if t_opt.success else 1.25
    platt_a = float(t_opt.x[2]) if t_opt.success else 0.0
    platt_b = float(t_opt.x[3]) if t_opt.success else 1.0
    tot_shift = _tot_shift_for_w(tot_w_sum)

    return {
        "margin_slope": round(slope, 4),
        "margin_intercept": round(intercept, 4),
        "tau_tie_pull": round(tau, 4),
        "eps_empty_net": round(eps, 4),
        "w_logit_ml": round(w_logit, 4),
        "temp_a": round(temp_a, 4),
        "temp_b": round(temp_b, 4),
        "tot_w_sum": round(tot_w_sum, 4),
        "tot_mean_shift": round(tot_shift, 4),
        "tot_disp": round(tot_disp, 4),
        "tot_platt_a": round(platt_a, 4),
        "tot_platt_b": round(platt_b, 4),
    }


def _evaluate_calibrated_oos(
    sub: pd.DataFrame,
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    raw_t: np.ndarray,
    p_logit: np.ndarray,
    cal: Dict[str, float],
) -> Dict[str, Any]:
    y_home_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    y_is_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)

    lam_sum = raw_h + raw_a
    cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (raw_h - raw_a)
    lam_h = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)

    w_sum_t = float(cal.get("tot_w_sum", 0.0))
    comb_raw_t = (1.0 - w_sum_t) * raw_t + w_sum_t * lam_sum
    lam_t = np.clip(comb_raw_t + cal["tot_mean_shift"], 3.5, 9.5)

    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    tau = cal["tau_tie_pull"]
    eps = cal["eps_empty_net"]

    ph = poisson.pmf(k[None, :], lam_h[:, None])
    pa = poisson.pmf(k[None, :], lam_a[:, None])
    ph /= ph.sum(axis=1, keepdims=True)
    pa /= pa.sum(axis=1, keepdims=True)
    grids = ph[:, :, None] * pa[:, None, :]

    rh2 = grids[:, margin >= 2].sum(axis=1)
    ra2 = grids[:, margin <= -2].sum(axis=1)
    rh1 = grids[:, margin == 1].sum(axis=1)
    ra1 = grids[:, margin == -1].sum(axis=1)
    rtie = grids[:, margin == 0].sum(axis=1)

    cal_h2p = rh2 + eps * rh1
    cal_a2p = ra2 + eps * ra1
    cal_h1 = (1.0 - eps - tau) * rh1
    cal_a1 = (1.0 - eps - tau) * ra1
    cal_tie = rtie + tau * (rh1 + ra1)

    h_reg = cal_h2p + cal_h1
    a_reg = cal_a2p + cal_a1
    ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62)
    p_grid_ml = np.clip(h_reg + ot_share * cal_tie, 0.01, 0.99)

    w_log = cal.get("w_logit_ml", 0.5)
    t_a = cal.get("temp_a", 0.0)
    t_b = cal.get("temp_b", 1.0)
    p_blend = np.clip(w_log * p_logit + (1.0 - w_log) * p_grid_ml, 0.01, 0.99)
    cal_home_ml = np.clip(expit(t_a + t_b * logit(p_blend)), 0.01, 0.99)

    ml_acc = float(np.mean((cal_home_ml >= 0.50).astype(int) == y_home_win))
    ml_brier = float(brier_score_loss(y_home_win, cal_home_ml))
    ml_logloss = float(log_loss(y_home_win, cal_home_ml))
    home_bias_pp = round(float((cal_home_ml.mean() - y_home_win.mean()) * 100.0), 2)

    y_home_m15 = ((h_sc - a_sc) >= 2.0).astype(int)
    y_away_m15 = ((a_sc - h_sc) >= 2.0).astype(int)
    pl_h_brier = float(brier_score_loss(y_home_m15, np.clip(cal_h2p, 0.01, 0.99)))
    pl_a_brier = float(brier_score_loss(y_away_m15, np.clip(cal_a2p, 0.01, 0.99)))

    buckets = []
    edges = [(0.0, 0.42, "<42%"), (0.42, 0.50, "42–50%"), (0.50, 0.58, "50–58%"), (0.58, 1.01, "58%+")]
    for lo, hi, lbl in edges:
        mask = (cal_home_ml >= lo) & (cal_home_ml < hi)
        if mask.any():
            buckets.append(
                {
                    "bucket": lbl,
                    "n": int(mask.sum()),
                    "pred_win_pct": round(float(cal_home_ml[mask].mean() * 100.0), 1),
                    "actual_win_pct": round(float(y_home_win[mask].mean() * 100.0), 1),
                }
            )

    tot_actual = h_sc + a_sc
    total_bias_goals = round(float(lam_t.mean() - tot_actual.mean()), 3)
    pa_t, pb_t = cal["tot_platt_a"], cal["tot_platt_b"]
    disp_t = float(cal.get("tot_disp", 1.0))
    p55 = _platt_calibrated_over_probs(lam_t, 5.5, pa_t, pb_t, disp=disp_t)
    p60 = _platt_calibrated_over_probs(lam_t, 6.0, pa_t, pb_t, disp=disp_t)
    p65 = _platt_calibrated_over_probs(lam_t, 6.5, pa_t, pb_t, disp=disp_t)
    m60 = tot_actual != 6.0

    ou_summary = [
        {
            "line": "O/U 5.5",
            "pred_over_pct": round(float(p55.mean() * 100.0), 1),
            "actual_over_pct": round(float((tot_actual > 5.5).mean() * 100.0), 1),
            "acc_pct": round(float(np.mean((p55 >= 0.50) == (tot_actual > 5.5)) * 100.0), 1),
        },
        {
            "line": "O/U 6.0",
            "pred_over_pct": round(float(p60[m60].mean() * 100.0), 1),
            "actual_over_pct": round(float((tot_actual[m60] > 6.0).mean() * 100.0), 1),
            "acc_pct": round(float(np.mean((p60[m60] >= 0.50) == (tot_actual[m60] > 6.0)) * 100.0), 1),
        },
        {
            "line": "O/U 6.5",
            "pred_over_pct": round(float(p65.mean() * 100.0), 1),
            "actual_over_pct": round(float((tot_actual > 6.5).mean() * 100.0), 1),
            "acc_pct": round(float(np.mean((p65 >= 0.50) == (tot_actual > 6.5)) * 100.0), 1),
        },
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
    oof_total: np.ndarray,
    oof_logit: np.ndarray,
) -> Dict[str, Any]:
    valid = (~np.isnan(oof_home)) & (~np.isnan(oof_away)) & (~np.isnan(oof_total)) & (~np.isnan(oof_logit))
    sub = train_df.loc[valid].copy().reset_index(drop=True)
    rh = oof_home[valid]
    ra = oof_away[valid]
    rt = oof_total[valid]
    pl = oof_logit[valid]

    y_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    y_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)

    split_idx = max(len(sub) // 2, 100)
    fit_cal = _fit_calibration_params(
        rh[:split_idx],
        ra[:split_idx],
        rt[:split_idx],
        pl[:split_idx],
        y_win[:split_idx],
        y_ot[:split_idx],
        h_sc[:split_idx],
        a_sc[:split_idx],
    )
    audit = _evaluate_calibrated_oos(
        sub.iloc[split_idx:].reset_index(drop=True),
        rh[split_idx:],
        ra[split_idx:],
        rt[split_idx:],
        pl[split_idx:],
        fit_cal,
    )

    prod_cal = _fit_calibration_params(rh, ra, rt, pl, y_win, y_ot, h_sc, a_sc)
    prod_cal.update(audit["calibration_check"])
    prod_cal["cal_version"] = CAL_VERSION
    return {
        "calibration": prod_cal,
        "validation": audit["validation"],
    }


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train modern (season >= 2025) time-decayed Unified Ridge + deduplicated Logistic ML
    + Dedicated Totals Ridge (with High-Danger xG & Shots-Allowed Pace).
    """
    config.ensure_directories()

    train = feat_df[(feat_df["game_state"] == "post") & (pd.to_numeric(feat_df["season"], errors="coerce") >= 2025)].copy()
    train = train.dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total"]
    ).copy()

    train = train.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    if len(train) < 200:
        raise RuntimeError(
            f"Insufficient real historical training rows ({len(train)}). Need at least 200."
        )

    X_home = features.get_side_feature_matrix(train, "home")[SIDE_TRAIN_COLS].copy()
    y_home = train["target_home_reg"].astype(float)

    X_away = features.get_side_feature_matrix(train, "away")[SIDE_TRAIN_COLS].copy()
    y_away = train["target_away_reg"].astype(float)

    X_tot = features.get_total_feature_matrix(train)[TOTAL_TRAIN_COLS].copy()
    y_tot = train["target_official_total"].astype(float)

    y_win = pd.to_numeric(train["home_winner"], errors="coerce").fillna(0).astype(int)

    n = len(train)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w_games = np.exp(-age / TRAIN_DECAY_SCALE_GAMES)
    w_games = w_games / np.mean(w_games)

    print(
        f"[model] Training Time-Decayed Unified Ridge ({2 * n} team-games) "
        f"+ Deduplicated ML Logistic + Totals Ridge on {n} NHL games..."
    )

    oof_home, oof_away, oof_tot, oof_logit, cv_metrics = _walk_forward_unified_and_tot(
        X_home, y_home, X_away, y_away, X_tot, y_tot, y_win, w_games
    )

    audit = _fit_poisson_grid_calibration_and_audit(
        train, oof_home, oof_away, oof_tot, oof_logit
    )

    X_u_all, y_u_all, w_u_all = _interleave_home_away(X_home, y_home, X_away, y_away, w_games)
    unified_goal_pipe, alpha_goal = _fit_weighted_ridge_ts(X_u_all, y_u_all, w_u_all)

    X_diff_all = (X_home - X_away)[ML_DIFF_COLS].astype(float)
    ml_pipe, best_c = _fit_weighted_logit_ts(X_diff_all, y_win, w_games)

    model_total, alpha_total = _fit_weighted_ridge_ts(X_tot, y_tot, w_games)

    Xh_in = X_home.copy()
    Xh_in["is_home"] = 1.0
    Xa_in = X_away.copy()
    Xa_in["is_home"] = 0.0
    pred_h_in = np.clip(unified_goal_pipe.predict(Xh_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_a_in = np.clip(unified_goal_pipe.predict(Xa_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_t_in = np.clip(model_total.predict(X_tot), 3.5, 9.5)

    joblib.dump(unified_goal_pipe, config.MODEL_HOME_PKL)
    joblib.dump(unified_goal_pipe, config.MODEL_AWAY_PKL)
    joblib.dump(model_total, config.MODEL_TOTAL_PKL)
    joblib.dump(ml_pipe, MODEL_ML_PKL)

    goal_weights = _extract_feature_weights(
        unified_goal_pipe.named_steps["ridge"].coef_, list(X_u_all.columns)
    )
    ml_weights = _extract_feature_weights(
        ml_pipe.named_steps["logit"].coef_[0], list(X_diff_all.columns)
    )
    tot_weights = _extract_feature_weights(
        model_total.named_steps["ridge"].coef_, list(X_tot.columns)
    )

    meta = {
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "n_games": int(n),
        "date_min": str(train["game_date_et"].min()),
        "date_max": str(train["game_date_et"].max()),
        "home_model": {
            "alpha": round(alpha_goal, 4),
            "target": "unified_team_reg_goals",
            "train_mean_target": round(float(y_home.mean()), 4),
            "train_mean_pred": round(float(pred_h_in.mean()), 4),
            **cv_metrics["home_cv"],
            "features": list(X_u_all.columns),
            "weights": goal_weights,
        },
        "away_model": {
            "alpha": round(alpha_goal, 4),
            "target": "unified_team_reg_goals",
            "train_mean_target": round(float(y_away.mean()), 4),
            "train_mean_pred": round(float(pred_a_in.mean()), 4),
            **cv_metrics["away_cv"],
            "features": list(X_u_all.columns),
            "weights": goal_weights,
        },
        "ml_model": {
            "c": round(best_c, 5),
            "target": "home_winner_logit",
            "train_win_rate": round(float(y_win.mean()), 4),
            "features": list(X_diff_all.columns),
            "weights": ml_weights,
        },
        "total_model": {
            "alpha": round(alpha_total, 4),
            "target": "target_official_total",
            "train_mean_target": round(float(y_tot.mean()), 4),
            "train_mean_pred": round(float(pred_t_in.mean()), 4),
            **cv_metrics["tot_cv"],
            "features": list(X_tot.columns),
            "weights": tot_weights,
        },
        **audit,
    }

    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    val = audit["validation"]
    cal = audit["calibration"]
    print(
        f"[model] v{CAL_VERSION} Side CV MAE={cv_metrics['side_cv_mae']} (alpha={alpha_goal:.1f}) | "
        f"Total CV MAE={cv_metrics['tot_cv']['cv_mae']} (alpha_tot={alpha_total:.1f}) | "
        f"OOS ML Acc={val['ml_accuracy_pct']}% (Brier={val['ml_brier']}, LogLoss={val['ml_log_loss']}, "
        f"HomeBias={val['home_bias_pp']:+.2f}pp, TotBias={val['total_bias_goals']:+.3f}g) | "
        f"tot=(w_sum={cal['tot_w_sum']}, shift={cal['tot_mean_shift']}, disp={cal['tot_disp']})"
    )
    return meta


def load_models() -> Tuple[Pipeline, Pipeline, Pipeline, Pipeline]:
    if not (
        config.MODEL_HOME_PKL.exists()
        and config.MODEL_TOTAL_PKL.exists()
        and MODEL_ML_PKL.exists()
    ):
        raise FileNotFoundError("Trained model artifacts not found in models/.")
    return (
        joblib.load(config.MODEL_HOME_PKL),
        joblib.load(config.MODEL_AWAY_PKL),
        joblib.load(config.MODEL_TOTAL_PKL),
        joblib.load(MODEL_ML_PKL),
    )


if __name__ == "__main__":
    if not config.GAMES_CSV.exists():
        raise SystemExit("Run ingest.py first to populate data/nhl_games.csv.")
    games = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    fdf = features.build_feature_table(games)
    train_models(fdf)
