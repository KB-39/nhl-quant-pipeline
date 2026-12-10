from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import poisson
from sklearn.linear_model import RidgeCV
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

ALPHA_GRID = np.logspace(-1, 5, 61)


def _walk_forward_predict(
    X: pd.DataFrame, y: pd.Series, n_splits: int = 5
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Generate strict chronological out-of-fold predictions and compute MAE/RMSE."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    preds = np.full(len(y), np.nan, dtype=float)

    for train_idx, test_idx in tscv.split(X):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("ridge", RidgeCV(alphas=ALPHA_GRID, cv=TimeSeriesSplit(n_splits=4))),
            ]
        )
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = pipe.predict(X.iloc[test_idx])

    valid = ~np.isnan(preds)
    y_val = y.to_numpy(dtype=float)[valid]
    p_val = preds[valid]
    metrics = {
        "cv_mae": round(float(mean_absolute_error(y_val, p_val)), 4),
        "cv_rmse": round(float(np.sqrt(mean_squared_error(y_val, p_val))), 4),
        "cv_samples": int(valid.sum()),
    }
    return preds, metrics


def _fit_ridge_pipeline(X: pd.DataFrame, y: pd.Series) -> Tuple[Pipeline, float]:
    """Fit StandardScaler + RidgeCV with chronological TimeSeriesSplit."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("ridge", RidgeCV(alphas=ALPHA_GRID, cv=TimeSeriesSplit(n_splits=5))),
        ]
    )
    pipe.fit(X, y)
    chosen_alpha = float(pipe.named_steps["ridge"].alpha_)
    return pipe, chosen_alpha


def _extract_feature_weights(pipe: Pipeline, feature_names: List[str]) -> Dict[str, float]:
    """Return standardized Ridge weights sorted by magnitude descending."""
    coefs = pipe.named_steps["ridge"].coef_
    pairs = sorted(
        zip(feature_names, coefs),
        key=lambda x: abs(float(x[1])),
        reverse=True,
    )
    return {name: round(float(val), 4) for name, val in pairs}


def _raw_poisson_over_probs(lam_t: np.ndarray, line: float) -> np.ndarray:
    """Vectorized discrete Poisson P(Total > line | no-push)."""
    t = np.arange(0, 26)
    mu = np.clip(lam_t, 1.0, 12.0)[:, None]
    pmf = poisson.pmf(t[None, :], mu)
    pmf /= pmf.sum(axis=1, keepdims=True)
    p_over = pmf[:, t > line + 1e-9].sum(axis=1)
    p_under = pmf[:, t < line - 1e-9].sum(axis=1)
    dec = np.maximum(p_over + p_under, 1e-9)
    return np.clip(p_over / dec, 0.01, 0.99)


def _platt_calibrated_over_probs(
    lam_t: np.ndarray, line: float, platt_a: float, platt_b: float
) -> np.ndarray:
    p_raw = _raw_poisson_over_probs(lam_t, line)
    z = platt_a + platt_b * logit(np.clip(p_raw, 0.005, 0.995))
    return np.clip(expit(z), 0.01, 0.99)


def _fit_calibration_params(
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    raw_t: np.ndarray,
    y_home_win: np.ndarray,
    y_is_ot: np.ndarray,
    h_sc: np.ndarray,
    a_sc: np.ndarray,
) -> Dict[str, float]:
    """
    Fit:
      1. Direct Moneyline Log-Loss optimal (margin_intercept, margin_slope) with tight intercept bounds.
      2. Empirical goalie-pull (tau_tie_pull, eps_empty_net).
      3. Out-of-fold Totals Platt calibration (tot_platt_a, tot_platt_b).
    """
    lam_sum = raw_h + raw_a
    raw_diff = raw_h - raw_a
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    m_gt = margin > 0
    m_lt = margin < 0
    m_eq = margin == 0

    def ml_obj(params: np.ndarray) -> float:
        b0, b1 = float(params[0]), float(params[1])
        cal_diff = b0 + b1 * raw_diff
        lh = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)

        ph = poisson.pmf(k[None, :], lh[:, None])
        pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True)
        pa /= pa.sum(axis=1, keepdims=True)
        grids = ph[:, :, None] * pa[:, None, :]

        p_reg_h = grids[:, m_gt].sum(axis=1)
        p_reg_a = grids[:, m_lt].sum(axis=1)
        p_tie = grids[:, m_eq].sum(axis=1)
        ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_h - p_reg_a), 0.38, 0.62)
        p_ml = np.clip(p_reg_h + ot_share * p_tie, 0.01, 0.99)
        return float(log_loss(y_home_win, p_ml))

    opt = minimize(
        ml_obj,
        x0=np.array([0.0, 1.35]),
        bounds=[(-0.08, 0.08), (1.00, 2.25)],
        method="L-BFGS-B",
    )
    intercept = float(opt.x[0]) if opt.success else 0.0
    slope = float(opt.x[1]) if opt.success else 1.35

    cal_diff = intercept + slope * raw_diff
    lam_h = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)

    ph = poisson.pmf(k[None, :], lam_h[:, None])
    pa = poisson.pmf(k[None, :], lam_a[:, None])
    ph /= ph.sum(axis=1, keepdims=True)
    pa /= pa.sum(axis=1, keepdims=True)
    grids = ph[:, :, None] * pa[:, None, :]

    raw_h2p = grids[:, margin >= 2].sum(axis=1)
    raw_a2p = grids[:, margin <= -2].sum(axis=1)
    raw_h1 = grids[:, margin == 1].sum(axis=1)
    raw_a1 = grids[:, margin == -1].sum(axis=1)
    raw_tie = grids[:, margin == 0].sum(axis=1)

    mean_1goal = float(np.mean(raw_h1 + raw_a1))
    obs_tie = float(np.mean(y_is_ot))
    raw_tie_mean = float(np.mean(raw_tie))
    obs_2plus = float(np.mean(np.abs(h_sc - a_sc) >= 2.0))
    raw_2plus_mean = float(np.mean(raw_h2p + raw_a2p))

    tau = float(np.clip((obs_tie - raw_tie_mean) / max(mean_1goal, 0.05), 0.0, 0.28))
    eps = float(np.clip((obs_2plus - raw_2plus_mean) / max(mean_1goal, 0.05), 0.0, 0.34))
    if tau + eps > 0.58:
        sc = 0.58 / (tau + eps)
        tau *= sc
        eps *= sc

    obs_tot = h_sc + a_sc
    tot_shift = float(np.clip(np.mean(obs_tot) - np.mean(raw_t), -0.35, 0.35))
    lam_t_cal = np.clip(raw_t + tot_shift, 3.5, 9.5)

    p55_raw = logit(_raw_poisson_over_probs(lam_t_cal, 5.5))
    p60_raw = logit(_raw_poisson_over_probs(lam_t_cal, 6.0))
    p65_raw = logit(_raw_poisson_over_probs(lam_t_cal, 6.5))

    y55 = (obs_tot > 5.5).astype(int)
    y65 = (obs_tot > 6.5).astype(int)
    mask60 = obs_tot != 6.0
    y60 = (obs_tot[mask60] > 6.0).astype(int)

    def tot_obj(params: np.ndarray) -> float:
        a_p, b_p = float(params[0]), float(params[1])
        q55 = np.clip(expit(a_p + b_p * p55_raw), 0.01, 0.99)
        q60 = np.clip(expit(a_p + b_p * p60_raw[mask60]), 0.01, 0.99)
        q65 = np.clip(expit(a_p + b_p * p65_raw), 0.01, 0.99)
        return float(
            log_loss(y55, q55) + log_loss(y60, q60) + log_loss(y65, q65)
        )

    t_opt = minimize(
        tot_obj,
        x0=np.array([0.0, 1.0]),
        bounds=[(-0.55, 0.55), (0.60, 1.80)],
        method="L-BFGS-B",
    )
    platt_a = float(t_opt.x[0]) if t_opt.success else 0.0
    platt_b = float(t_opt.x[1]) if t_opt.success else 1.0

    return {
        "margin_slope": round(slope, 4),
        "margin_intercept": round(intercept, 4),
        "tau_tie_pull": round(tau, 4),
        "eps_empty_net": round(eps, 4),
        "tot_mean_shift": round(tot_shift, 4),
        "tot_platt_a": round(platt_a, 4),
        "tot_platt_b": round(platt_b, 4),
    }


def _evaluate_calibrated_oos(
    sub: pd.DataFrame,
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    raw_t: np.ndarray,
    cal: Dict[str, float],
) -> Dict[str, Any]:
    """Evaluate calibrated probabilities on strictly held-out OOF games."""
    y_home_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    y_is_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)

    lam_sum = raw_h + raw_a
    cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (raw_h - raw_a)
    lam_h = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_t = np.clip(raw_t + cal["tot_mean_shift"], 3.5, 9.5)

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
    cal_home_ml = np.clip(h_reg + ot_share * cal_tie, 0.01, 0.99)

    ml_acc = float(np.mean((cal_home_ml >= 0.50).astype(int) == y_home_win))
    ml_brier = float(brier_score_loss(y_home_win, cal_home_ml))
    ml_logloss = float(log_loss(y_home_win, cal_home_ml))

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
    pa_t, pb_t = cal["tot_platt_a"], cal["tot_platt_b"]
    p55 = _platt_calibrated_over_probs(lam_t, 5.5, pa_t, pb_t)
    p60 = _platt_calibrated_over_probs(lam_t, 6.0, pa_t, pb_t)
    p65 = _platt_calibrated_over_probs(lam_t, 6.5, pa_t, pb_t)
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
        },
        "validation": {
            "oof_games": int(len(sub)),
            "ml_accuracy_pct": round(ml_acc * 100.0, 1),
            "ml_brier": round(ml_brier, 4),
            "ml_log_loss": round(ml_logloss, 4),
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
) -> Dict[str, Any]:
    """Fit calibration out-of-sample on first 50% OOF, audit on unseen final 50%, then fit production params."""
    valid = (~np.isnan(oof_home)) & (~np.isnan(oof_away)) & (~np.isnan(oof_total))
    sub = train_df.loc[valid].copy().reset_index(drop=True)
    rh = oof_home[valid]
    ra = oof_away[valid]
    rt = oof_total[valid]

    y_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    y_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)

    split_idx = max(len(sub) // 2, 100)
    fit_cal = _fit_calibration_params(
        rh[:split_idx],
        ra[:split_idx],
        rt[:split_idx],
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
        fit_cal,
    )

    prod_cal = _fit_calibration_params(rh, ra, rt, y_win, y_ot, h_sc, a_sc)
    prod_cal.update(audit["calibration_check"])
    prod_cal["cal_version"] = 4
    return {
        "calibration": prod_cal,
        "validation": audit["validation"],
    }


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """Train model_home.pkl, model_away.pkl, model_total.pkl + calibration audit."""
    config.ensure_directories()

    train = feat_df[feat_df["game_state"] == "post"].copy()
    train = train.dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total"]
    ).copy()

    min_season = int(train["season"].min()) if not train.empty else 2025
    warmup_mask = ~(
        (train["season"] == min_season)
        & ((train["home_szn_gp"] < 5) | (train["away_szn_gp"] < 5))
    )
    train = train[warmup_mask].copy()
    train = train.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    if len(train) < 200:
        raise RuntimeError(
            f"Insufficient real historical training rows ({len(train)}). Need at least 200."
        )

    X_home = features.get_side_feature_matrix(train, "home")
    y_home = train["target_home_reg"].astype(float)

    X_away = features.get_side_feature_matrix(train, "away")
    y_away = train["target_away_reg"].astype(float)

    X_tot = features.get_total_feature_matrix(train)
    y_tot = train["target_official_total"].astype(float)

    print(f"[model] Training & validating on {len(train)} real NHL games...")

    oof_home, home_cv = _walk_forward_predict(X_home, y_home)
    oof_away, away_cv = _walk_forward_predict(X_away, y_away)
    oof_tot, tot_cv = _walk_forward_predict(X_tot, y_tot)

    audit = _fit_poisson_grid_calibration_and_audit(train, oof_home, oof_away, oof_tot)

    model_home, alpha_home = _fit_ridge_pipeline(X_home, y_home)
    model_away, alpha_away = _fit_ridge_pipeline(X_away, y_away)
    model_total, alpha_total = _fit_ridge_pipeline(X_tot, y_tot)

    pred_h_in = np.clip(
        model_home.predict(X_home), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS
    )
    pred_a_in = np.clip(
        model_away.predict(X_away), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS
    )
    pred_t_in = np.clip(model_total.predict(X_tot), 3.5, 9.5)

    joblib.dump(model_home, config.MODEL_HOME_PKL)
    joblib.dump(model_away, config.MODEL_AWAY_PKL)
    joblib.dump(model_total, config.MODEL_TOTAL_PKL)

    meta = {
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "n_games": int(len(train)),
        "date_min": str(train["game_date_et"].min()),
        "date_max": str(train["game_date_et"].max()),
        "home_model": {
            "alpha": round(alpha_home, 4),
            "target": "target_home_reg",
            "train_mean_target": round(float(y_home.mean()), 4),
            "train_mean_pred": round(float(pred_h_in.mean()), 4),
            **home_cv,
            "features": list(X_home.columns),
            "weights": _extract_feature_weights(model_home, list(X_home.columns)),
        },
        "away_model": {
            "alpha": round(alpha_away, 4),
            "target": "target_away_reg",
            "train_mean_target": round(float(y_away.mean()), 4),
            "train_mean_pred": round(float(pred_a_in.mean()), 4),
            **away_cv,
            "features": list(X_away.columns),
            "weights": _extract_feature_weights(model_away, list(X_away.columns)),
        },
        "total_model": {
            "alpha": round(alpha_total, 4),
            "target": "target_official_total",
            "train_mean_target": round(float(y_tot.mean()), 4),
            "train_mean_pred": round(float(pred_t_in.mean()), 4),
            **tot_cv,
            "features": list(X_tot.columns),
            "weights": _extract_feature_weights(model_total, list(X_tot.columns)),
        },
        **audit,
    }

    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    val = audit["validation"]
    cal = audit["calibration"]
    print(
        f"[model] Side CV MAE={home_cv['cv_mae']}/{away_cv['cv_mae']} | Total CV MAE={tot_cv['cv_mae']} | "
        f"Unseen OOS ML Acc={val['ml_accuracy_pct']}% (Brier={val['ml_brier']}) | "
        f"slope={cal['margin_slope']}, platt=({cal['tot_platt_a']},{cal['tot_platt_b']})"
    )
    return meta


def load_models() -> Tuple[Pipeline, Pipeline, Pipeline]:
    """Load persisted model_home, model_away, and model_total pipelines."""
    if not (
        config.MODEL_HOME_PKL.exists()
        and config.MODEL_AWAY_PKL.exists()
        and config.MODEL_TOTAL_PKL.exists()
    ):
        raise FileNotFoundError("Trained model artifacts not found in models/.")
    return (
        joblib.load(config.MODEL_HOME_PKL),
        joblib.load(config.MODEL_AWAY_PKL),
        joblib.load(config.MODEL_TOTAL_PKL),
    )


if __name__ == "__main__":
    if not config.GAMES_CSV.exists():
        raise SystemExit("Run ingest.py first to populate data/nhl_games.csv.")
    games = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    fdf = features.build_feature_table(games)
    train_models(fdf)
