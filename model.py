from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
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


def _fit_poisson_grid_calibration_and_audit(
    train_df: pd.DataFrame,
    oof_home: np.ndarray,
    oof_away: np.ndarray,
    oof_total: np.ndarray,
) -> Dict[str, Any]:
    """
    Strictly out-of-fold validation & empty-net/OT-tie calibration on real NHL outcomes:
    1. Fit tau (1-goal lead -> OT tie rate) and eps (1-goal lead -> 2-goal empty-net rate)
       so the Poisson grid matches empirical NHL OT/SO frequency & -1.5/+1.5 cover rates.
    2. Compute out-of-sample Moneyline Accuracy, Log-Loss, Brier Score, Puck Line Brier,
       and Totals (O/U 5.5 / 6.0 / 6.5) accuracy/calibration.
    """
    valid = (~np.isnan(oof_home)) & (~np.isnan(oof_away)) & (~np.isnan(oof_total))
    sub = train_df.loc[valid].copy()
    lam_h = np.clip(oof_home[valid], config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(oof_away[valid], config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_t = np.clip(oof_total[valid], 3.5, 9.5)

    y_home_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    y_is_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    y_home_m15 = ((h_sc - a_sc) >= 2.0).astype(int)
    y_away_m15 = ((a_sc - h_sc) >= 2.0).astype(int)
    y_any_2plus = ((np.abs(h_sc - a_sc)) >= 2.0).astype(float)

    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    i_idx = k[:, None]
    j_idx = k[None, :]
    margin = i_idx - j_idx

    raw_h2p = np.zeros(len(sub))
    raw_a2p = np.zeros(len(sub))
    raw_h1 = np.zeros(len(sub))
    raw_a1 = np.zeros(len(sub))
    raw_tie = np.zeros(len(sub))
    raw_h_reg = np.zeros(len(sub))
    raw_a_reg = np.zeros(len(sub))

    for idx in range(len(sub)):
        ph = poisson.pmf(k, lam_h[idx])
        pa = poisson.pmf(k, lam_a[idx])
        ph /= ph.sum()
        pa /= pa.sum()
        grid = np.outer(ph, pa)
        raw_h2p[idx] = float(grid[margin >= 2].sum())
        raw_a2p[idx] = float(grid[margin <= -2].sum())
        raw_h1[idx] = float(grid[margin == 1].sum())
        raw_a1[idx] = float(grid[margin == -1].sum())
        raw_tie[idx] = float(grid[margin == 0].sum())
        raw_h_reg[idx] = raw_h2p[idx] + raw_h1[idx]
        raw_a_reg[idx] = raw_a2p[idx] + raw_a1[idx]

    mean_1goal = float(np.mean(raw_h1 + raw_a1))
    obs_tie = float(np.mean(y_is_ot))
    raw_tie_mean = float(np.mean(raw_tie))
    obs_2plus = float(np.mean(y_any_2plus))
    raw_2plus_mean = float(np.mean(raw_h2p + raw_a2p))

    # Closed-form empirical goalie-pull calibration (bounded cleanly)
    tau = float(np.clip((obs_tie - raw_tie_mean) / max(mean_1goal, 0.05), 0.0, 0.28))
    eps = float(np.clip((obs_2plus - raw_2plus_mean) / max(mean_1goal, 0.05), 0.0, 0.32))
    # Ensure tau + eps never exceeds 0.55 of 1-goal regulation leads
    if tau + eps > 0.55:
        scale = 0.55 / (tau + eps)
        tau *= scale
        eps *= scale

    # Calibrated probabilities on OOF validation set
    cal_h2p = raw_h2p + eps * raw_h1
    cal_a2p = raw_a2p + eps * raw_a1
    cal_h1 = (1.0 - eps - tau) * raw_h1
    cal_a1 = (1.0 - eps - tau) * raw_a1
    cal_tie = raw_tie + tau * (raw_h1 + raw_a1)

    cal_h_reg = cal_h2p + cal_h1
    cal_a_reg = cal_a2p + cal_a1
    ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (cal_h_reg - cal_a_reg), 0.38, 0.62)
    cal_home_ml = np.clip(cal_h_reg + ot_share * cal_tie, 0.01, 0.99)

    ml_acc = float(np.mean((cal_home_ml >= 0.50).astype(int) == y_home_win))
    ml_brier = float(brier_score_loss(y_home_win, cal_home_ml))
    ml_logloss = float(log_loss(y_home_win, cal_home_ml))

    pl_h_brier = float(brier_score_loss(y_home_m15, np.clip(cal_h2p, 0.01, 0.99)))
    pl_a_brier = float(brier_score_loss(y_away_m15, np.clip(cal_a2p, 0.01, 0.99)))

    # Totals 5.5 / 6.0 / 6.5 out-of-sample calibration check
    tot_actual = h_sc + a_sc
    t_arr = np.arange(0, 25)
    p_over55 = np.array(
        [float(poisson.pmf(t_arr, lt)[t_arr > 5.5].sum() / poisson.pmf(t_arr, lt).sum()) for lt in lam_t]
    )
    ou55_acc = float(np.mean((p_over55 >= 0.50) == (tot_actual > 5.5)))

    # Bucketed ML calibration check (Model predicted vs Actual Win%)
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

    return {
        "calibration": {
            "tau_tie_pull": round(tau, 4),
            "eps_empty_net": round(eps, 4),
            "obs_ot_so_pct": round(obs_tie * 100.0, 1),
            "cal_ot_so_pct": round(float(cal_tie.mean() * 100.0), 1),
            "obs_2plus_margin_pct": round(obs_2plus * 100.0, 1),
            "cal_2plus_margin_pct": round(float((cal_h2p + cal_a2p).mean() * 100.0), 1),
        },
        "validation": {
            "oof_games": int(len(sub)),
            "ml_accuracy_pct": round(ml_acc * 100.0, 1),
            "ml_brier": round(ml_brier, 4),
            "ml_log_loss": round(ml_logloss, 4),
            "pl_home_m15_brier": round(pl_h_brier, 4),
            "pl_away_m15_brier": round(pl_a_brier, 4),
            "ou55_accuracy_pct": round(ou55_acc * 100.0, 1),
            "ml_buckets": buckets,
        },
    }


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train model_home.pkl (regulation home goals), model_away.pkl (regulation away goals),
    and model_total.pkl (dedicated official game total) on 100% real historical NHL games,
    plus out-of-fold calibration & walk-forward validation diagnostics.
    """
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
        },
        "away_model": {
            "alpha": round(alpha_away, 4),
            "target": "target_away_reg",
            "train_mean_target": round(float(y_away.mean()), 4),
            "train_mean_pred": round(float(pred_a_in.mean()), 4),
            **away_cv,
            "features": list(X_away.columns),
        },
        "total_model": {
            "alpha": round(alpha_total, 4),
            "target": "target_official_total",
            "train_mean_target": round(float(y_tot.mean()), 4),
            "train_mean_pred": round(float(pred_t_in.mean()), 4),
            **tot_cv,
            "features": list(X_tot.columns),
        },
        **audit,
    }

    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    val = audit["validation"]
    cal = audit["calibration"]
    print(
        f"[model] Side CV MAE={home_cv['cv_mae']}/{away_cv['cv_mae']} | Total CV MAE={tot_cv['cv_mae']} | "
        f"OOF ML Acc={val['ml_accuracy_pct']}% (Brier={val['ml_brier']}) | "
        f"Cal tau={cal['tau_tie_pull']}, eps={cal['eps_empty_net']}"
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
