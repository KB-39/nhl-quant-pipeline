from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

ALPHA_GRID = np.logspace(-1, 5, 61)


def _walk_forward_eval(
    X: pd.DataFrame, y: pd.Series, n_splits: int = 5
) -> Dict[str, float]:
    """Compute strict chronological walk-forward out-of-sample MAE & RMSE."""
    tscv = TimeSeriesSplit(n_splits=n_splits)
    preds = np.full(len(y), np.nan, dtype=float)

    for train_idx, test_idx in tscv.split(X):
        pipe = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "ridge",
                    RidgeCV(
                        alphas=ALPHA_GRID,
                        cv=TimeSeriesSplit(n_splits=4),
                    ),
                ),
            ]
        )
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        preds[test_idx] = pipe.predict(X.iloc[test_idx])

    valid = ~np.isnan(preds)
    y_val = y.to_numpy(dtype=float)[valid]
    p_val = preds[valid]
    return {
        "cv_mae": round(float(mean_absolute_error(y_val, p_val)), 4),
        "cv_rmse": round(float(np.sqrt(mean_squared_error(y_val, p_val))), 4),
        "cv_samples": int(valid.sum()),
    }


def _fit_ridge_pipeline(X: pd.DataFrame, y: pd.Series) -> Tuple[Pipeline, float]:
    """Fit StandardScaler + RidgeCV with chronological TimeSeriesSplit."""
    pipe = Pipeline(
        [
            ("scaler", StandardScaler()),
            (
                "ridge",
                RidgeCV(
                    alphas=ALPHA_GRID,
                    cv=TimeSeriesSplit(n_splits=5),
                ),
            ),
        ]
    )
    pipe.fit(X, y)
    chosen_alpha = float(pipe.named_steps["ridge"].alpha_)
    return pipe, chosen_alpha


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train model_home.pkl (regulation home goals), model_away.pkl (regulation away goals),
    and model_total.pkl (dedicated official game total) on 100% real historical NHL games.
    """
    config.ensure_directories()

    train = feat_df[feat_df["game_state"] == "post"].copy()
    train = train.dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total"]
    ).copy()

    # Warmup guard: skip very first 5 games of initial 2024-25 season when no prior season exists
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

    print(f"[model] Training on {len(train)} real NHL games...")

    home_cv = _walk_forward_eval(X_home, y_home)
    away_cv = _walk_forward_eval(X_away, y_away)
    tot_cv = _walk_forward_eval(X_tot, y_tot)

    model_home, alpha_home = _fit_ridge_pipeline(X_home, y_home)
    model_away, alpha_away = _fit_ridge_pipeline(X_away, y_away)
    model_total, alpha_total = _fit_ridge_pipeline(X_tot, y_tot)

    # Evaluate implied regulation margin / sum CV accuracy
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
    }

    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    print(
        f"[model] Home CV MAE={home_cv['cv_mae']} (alpha={alpha_home:.1f}) | "
        f"Away CV MAE={away_cv['cv_mae']} (alpha={alpha_away:.1f}) | "
        f"Total CV MAE={tot_cv['cv_mae']} (alpha={alpha_total:.1f})"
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
