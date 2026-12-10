from __future__ import annotations

import argparse
import json

import config
import features
import forward_log
import ingest
import model
import project
import signals


def _needs_training(games_df, force_retrain: bool = False) -> bool:
    if force_retrain:
        return True
    if not (
        config.MODEL_HOME_PKL.exists()
        and config.MODEL_AWAY_PKL.exists()
        and config.MODEL_TOTAL_PKL.exists()
        and config.MODEL_META_JSON.exists()
    ):
        return True
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cal = meta.get("calibration") or {}
        val = meta.get("validation") or {}
        if (
            "margin_slope" not in cal
            or "tot_dispersion_phi" not in cal
            or "ou_calibration" not in val
        ):
            return True
        prev_max_date = str(meta.get("date_max") or "")
        post_df = games_df[games_df["game_state"] == "post"]
        cur_max_date = str(post_df["game_date_et"].max() or "") if not post_df.empty else ""
        return bool(cur_max_date and cur_max_date > prev_max_date)
    except Exception:
        return True


def run_pipeline(
    force_full_ingest: bool = False,
    force_retrain: bool = False,
    target_date_et: str | None = None,
) -> None:
    config.ensure_directories()
    slate_date_et = target_date_et or ingest.today_et_str()
    tomorrow_et = ingest.tomorrow_et_str(slate_date_et)
    print(f"[main] Starting NHL Quant Pipeline for ET slate date: {slate_date_et}")

    # 1. Ingest real ESPN historical + live games, boxscores, player logs, & odds
    games_df, _ = ingest.run_ingest(force_full=force_full_ingest)

    # 2. Build strictly causal .shift(1) + Two-Pass SOS feature table
    feat_df = features.build_feature_table(games_df)
    if feat_df.empty:
        raise RuntimeError("Feature table is empty — check ESPN ingestion data.")

    # 3. Train or refresh StandardScaler + RidgeCV models & calibration audit
    if _needs_training(games_df, force_retrain=force_retrain):
        model.train_models(feat_df)
    else:
        print("[main] Models up-to-date; loading persisted artifacts.")

    # 4. Run live Poisson Score Grid projections for today's slate & tomorrow's early look
    proj_df, inj_report = project.project_slate(feat_df, slate_date_et)
    tomorrow_df, _ = project.project_slate(feat_df, tomorrow_et)
    print(
        f"[main] Projected {len(proj_df)} game(s) for {slate_date_et} "
        f"(+{len(tomorrow_df)} early-look games for {tomorrow_et})."
    )

    # 5. Update forward_log.csv (strict pre-tip logging & overwrite) + grade finished games
    log_df = forward_log.update_forward_log(proj_df, games_df)

    # 6. Sync visual executive dashboard to reports/nhl_signals.md & README.md
    signals.render_dashboard(
        proj_df,
        log_df,
        inj_report,
        slate_date_et,
        tomorrow_df=tomorrow_df,
        tomorrow_et=tomorrow_et,
    )
    print("[main] Pipeline finished successfully.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Automated NHL Quant Betting Pipeline")
    parser.add_argument("--force-full", action="store_true", help="Re-ingest all historical seasons")
    parser.add_argument("--retrain", action="store_true", help="Force model retraining")
    parser.add_argument("--date", type=str, default=None, help="Override ET slate date (YYYY-MM-DD)")
    args = parser.parse_args()

    run_pipeline(
        force_full_ingest=args.force_full,
        force_retrain=args.retrain,
        target_date_et=args.date,
    )
