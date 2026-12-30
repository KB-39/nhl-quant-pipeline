from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pandas as pd

import bundle_code
import config
import exchanges
import features
import forward_log
import ingest
import model
import moneypuck_client
import project
import signals

CT_ZONE = ZoneInfo(config.TZ_CT)


def _needs_training(feat_df: pd.DataFrame, force_retrain: bool = False) -> bool:
    if force_retrain:
        return True
    if not (
        config.MODEL_HOME_PKL.exists()
        and config.MODEL_AWAY_PKL.exists()
        and config.MODEL_TOTAL_PKL.exists()
        and model.MODEL_ML_PKL.exists()
        and config.MODEL_META_JSON.exists()
    ):
        return True
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cal = meta.get("calibration") or {}
        if cal.get("cal_version") != model.CAL_VERSION or "temp_b" not in cal:
            return True

        # Retrain at most once per CT calendar day (immune to GitHub cron lag)
        # so evening/mid-slate runs stay fast and use identical weights all day.
        trained_raw = str(meta.get("trained_utc") or "").strip()
        if trained_raw:
            try:
                trained_dt = datetime.fromisoformat(trained_raw.replace("Z", "+00:00"))
                if trained_dt.tzinfo is None:
                    trained_dt = trained_dt.replace(tzinfo=timezone.utc)
                trained_date_ct = trained_dt.astimezone(CT_ZONE).strftime("%Y-%m-%d")
                today_ct = datetime.now(CT_ZONE).strftime("%Y-%m-%d")
                if trained_date_ct >= today_ct:
                    return False
            except Exception:
                pass

        train_valid = feat_df[
            (feat_df["game_state"] == "post")
            & (pd.to_numeric(feat_df["season"], errors="coerce") >= 2025)
        ].dropna(subset=["target_home_reg", "target_away_reg", "target_official_total"])

        cur_n_games = int(len(train_valid))
        cur_max_date = str(train_valid["game_date_et"].max() or "") if not train_valid.empty else ""
        prev_n_games = int(meta.get("n_games") or 0)
        prev_max_date = str(meta.get("date_max") or "")

        return bool(
            (cur_max_date and cur_max_date > prev_max_date)
            or (cur_n_games > 0 and cur_n_games > prev_n_games)
        )
    except Exception:
        return True


def run_pipeline(
    force_full_ingest: bool = False,
    force_retrain: bool = False,
    target_date_et: str | None = None,
) -> None:
    config.ensure_directories()
    today_et = ingest.today_et_str()
    slate_date_et = target_date_et or today_et
    tomorrow_et = ingest.tomorrow_et_str(slate_date_et)
    is_historical_override = bool(target_date_et and target_date_et < today_et)
    print(f"[main] Starting NHL Quant Pipeline ({config.REGIME_VERSION}) for ET slate date: {slate_date_et}")

    # 1. Ingest real ESPN historical (2023-present) + live games, boxscores, player/goalie logs, & DK ref odds
    games_df, _ = ingest.run_ingest(force_full=force_full_ingest)

    # 2. Sync MoneyPuck game-by-game xG/Corsi + multi-season goalie GSAx/60
    post_df = games_df[games_df["game_state"] == "post"]
    latest_post_date = str(post_df["game_date_et"].max() or "") if not post_df.empty else ""
    mp_df = moneypuck_client.sync_moneypuck_games(latest_post_date)
    moneypuck_client.sync_moneypuck_goalies()

    # 3. Build strictly causal MoneyPuck xG + Two-Pass SOS feature table
    feat_df = features.build_feature_table(games_df, mp_df=mp_df)
    if feat_df.empty:
        raise RuntimeError("Feature table is empty — check ESPN ingestion data.")

    # 4. Train or refresh daily Time-Decayed Unified Ridge + Logistic ML models (once per CT day)
    if _needs_training(feat_df, force_retrain=force_retrain):
        model.train_models(feat_df)
    else:
        print("[main] Models up-to-date for today's slate; loading persisted artifacts.")

    # 5. Fetch live keyless Kalshi & Polymarket US order books (skip on empty/historical slates)
    has_today = bool((feat_df["game_date_et"].astype(str) == str(slate_date_et)).any())
    has_tomorrow = bool((feat_df["game_date_et"].astype(str) == str(tomorrow_et)).any())
    today_ex = exchanges.fetch_exchange_quotes(slate_date_et) if (has_today and not is_historical_override) else {}
    tmrw_ex = exchanges.fetch_exchange_quotes(tomorrow_et) if (has_tomorrow and not is_historical_override) else {}

    # 6. Run calibrated v20 projections priced across Kalshi & Polymarket US (DK silent fallback)
    proj_df, inj_report = project.project_slate(
        feat_df,
        slate_date_et,
        use_dailyfaceoff=(not is_historical_override),
        exchange_quotes=today_ex,
    )
    tomorrow_df, tomorrow_inj = project.project_slate(
        feat_df,
        tomorrow_et,
        use_dailyfaceoff=False,
        exchange_quotes=tmrw_ex,
    )
    print(
        f"[main] Projected {len(proj_df)} game(s) for {slate_date_et} "
        f"(+{len(tomorrow_df)} early-look games for {tomorrow_et})."
    )

    if is_historical_override:
        print(f"[main] Historical --date ({slate_date_et}) run complete; skipping live forward_log & README overwrite.")
        return

    # 7. Update forward_log.csv (frozen entry_*, entry_mid, exchange CLV, snapshots) + grade finished games
    log_df = forward_log.update_forward_log(proj_df, games_df)

    # 8. Sync Trading Terminal self-contained dashboard to reports/nhl_signals.md & README.md
    signals.render_dashboard(
        proj_df,
        log_df,
        inj_report,
        slate_date_et,
        tomorrow_df=tomorrow_df,
        tomorrow_et=tomorrow_et,
        tomorrow_inj=tomorrow_inj,
    )

    # 9. Export complete source codebase dossier to reports/CODEBASE_EXPORT.md
    bundle_code.export_codebase()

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
