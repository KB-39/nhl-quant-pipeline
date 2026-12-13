from __future__ import annotations

from pathlib import Path
from typing import List

import config

EXPORT_PATH = config.REPORTS_DIR / "CODEBASE_EXPORT.md"

# Complete list of all repo source code & workflow files (data and binary .pkl files excluded)
SOURCE_FILES: List[Path] = [
    config.BASE_DIR / ".github" / "workflows" / "nhl_pipeline.yml",
    config.BASE_DIR / "requirements.txt",
    config.BASE_DIR / ".gitignore",
    config.BASE_DIR / "config.py",
    config.BASE_DIR / "espn_client.py",
    config.BASE_DIR / "ingest.py",
    config.BASE_DIR / "moneypuck_client.py",
    config.BASE_DIR / "goalies.py",
    config.BASE_DIR / "injuries.py",
    config.BASE_DIR / "features.py",
    config.BASE_DIR / "model.py",
    config.BASE_DIR / "project.py",
    config.BASE_DIR / "forward_log.py",
    config.BASE_DIR / "signals.py",
    config.BASE_DIR / "bundle_code.py",
    config.BASE_DIR / "main.py",
]

MASTER_PROMPT_HEADER = """# 🏒 NHL QUANTITATIVE BETTING PIPELINE — MASTER CODEBASE DOSSIER

Act as an elite Sports Data Scientist, Quantitative Hedge Fund Risk Manager, and Senior Python Engineer. We are developing an institutional-grade, fully automated, cloud-hosted machine learning pipeline that predicts NHL Moneyline Winners (+EV), Puck Line Spreads (-1.5 / +1.5), and Game Totals (Over/Under 5.5, 6.0, 6.5).

=== STRICT MOBILE (IPHONE) ENGINEERING RULES ===
1. I work entirely from my iPhone. You MUST ALWAYS provide full, complete files as plain text in the chat whenever we write or update code. NEVER output partial diffs, "replace lines X-Y", or incomplete snippets.
2. Guide me step-by-step, 1–3 files at a time so it is easy to paste into GitHub Mobile on Safari without overwhelming the workflow.
3. 100% Free, Unblocked Cloud-Safe Data Only: Never use blocked scrapers or paid APIs. Use ESPN's public NHL APIs (scoreboard, summary, injuries, probables) + MoneyPuck public daily CSVs (gameByGame xG/Corsi + season goalie GSAx/60) + DailyFaceoff starting goalies (with ESPN fallback).

=== CURRENT SYSTEM ARCHITECTURE & MATHEMATICAL ENGINE ===
1. Data Lineage & Normalization (espn_client.py & ingest.py):
   - Covers 2023–present NHL regular season & Stanley Cup playoff games (~4,700+ total games). Arizona Coyotes (ARI) lineage maps cleanly to Utah (UTA).
   - Regulation vs. Shootout Normalization: ESPN awards a "+1 ghost goal" in shootouts (SO). We preserve summary-verified shootout normalization across lookback refreshes so shootout coin flips never distort offensive or defensive goal rates.
   - Odds Integrity: abs(val) >= 100 enforced on all American odds; Spreads and Totals merged atomically per line; live "in" odds never pollute odds_cache.csv.
2. Feature Engineering (features.py):
   - Strictly causal .shift(1) with zero lookahead leakage and within-season 10G/5G rolling windows (eliminating Week-1 cross-season contamination).
   - MoneyPuck Flurry/Score/Venue-Adjusted xG (att_sos_xgf_side, def_sos_xga_side), 5v5 xG%, 5v5 Corsi%.
   - Composite weighting: 60% Empirical Bayes Season Baseline + 40% Trailing 10G on Two-Pass Strength-of-Schedule (SOS) Goals and Shots.
   - Dedicated Totals features: 50% Trailing 10G + 50% Trailing 5G pace, combined xG/SOG, combined PDO (SH% + SV%), special teams matchups (PP vs PK), and B2B rest context.
3. Machine Learning & Coherent Calibration (model.py & project.py - cal_version = 12):
   - Direct training regression runs on modern era (season >= 2025) with exponential time-decay sample_weight (scale=1,600 games) and CV-fold-scaled Ridge/Logistic regularization.
   - Unified Symmetric Team-Goal Ridge (trained across 2*N team-games with is_home flag) + Direct Moneyline LogisticRegression on (Home - Away) feature differentials.
   - Two-pass coupled calibration: Margin calibration jointly solved with goalie-pull (tau) and empty-net (eps) grid shifts, blended with Direct Logistic (w_logit_ml) and temperature-scaled (temp_a, temp_b).
   - Dedicated Totals Ridge with Platt recalibration across 5.5, 6.0 (non-push), and 6.5.
   - Live logit-space injury/goalie updates and 24-step bisection anchoring the 11x11 Poisson grid to the final calibrated win probability so Moneyline, Puck Line, and Projected Score stay 100% coherent.
4. Starting Goalies & Injuries (goalies.py & injuries.py):
   - 3-tier starting goalie resolution: DailyFaceoff (date-filtered, Confirmed/Likely) -> ESPN probables -> player_gamelogs healthy #1 starter or B2B #2 backup.
   - Stationary multi-season Bayesian goalie pooling from MoneyPuck GSAx/60 (K=2,400 min / 40 starts) and SV% (K=1,200 shots), regressed 0.70 and clamped [-0.22, +0.26] with symmetric B2B backup adjustment.
   - Empirical Skater Injury GAR (injuries.py): Strictly causal replacement-level dropoff using team games missed (immune to Olympic/All-Star breaks) with smooth taper [1.0, 0.7, 0.4, 0.0] and 0.50G cap.
5. Betting Mechanics & True EV Engine (project.py & forward_log.py):
   - True Expected ROI gating: Ranks and thresholds plays on expected return per unit risked (including payout asymmetry and (1 - p_push) on integer totals like 6.0) alongside minimum probability edge guards.
   - Tiers: Diamond (EV >= 11%), Sweet Spot (EV >= 8%), Strong (+EV >= 5%).
   - Closing-Line Freeze: Pre-game projections refresh up to puck drop and permanently lock in forward_log.csv once game_state != 'pre'.
6. Dashboard & Reporting (signals.py & README.md):
   - Executive dashboard with Shields.io status/P&L badges, Slate Pulse, Performance & P&L table, Top Edges, 4-column Action Board, Previous Slate Results audit, and collapsible drawers for Injuries, Math, and Validation/P&L curve.

Below is the complete, full-text source code for every file in the repository.
Confirm that you understand all domain rules, mathematical frameworks, and the iPhone full-file plain-text requirement. Await my instructions for what we are reviewing or updating next.

================================================================================
"""


def export_codebase() -> None:
    """Concatenate all repo Python and YAML source files into reports/CODEBASE_EXPORT.md."""
    config.ensure_directories()
    lines = [MASTER_PROMPT_HEADER]

    for path in SOURCE_FILES:
        if not path.exists():
            continue
        rel_path = path.relative_to(config.BASE_DIR)
        ext = path.suffix.lower().lstrip(".")
        syntax = "yaml" if ext in ("yml", "yaml") else ("python" if ext == "py" else "text")

        try:
            content = path.read_text(encoding="utf-8")
        except Exception:
            continue

        lines.append(f"\n{'=' * 80}")
        lines.append(f"FILE: {rel_path}")
        lines.append(f"{'=' * 80}\n")
        lines.append(f"```{syntax}")
        lines.append(content.rstrip())
        lines.append("```\n")

    EXPORT_PATH.write_text("\n".join(lines), encoding="utf-8")
    print(f"[bundle] Exported complete source codebase to {EXPORT_PATH} ({EXPORT_PATH.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    export_codebase()
