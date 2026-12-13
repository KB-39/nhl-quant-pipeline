from __future__ import annotations

from pathlib import Path
from typing import List

import config

EXPORT_PATH = config.REPORTS_DIR / "CODEBASE_EXPORT.md"

# List of all source code files to bundle (data and binary .pkl files are strictly excluded)
SOURCE_FILES: List[Path] = [
    config.BASE_DIR / ".github" / "workflows" / "nhl_pipeline.yml",
    config.BASE_DIR / "requirements.txt",
    config.BASE_DIR / ".gitignore",
    config.BASE_DIR / "config.py",
    config.BASE_DIR / "espn_client.py",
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
1. Data Lineage & Normalization:
   - Covers 2023–2026 NHL regular season & Stanley Cup playoff games (~4,700 total games). Arizona Coyotes (ARI) lineage maps cleanly to Utah (UTA).
   - Regulation vs. Shootout Normalization: ESPN awards a "+1 ghost goal" in shootouts (SO). We track true on-ice hockey goals cleanly (stripping the shootout ghost goal) so shootout coin flips never distort offensive or defensive goal rates.
2. Feature Engineering (features.py):
   - Strictly causal .shift(1) with zero lookahead leakage.
   - MoneyPuck Flurry/Score/Venue-Adjusted xG (att_sos_xgf_side, def_sos_xga_side), 5v5 xG%, 5v5 Corsi%.
   - Composite weighting: 60% Season Baseline + 40% Trailing 10G on Two-Pass Strength-of-Schedule (SOS) Goals and Shots.
   - Dedicated Totals features: 50% Trailing 10G + 50% Trailing 5G pace, combined xG/SOG, combined PDO (SH% + SV%), special teams matchups (PP vs PK), and B2B rest context.
3. Machine Learning Modeling (model.py - cal_version = 12):
   - Direct training regression runs on modern 2024–2026 era (3,310 games) with exponential time-decay sample_weight (half-life ~1,600 games) so modern parity dominates over older 2023 play.
   - Unified Symmetric Team-Goal RidgeCV (trained across 2*N team-games with is_home flag) eliminating alpha asymmetry between home and away.
   - Direct Moneyline LogisticRegression on (Home - Away) feature differentials.
   - Calibration Engine: Optimized blend (w_logit_ml) between Direct Logistic and Poisson grid, Temperature recalibration (temp_a, temp_b) preventing favorite overconfidence, and late-game goalie-pull calibration (tau regulation tie rate, eps empty-net cover rate).
   - Dedicated Totals RidgeCV with Platt recalibration across 5.5, 6.0 (non-push), and 6.5.
4. Starting Goalies & Injuries (goalies.py & injuries.py):
   - 3-tier starting goalie resolution: DailyFaceoff (Confirmed/Likely) -> ESPN probables -> player_gamelogs healthy #1 starter or B2B #2 backup.
   - Stationary multi-season Bayesian goalie pooling from MoneyPuck GSAx/60 (K=2,400 min / 40 starts) and SV% (K=1,200 shots), regressed with a 0.70 factor and clamped [-0.22, +0.26] to prevent small-sample rookie distortion.
   - Empirical Skater Injury GAR (injuries.py): Replacement-level offensive/defensive dropoff, 14-day ghost filter (baked in if inactive >14 days), capped at 0.50G.
5. Betting Mechanics & Closing-Line Logging (forward_log.py):
   - Closing-Line Freeze: Games are updated pre-game, but permanently locked in forward_log.csv the instant puck drops (game_state != 'pre').
   - Odds guards: abs(val) >= 100 enforced on all American odds to prevent percentage trend splits from masquerading as betting odds.
   - Flat unit sizing: Risk to win 1.00u on negative favorites (|odds|/100 to win 1.0u); Risk 1.00u on positive underdogs to win (odds/100).
6. Dashboard & Reporting (signals.py & README.md):
   - NBA-style executive dashboard with Shields.io status/P&L badges, Slate Pulse, Performance & P&L table, Top Edges, 4-column Action Board, Previous Slate Results audit, and collapsible drawers for Injuries, Math, and Validation/P&L curve.

=== CURRENT LIVE PERFORMANCE STATUS ===
- Cumulative Live Track Record (Dec 10–12 slates): 14W – 8L (63.6%), +7.08u Net Profit, +22.6% ROI.
- Moneylines (+EV): 6W – 2L (75.0%), +4.50u.
- Puck Lines ATS: 5W – 3L (62.5%), +2.64u.
- All-Game Outright Winners: 17W – 11L (60.7%).
- Model Diagnostics: Unseen holdout Brier = 0.2388 (surpassing the 0.23850 benchmark), Side Live Goal MAE = 1.38.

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
