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
2. Guide me step-by-step, 1–2 files at a time so responses never exceed copy limits on GitHub Mobile Safari.
3. 100% Free, Unblocked Cloud-Safe Data Only: Never use blocked scrapers or paid APIs. Use ESPN's public NHL APIs (scoreboard, summary, injuries, probables) + MoneyPuck public daily CSVs (gameByGame xG/HD-xG/Corsi + season goalie GSAx/60) + DailyFaceoff starting goalies (with ESPN fallback).

=== CURRENT SYSTEM ARCHITECTURE & MATHEMATICAL ENGINE ===
1. Data Lineage & Normalization (espn_client.py, ingest.py, forward_log.py):
   - Covers 2023–present NHL regular season & Stanley Cup playoff games (~4,700+ total games). Arizona Coyotes (ARI) lineage maps cleanly to Utah (UTA).
   - Preserves summary-verified Shootout (SO) normalization across lookback refreshes.
   - Odds Integrity: abs(val) >= 100 enforced; Spreads and Totals merged atomically per line; live "in" odds never pollute odds_cache.csv; neutral-site home/away swaps auto-flip odds & grading scores by team identity.
2. Feature Engineering (features.py):
   - Strictly causal .shift(1) within-season rolling windows (zero lookahead or Week-1 cross-season contamination).
   - MoneyPuck Flurry/Score/Venue-Adjusted xG, High-Danger xG, 5v5 xG%, 5v5 Corsi%, Two-Pass SOS Goals & Shots.
   - Side composite: 60% Season + 40% 10G. Totals composite: 50% Season + 35% 10G + 15% 5G.
3. Machine Learning & Calibration (model.py - cal_version = 18):
   - Trains on modern era (season >= 2025) with exponential time-decay (scale=1,600 games) and CV-fold-scaled regularization.
   - Unified Symmetric Team-Goal Ridge (2*N team-games with is_home flag) + deduplicated Moneyline LogisticRegression (ML_DIFF_COLS removes exact -1x mirror features).
   - Totals blend weight (tot_w_sum) optimizes 1xN Totals Ridge vs 2xN Unified Goal sum with Negative Binomial over-dispersion (tot_disp) and Platt scaling across 5.5, 6.0 (non-push), and 6.5.
4. Starting Goalies & Injuries (goalies.py & injuries.py):
   - 3-tier resolution: DailyFaceoff (date-filtered) -> ESPN probables -> player_gamelogs healthy #1 starter or B2B #2 backup.
   - Responsive multi-season Bayesian pooling (K=25 starts, weights {1.00, 0.40, 0.15}) with replacement-level prior (-0.10 GSAx/60, 0.896 SV%) transitioning smoothly to league-average for veterans (>=15 starts).
   - Dynamically cancels the exact def_is_b2b goal coefficient learned by Unified Goal Ridge on sides while passing pure raw goalie delta to Totals.
   - Strictly causal injury GAR using team games missed (immune to Olympic/All-Star breaks) with 60/40 bake-in decay + unpenalized DTD watch drawer.
5. Bayesian No-Vig Market Prior & Betting Mechanics (project.py & forward_log.py):
   - Exact multiplicative de-vigging of two-way book lines with Bayesian log-odds shrinkage (w_mkt_side = 0.25, w_mkt_total = 0.45) to naturally eliminate phantom shelf traps and extreme EV inflation without arbitrary cutoffs.
   - True Expected ROI gating (push-discounted on integer lines) + Single-Best-Side rule (no correlated ML+PL double-bets on the same team).
   - Strict pre-tip closing-line freeze in forward_log.csv.
6. Dashboard & Reporting (signals.py & README.md):
   - iPhone portrait executive dashboard: Active Action Card (Risk->Win units), compact P&L table, 3-column Slate Board, Previous Slate Results, and collapsible drawers for Injuries/DTD, Tomorrow, Math, Validation/P&L curve, and System Health & Quant Audit.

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
