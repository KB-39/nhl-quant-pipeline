from __future__ import annotations

from pathlib import Path
from typing import List

import config

EXPORT_PATH = config.REPORTS_DIR / "CODEBASE_EXPORT.md"

SOURCE_FILES: List[Path] = [
    config.BASE_DIR / ".github" / "workflows" / "nhl_pipeline.yml",
    config.BASE_DIR / "requirements.txt",
    config.BASE_DIR / ".gitignore",
    config.BASE_DIR / "config.py",
    config.BASE_DIR / "espn_client.py",
    config.BASE_DIR / "ingest.py",
    config.BASE_DIR / "moneypuck_client.py",
    config.BASE_DIR / "exchanges.py",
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

MASTER_PROMPT_HEADER = """# 🏒 NHL QUANTITATIVE TRADING PIPELINE — MASTER CODEBASE DOSSIER

Act as an elite Sports Data Scientist, Quantitative Hedge Fund Risk Manager, and Senior Python Engineer. We run a fully automated, cloud-hosted machine learning pipeline trading NHL Moneyline, Puck Line (-1.5/+1.5), and Totals (5.5/6.5) across Kalshi and Polymarket US (100% free, keyless), with ESPN DraftKings retained as a silent benchmark/fallback.

=== STRICT MOBILE (IPHONE) ENGINEERING RULES ===
1. I work entirely from my iPhone. Always provide full, complete files as plain text in code blocks whenever editing code — never partial diffs or snippets.
2. Guide me 1 file per message (max 2 small files under ~18KB total).
3. 100% free, unblocked, keyless cloud-safe data only: ESPN public NHL APIs + MoneyPuck public CSVs + DailyFaceoff (__NEXT_DATA__) + Kalshi (external-api.kalshi.com/trade-api/v2, Mar 2026 fixed-point dollar fields) + Polymarket US (gateway.polymarket.us).

=== CURRENT ARCHITECTURE (v19 DUAL-VENUE EXCHANGE EDITION) ===
- Model (model.py, CAL_VERSION = 19): Strictly causal within-season .shift(1) MoneyPuck xG/HD-xG/5v5 Corsi + Two-Pass SOS features; time-decayed Unified Symmetric Team-Goal Ridge (2xN) + deduplicated ML Logistic + Totals Ridge; coherent 11x11 Poisson grid + Negative Binomial Totals with faster scalar tot_mean_shift recency (scale=450).
- Goalies & Injuries (goalies.py, injuries.py): K=25 multi-season Bayesian pooling, smooth replacement-level rookie prior, dynamic learned def_is_b2b cancellation on sides, team-games-missed injury decay + unpenalized DTD watch.
- Execution & Risk (exchanges.py, project.py): Keyless Kalshi + Polymarket US live order-book shopping with exact quadratic Maker vs. Taker fee math (QUICK_OK vs LIMIT_ONLY), Max Buy c solver, tight-midpoint Bayesian priors (W_MKT_SIDE=0.50, W_MKT_TOTAL=0.55; DK fallback), Single-Best-Side rule, 0.15x capped Fractional Kelly (0.25u-1.50u, 1.75u game cap, 8.00u daily cap), outlier-EV CHECK NEWS flag (>=10%).
- Blotter & Self-Contained README (forward_log.py, signals.py): Exact net-of-fee exchange grading, frozen entry_* vs close CLV, data/odds_snapshots.csv & data/exchange_quotes.csv archives, live Optimal W_MKT LogLoss solver, Real-Money Readiness Gate, compact off-days, and a full self-contained Calibration & Audit Dossier inside README.md.

Confirm you understand all rules and architecture, then await my next instruction.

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
