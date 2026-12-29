from __future__ import annotations

from pathlib import Path
from typing import List

import config

EXPORT_PATH = config.REPORTS_DIR / "CODEBASE_EXPORT.md"

# Complete list of all 23 repo source code & workflow files (data CSVs & .pkl binaries excluded)
SOURCE_FILES: List[Path] = [
    config.BASE_DIR / ".github" / "workflows" / "nhl_pipeline.yml",
    config.BASE_DIR / ".github" / "workflows" / "backtest_audit.yml",
    config.BASE_DIR / ".github" / "workflows" / "probe_props.yml",
    config.BASE_DIR / ".github" / "workflows" / "props_desk.yml",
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
    config.BASE_DIR / "backtest_audit.py",
    config.BASE_DIR / "probe_props.py",
    config.BASE_DIR / "props_desk.py",
    config.BASE_DIR / "bundle_code.py",
    config.BASE_DIR / "main.py",
]

MASTER_PROMPT_HEADER = """# 🏒 NHL QUANTITATIVE TRADING PIPELINE — MASTER CODEBASE DOSSIER

Act as an elite Sports Data Scientist, Quantitative Hedge Fund Risk Manager, and Senior Python Engineer. We run a fully automated, cloud-hosted machine learning pipeline trading NHL Moneyline, Puck Line (-1.5/+1.5), and Totals (5.5/6.5) across Kalshi and Polymarket US (100% free, keyless), with ESPN DraftKings retained as a silent benchmark/fallback — plus a separate paper-tracked Polymarket US Props sidecar (1+ PTS/AST/GOAL, Game OT, Team Totals).

=== STRICT MOBILE (IPHONE) & ENGINEERING RULES ===
1. I work entirely from my iPhone on GitHub Mobile Safari. Always provide 100% full, complete files as plain text in code blocks whenever editing code — never partial diffs or snippets.
2. Send 1 file per message (max 2 tiny files under ~18KB total).
3. GitHub Actions runs Python 3.11 on ubuntu-latest — NEVER put nested double quotes inside f-strings.
4. 100% free, unblocked, keyless cloud-safe data only: ESPN public NHL APIs + MoneyPuck public CSVs + DailyFaceoff (__NEXT_DATA__) + Kalshi (external-api.kalshi.com/trade-api/v2, Mar 2026 fixed-point *_dollars/*_fp fields) + Polymarket US (gateway.polymarket.us, polite User-Agent).

=== CURRENT ARCHITECTURE (v20 DUAL-VENUE EXCHANGE + PROPS SIDECAR) ===
- Main v20 Pipeline (nhl_pipeline.yml -> model.py CAL_VERSION=20, project.py, forward_log.py, signals.py):
  * Strictly causal within-season .shift(1) MoneyPuck xG/HD-xG/5v5 Corsi + Two-Pass SOS features (ARI->UTA lineage).
  * 2xN Unified Symmetric Team-Goal Ridge with unpenalized is_home (HOME_UNPEN_SCALE=10.0, pickle-safe dict bundle) + deduplicated ML Logistic + cal_decay=750.0.
  * Physical OT-Adjusted 11x11 Score-Grid Totals (single scalar tot_grid_scale; replaces NegBin/Platt).
  * Empirical per-market Bayesian shrinkage: W_MKT_ML=0.55, W_MKT_PL=0.85 (primary fav -1.5 / dog +1.5 only), W_MKT_TOTAL=0.90.
  * Keyless Kalshi + Polymarket US execution (YES tie-break, goalies_ready strictly "Confirmed", QUICK_OK vs LIMIT_ONLY fee-adjusted gating, strict PMUS prefixes aec-/asc-/tsc- + 20c cross-venue shield, Max Buy c, Single-Best-Side, 0.15x Kelly [0.25-1.50u, 1.75u game cap, 8.00u day cap], CHECK NEWS at >=10% EV).
  * Self-contained README.md (model_meta.json snapshot, pinned bounds, top weights, Closing-Line LogLoss, Optimal w* solver, CLV, recent v20 tickets, forward-log integrity, and per-game attribution).
- Standalone Sidecars (separate workflows, zero interference with v20):
  * backtest_audit.py (backtest_audit.yml -> reports/CALIBRATION_AUDIT.md, manual)
  * probe_props.py (probe_props.yml -> reports/PROP_LIQUIDITY_PROBE.md, manual)
  * props_desk.py (props_desk.yml -> reports/PROPS.md & data/props_log.csv, PAPER TRACK, un-shrunk logit_naive, edge_vs_mid >= +2.0pp, Sp <= 4c [OT <= 6c], Px >= 12c, 1/player, Top 10, 0.10x Kelly [2.50u cap], all-open close_mid CLV backfill, strict object/float64 dtypes).

Confirm you understand all rules and architecture, then await my next instruction.

================================================================================
"""


def export_codebase() -> None:
    """Concatenate all repo Python, YAML, and config files into reports/CODEBASE_EXPORT.md."""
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
    print(f"[bundle] Exported complete source codebase ({len(SOURCE_FILES)} listed) to {EXPORT_PATH} ({EXPORT_PATH.stat().st_size / 1024:.1f} KB).")


if __name__ == "__main__":
    export_codebase()
