# 🏒 NHL QUANTITATIVE TRADING PIPELINE — MASTER CODEBASE DOSSIER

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


================================================================================
FILE: .github/workflows/nhl_pipeline.yml
================================================================================

```yaml
name: NHL Quant Pipeline

on:
  push:
    branches:
      - main
      - master
  workflow_dispatch:
  schedule:
    - cron: '15 14 * * *'                       # 8:15 AM CT: overnight audit & morning slate
    - cron: '35 16,18,20,22,23,0,1,2,3 * * *'   # 10:35 AM–9:35 PM CT: matinees, pre-puck-drop confirmations & Pacific late slate

permissions:
  contents: write

concurrency:
  group: nhl-quant-pipeline-${{ github.ref }}
  cancel-in-progress: false

jobs:
  run-pipeline:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run NHL Quant Pipeline
        run: python main.py

      - name: Commit updated data, models, reports, and README
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          mkdir -p data models reports
          git add data/ models/ reports/ README.md
          if git diff --staged --quiet; then
            echo "No changes to commit."
          else
            git commit -m "chore(pipeline): update NHL projections & logs [skip ci]"
            if ! git push; then
              echo "Remote updated during run; syncing with origin and re-applying outputs..."
              mkdir -p /tmp/pipeline_out
              cp -r data models reports README.md /tmp/pipeline_out/
              git reset --hard HEAD~1
              git fetch origin "${{ github.ref_name }}"
              git reset --hard "origin/${{ github.ref_name }}"
              cp -r /tmp/pipeline_out/* ./
              rm -rf /tmp/pipeline_out
              git add data/ models/ reports/ README.md
              if ! git diff --staged --quiet; then
                git commit -m "chore(pipeline): update NHL projections & logs [skip ci]"
                git push
              fi
            fi
          fi
```


================================================================================
FILE: .github/workflows/backtest_audit.yml
================================================================================

```yaml
name: Backtest & Calibration Audit

on:
  workflow_dispatch:

permissions:
  contents: write

concurrency:
  group: nhl-backtest-audit-${{ github.ref }}
  cancel-in-progress: false

jobs:
  run-audit:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run Read-Only Calibration & Backtest Audit
        run: python backtest_audit.py

      - name: Commit Calibration Audit report only
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          mkdir -p reports
          git add reports/CALIBRATION_AUDIT.md
          if git diff --staged --quiet; then
            echo "No changes to CALIBRATION_AUDIT.md."
          else
            git commit -m "chore(audit): update calibration & backtest report [skip ci]"
            git push
          fi
```


================================================================================
FILE: .github/workflows/probe_props.yml
================================================================================

```yaml
name: Probe NHL Prop Liquidity

on:
  workflow_dispatch:

permissions:
  contents: write

concurrency:
  group: nhl-prop-probe-${{ github.ref }}
  cancel-in-progress: false

jobs:
  run-probe:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run Read-Only NHL Prop Liquidity Probe
        run: python probe_props.py

      - name: Commit Prop Liquidity Probe report only
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          mkdir -p reports
          git add reports/PROP_LIQUIDITY_PROBE.md
          if git diff --staged --quiet; then
            echo "No changes to PROP_LIQUIDITY_PROBE.md."
          else
            git commit -m "chore(probe): update NHL prop liquidity report [skip ci]"
            if ! git push; then
              cp reports/PROP_LIQUIDITY_PROBE.md /tmp/PROP_LIQUIDITY_PROBE.md
              git reset --hard HEAD~1
              git fetch origin "${{ github.ref_name }}"
              git reset --hard "origin/${{ github.ref_name }}"
              mkdir -p reports
              cp /tmp/PROP_LIQUIDITY_PROBE.md reports/PROP_LIQUIDITY_PROBE.md
              git add reports/PROP_LIQUIDITY_PROBE.md
              if ! git diff --staged --quiet; then
                git commit -m "chore(probe): update NHL prop liquidity report [skip ci]"
                git push
              fi
            fi
          fi
```


================================================================================
FILE: .github/workflows/props_desk.yml
================================================================================

```yaml
name: NHL Props Paper Desk

on:
  workflow_dispatch:
  schedule:
    - cron: '28 16,22,23,1 * * *'   # 10:28 AM, 4:28 PM, 5:28 PM & 7:28 PM CT (32-min buffer before 6/8 PM waves)

permissions:
  contents: write

concurrency:
  group: nhl-props-desk-${{ github.ref }}
  cancel-in-progress: false

jobs:
  run-props:
    runs-on: ubuntu-latest

    steps:
      - name: Checkout repository
        uses: actions/checkout@v4
        with:
          fetch-depth: 0

      - name: Set up Python 3.11
        uses: actions/setup-python@v5
        with:
          python-version: '3.11'
          cache: 'pip'

      - name: Install dependencies
        run: |
          python -m pip install --upgrade pip
          pip install -r requirements.txt

      - name: Run Live NHL Props Paper Desk (Polymarket US)
        run: python props_desk.py

      - name: Commit Props dashboard & paper log only
        run: |
          git config --local user.email "github-actions[bot]@users.noreply.github.com"
          git config --local user.name "github-actions[bot]"
          mkdir -p data reports
          git add reports/PROPS.md data/props_log.csv
          if git diff --staged --quiet; then
            echo "No changes to props outputs."
          else
            git commit -m "chore(props): update NHL props paper desk & log [skip ci]"
            if ! git push; then
              mkdir -p /tmp/props_out
              [ -f reports/PROPS.md ] && cp reports/PROPS.md /tmp/props_out/
              [ -f data/props_log.csv ] && cp data/props_log.csv /tmp/props_out/
              git reset --hard HEAD~1
              git fetch origin "${{ github.ref_name }}"
              git reset --hard "origin/${{ github.ref_name }}"
              mkdir -p data reports
              [ -f /tmp/props_out/PROPS.md ] && cp /tmp/props_out/PROPS.md reports/PROPS.md
              [ -f /tmp/props_out/props_log.csv ] && cp /tmp/props_out/props_log.csv data/props_log.csv
              git add reports/PROPS.md data/props_log.csv
              if ! git diff --staged --quiet; then
                git commit -m "chore(props): update NHL props paper desk & log [skip ci]"
                git push
              fi
            fi
          fi
```


================================================================================
FILE: requirements.txt
================================================================================

```text
requests>=2.31.0
urllib3>=2.0.0
pandas>=2.2.0
numpy>=1.26.0
scipy>=1.12.0
scikit-learn>=1.4.0
joblib>=1.3.0
tzdata>=2024.1
```


================================================================================
FILE: .gitignore
================================================================================

```text
# Byte-compiled / caches
__pycache__/
*.py[cod]
*$py.class
.pytest_cache/
.mypy_cache/
.ruff_cache/

# Virtual environments
.venv/
venv/
env/
ENV/

# Environment variables & secrets
.env
.env.*

# OS / mobile / editor artifacts
.DS_Store
Thumbs.db
*.swp
*.swo

# Temporary logs & scratch files
*.log
*.tmp
tmp/
```


================================================================================
FILE: config.py
================================================================================

```python
from pathlib import Path

# =============================================================================
# DIRECTORY & FILE PATHS
# =============================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
REPORTS_DIR = BASE_DIR / "reports"

GAMES_CSV = DATA_DIR / "nhl_games.csv"
PLAYER_LOGS_CSV = DATA_DIR / "player_gamelogs_2026.csv"
GOALIE_LOGS_CSV = DATA_DIR / "goalie_gamelogs.csv"
MONEYPUCK_GAMES_CSV = DATA_DIR / "moneypuck_games.csv"
MONEYPUCK_GOALIES_CSV = DATA_DIR / "moneypuck_goalies.csv"
ODDS_CACHE_CSV = DATA_DIR / "odds_cache.csv"
ODDS_SNAPSHOTS_CSV = DATA_DIR / "odds_snapshots.csv"
EXCHANGE_QUOTES_CSV = DATA_DIR / "exchange_quotes.csv"
FORWARD_LOG_CSV = DATA_DIR / "forward_log.csv"

MODEL_HOME_PKL = MODELS_DIR / "model_home.pkl"
MODEL_AWAY_PKL = MODELS_DIR / "model_away.pkl"
MODEL_TOTAL_PKL = MODELS_DIR / "model_total.pkl"
MODEL_META_JSON = MODELS_DIR / "model_meta.json"

SIGNALS_MD = REPORTS_DIR / "nhl_signals.md"
README_MD = BASE_DIR / "README.md"


def ensure_directories() -> None:
    """Ensure required project directories exist."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# =============================================================================
# TIMEZONES & SCHEDULE WINDOWS
# =============================================================================
TZ_ET = "America/New_York"
TZ_CT = "America/Chicago"

# Real historical NHL seasons (Regular Season + Stanley Cup Playoffs; preseason excluded)
SEASON_WINDOWS = {
    2024: ("2023-10-10", "2024-06-25"),  # 2023-24 NHL Season
    2025: ("2024-10-04", "2025-06-18"),  # 2024-25 NHL Season
    2026: ("2025-10-07", "2026-06-15"),  # 2025-26 NHL Season
    2027: ("2026-09-29", None),          # 2026-27 NHL Season (through current ET date)
}

CURRENT_SEASON = 2027
INGEST_REFRESH_LOOKBACK_DAYS = 3
REGIME_VERSION = "v20"

# =============================================================================
# PUBLIC DATA ENDPOINTS & HTTP SETTINGS (100% FREE, KEYLESS)
# =============================================================================
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
ESPN_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams"

MONEYPUCK_ALL_TEAMS_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
MONEYPUCK_GOALIES_URL_TMPL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
DAILYFACEOFF_GOALIES_URL = "https://www.dailyfaceoff.com/starting-goalies"

# Kalshi public keyless REST API (fixed-point dollar fields since Mar 12, 2026)
KALSHI_API_BASE = "https://external-api.kalshi.com/trade-api/v2"
KALSHI_SERIES_ML = "KXNHLGAME"
KALSHI_SERIES_SPREAD = "KXNHLSPREAD"
KALSHI_SERIES_TOTAL = "KXNHLTOTAL"
KALSHI_TAKER_COEF = 0.07         # 0.07 * P * (1 - P) per contract
KALSHI_ML_MAKER_COEF = 0.0175    # Max resting limit fee on KXNHLGAME
KALSHI_PROP_MAKER_COEF = 0.00    # Spreads & totals: $0 maker fee

# Polymarket US CFTC-regulated public keyless REST API (25 req/s)
PMUS_API_BASE = "https://gateway.polymarket.us"
PMUS_TAKER_COEF = 0.11           # Base Tier-1 (<$10k/mo) app Market order fallback
PMUS_MAKER_COEF = 0.00           # Single-game NHL resting Limit orders: $0 fee

# Ignore ultra-thin early exchange books (>8c wide) for midpoint prior & auto-betting
EXCHANGE_MAX_SPREAD_PRIOR = 0.08
EXCHANGE_MIN_PRICE = 0.02
EXCHANGE_MAX_PRICE = 0.98

MAX_WORKERS = 16
REQUEST_TIMEOUT = 15
REQUEST_RETRIES = 3

# =============================================================================
# CANONICAL TEAM NORMALIZATION (32 NHL FRANCHISES + 2023-24 ARI->UTA LINEAGE)
# =============================================================================
ESPN_TEAM_ID_TO_ABBR = {
    "1": "BOS",
    "2": "BUF",
    "3": "CGY",
    "4": "CHI",
    "5": "DET",
    "6": "EDM",
    "7": "CAR",
    "8": "LAK",
    "9": "DAL",
    "10": "MTL",
    "11": "NJD",
    "12": "NYI",
    "13": "NYR",
    "14": "OTT",
    "15": "PHI",
    "16": "PIT",
    "17": "COL",
    "18": "SJS",
    "19": "STL",
    "20": "TBL",
    "21": "TOR",
    "22": "VAN",
    "23": "WSH",
    "24": "ARI",
    "25": "ANA",
    "26": "FLA",
    "27": "NSH",
    "28": "WPG",
    "29": "CBJ",
    "30": "MIN",
    "37": "VGK",
    "124292": "SEA",
    "129764": "UTA",
}

TEAM_ABBR_ALIASES = {
    "LA": "LAK",
    "L.A": "LAK",
    "LAK": "LAK",
    "NJ": "NJD",
    "N.J": "NJD",
    "NJD": "NJD",
    "SJ": "SJS",
    "S.J": "SJS",
    "SJS": "SJS",
    "TB": "TBL",
    "T.B": "TBL",
    "TBL": "TBL",
    "UT": "UTA",
    "UTA": "UTA",
    "UTAH": "UTA",
    "ARI": "ARI",
    "PHX": "ARI",
    "VEG": "VGK",
    "VGK": "VGK",
    "WAS": "WSH",
    "WSH": "WSH",
    "MON": "MTL",
    "MTL": "MTL",
    "CLS": "CBJ",
    "CBJ": "CBJ",
    "NAS": "NSH",
    "NSH": "NSH",
    "CAL": "CGY",
    "CGY": "CGY",
    "WIN": "WPG",
    "WPG": "WPG",
}

CANONICAL_TEAMS = sorted(set(ESPN_TEAM_ID_TO_ABBR.values()) - {"ARI"})

TEAM_FULL_NAMES = {
    "ANA": "Anaheim Ducks",
    "BOS": "Boston Bruins",
    "BUF": "Buffalo Sabres",
    "CAR": "Carolina Hurricanes",
    "CBJ": "Columbus Blue Jackets",
    "CGY": "Calgary Flames",
    "CHI": "Chicago Blackhawks",
    "COL": "Colorado Avalanche",
    "DAL": "Dallas Stars",
    "DET": "Detroit Red Wings",
    "EDM": "Edmonton Oilers",
    "FLA": "Florida Panthers",
    "LAK": "Los Angeles Kings",
    "MIN": "Minnesota Wild",
    "MTL": "Montreal Canadiens",
    "NJD": "New Jersey Devils",
    "NSH": "Nashville Predators",
    "NYI": "New York Islanders",
    "NYR": "New York Rangers",
    "OTT": "Ottawa Senators",
    "PHI": "Philadelphia Flyers",
    "PIT": "Pittsburgh Penguins",
    "SEA": "Seattle Kraken",
    "SJS": "San Jose Sharks",
    "STL": "St. Louis Blues",
    "TBL": "Tampa Bay Lightning",
    "TOR": "Toronto Maple Leafs",
    "UTA": "Utah Mammoth",
    "VAN": "Vancouver Canucks",
    "VGK": "Vegas Golden Knights",
    "WPG": "Winnipeg Jets",
    "WSH": "Washington Capitals",
}

TEAM_NAME_TO_ABBR = {
    "arizona coyotes": "ARI",
    "utah hockey club": "UTA",
    "utah mammoth": "UTA",
    "utah": "UTA",
    "st louis blues": "STL",
    "st. louis blues": "STL",
    "st-louis-blues": "STL",
    "montreal canadiens": "MTL",
    "montréal canadiens": "MTL",
}
for _abbr, _full in TEAM_FULL_NAMES.items():
    TEAM_NAME_TO_ABBR[_full.lower()] = _abbr
    TEAM_NAME_TO_ABBR[_full.lower().replace(" ", "-")] = _abbr
    TEAM_NAME_TO_ABBR[_full.lower().replace(".", "").replace(" ", "-")] = _abbr
    TEAM_NAME_TO_ABBR[_full.lower().split()[-1]] = _abbr


def normalize_team(abbr=None, team_id=None, name=None) -> str:
    """Normalize an NHL team via ESPN team_id, abbreviation, or name."""
    if team_id is not None:
        tid = str(team_id).strip()
        if tid in ESPN_TEAM_ID_TO_ABBR:
            return ESPN_TEAM_ID_TO_ABBR[tid]
    if abbr is not None:
        raw = str(abbr).strip().upper()
        if raw in TEAM_ABBR_ALIASES:
            return TEAM_ABBR_ALIASES[raw]
        if raw in CANONICAL_TEAMS:
            return raw
    if name is not None:
        raw_n = str(name).strip().lower()
        if raw_n in TEAM_NAME_TO_ABBR:
            return TEAM_NAME_TO_ABBR[raw_n]
        for full_k, abbr_v in TEAM_NAME_TO_ABBR.items():
            if full_k in raw_n:
                return abbr_v
    return ""


# =============================================================================
# POISSON MODELING, EMPIRICAL v20 PER-MARKET SHRINKAGE & EV GATES
# =============================================================================
POISSON_MAX_GOALS = 10
LEAGUE_AVG_GOALS_PER_TEAM = 3.00
MIN_EXPECTED_GOALS = 1.40
MAX_EXPECTED_GOALS = 5.20
OT_SKILL_TILT = 0.25

# Odds parsing guard
MIN_AMERICAN_ODDS_ABS = 100

# Empirically optimal Bayesian No-Vig Market-Prior Log-Odds Shrinkage (v20)
# Verified on 1,618 clean 2026+2027 pre-game closing-odds games (Round-2 Audit)
W_MKT_ML = 0.55                  # Optimal ML blend (beats DK LL in both 2026 & 2027)
W_MKT_PL = 0.85                  # Optimal ±1.5 blend (eliminates high-variance PL bleed)
W_MKT_TOTAL = 0.90               # Respects w*=1.00 on totals; allows huge stale/goalie edges
W_MKT_SIDE = W_MKT_ML            # Backward-compatibility alias for diagnostics

# Post-Shrink True Expected ROI & Probability Edge Gates (fee-adjusted on exchanges)
TRUE_EV_ML_MIN = 0.030           # >= +3.0% fee-adjusted Expected ROI on Moneyline
PROB_EDGE_ML_MIN = 0.015         # >= +1.5% edge vs effective cost (incl. fee)
ML_MIN_WIN_PROB = 0.420          # >= 42.0% post-shrink win prob (variance guard vs longshots)

TRUE_EV_PL_MIN = 0.030           # >= +3.0% fee-adjusted Expected ROI on Puck Line
PROB_EDGE_PL_MIN = 0.015         # >= +1.5% edge vs effective cost

TRUE_EV_TOTAL_MIN = 0.030        # >= +3.0% fee-adjusted Expected ROI on Totals
PROB_EDGE_TOTAL_MIN = 0.015      # >= +1.5% edge vs effective cost

# Conviction tiers & execution alerts
STRONG_TRUE_EV_MIN = 0.040       # >= +4.0% EV
SWEET_SPOT_TRUE_EV_MIN = 0.060   # >= +6.0% EV
DIAMOND_TRUE_EV_MIN = 0.085      # >= +8.5% EV
OUTLIER_EV_ALERT_MIN = 0.100     # >= +10.0% EV triggers CHECK NEWS flag

# Watchlist Leans (display-only; never logged as official bets)
LEAN_TRUE_EV_MIN = 0.010
LEAN_PROB_EDGE_MIN = 0.005
LEAN_ML_MIN_WIN_PROB = 0.400

# Legacy aliases
EV_EDGE_ML_MIN = PROB_EDGE_ML_MIN
EV_EDGE_PL_MIN = PROB_EDGE_PL_MIN
EV_EDGE_TOTAL_MIN = PROB_EDGE_TOTAL_MIN
SWEET_SPOT_EV_MIN = SWEET_SPOT_TRUE_EV_MIN

# =============================================================================
# INSTITUTIONAL BANKROLL, FRACTIONAL KELLY & READINESS GATES
# =============================================================================
KELLY_FRACTION = 0.15            # 0.15x full Kelly (conservative under estimation noise)
KELLY_MIN_RISK_UNITS = 0.25      # Minimum actionable ticket size (1.00u = 1% bankroll)
KELLY_MAX_RISK_UNITS = 1.50      # Hard per-play risk ceiling
KELLY_STEP_UNITS = 0.05          # Clean mobile rounding increment
MAX_GAME_EXPOSURE_UNITS = 1.75   # Hard combined per-game risk cap (e.g., ML/PL + Total)
MAX_DAILY_EXPOSURE_UNITS = 8.00  # Daily slate portfolio heat cap (proportional scaling)
DISPLAY_BANKROLL_USD = 1000.0    # Reference bankroll for example contract counts

READINESS_TARGET_GAMES = 200     # Graded v20 games before sizing up / re-fitting W_MKT
READINESS_TARGET_CLV_BETS = 100  # Tracked entry-vs-close CLV tickets target

# =============================================================================
# INJURY & STARTING GOALIE ADJUSTMENT LIMITS
# =============================================================================
PLAYER_IMPACT_WINDOW = 15
GHOST_PLAYER_DAYS = 14
MIN_DISPLAY_INJURY_IMPACT = 0.10
MAX_TEAM_INJURY_GOAL_CAP = 0.50
MAX_GOALIE_MATCHUP_ADJ = 0.26
```


================================================================================
FILE: espn_client.py
================================================================================

```python
from __future__ import annotations

import math
import re
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

import config

ET_ZONE = ZoneInfo(config.TZ_ET)
CT_ZONE = ZoneInfo(config.TZ_CT)
UTC_ZONE = ZoneInfo("UTC")

_thread_local = threading.local()

PROVIDER_PRIORITY = {
    "espn bet": 1,
    "draftkings": 2,
    "fanduel": 3,
    "caesars": 4,
    "betmgm": 5,
    "consensus": 6,
    "teamrankings": 7,
}
BLOCKED_PROVIDERS = {"numberfire", "bpi", "fpi", "espn analytics"}

ODDS_FIELDS = (
    "odds_provider",
    "home_ml",
    "away_ml",
    "home_spread",
    "away_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
)


def get_session() -> requests.Session:
    """Return a thread-local pooled requests.Session without spoofed browser UA."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        session.headers.update({"Accept": "application/json"})
        retry = Retry(
            total=config.REQUEST_RETRIES,
            backoff_factor=0.5,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET"],
            raise_on_status=False,
        )
        adapter = HTTPAdapter(
            pool_connections=config.MAX_WORKERS,
            pool_maxsize=config.MAX_WORKERS,
            max_retries=retry,
        )
        session.mount("https://", adapter)
        session.mount("http://", adapter)
        _thread_local.session = session
    return session


def fetch_json(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    """Perform a GET request and return parsed JSON dict, or None on error."""
    session = get_session()
    try:
        resp = session.get(url, params=params, timeout=config.REQUEST_TIMEOUT)
        if resp.status_code != 200:
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def fetch_scoreboard_date(date_yyyymmdd: str) -> Optional[Dict[str, Any]]:
    """Fetch ESPN NHL scoreboard for a specific ET date (YYYYMMDD)."""
    return fetch_json(
        config.ESPN_SCOREBOARD_URL,
        params={"dates": date_yyyymmdd, "limit": 100},
    )


def fetch_summary(event_id: str) -> Optional[Dict[str, Any]]:
    """Fetch ESPN NHL game summary (boxscore, pickcenter, injuries, probables) by event ID."""
    return fetch_json(
        config.ESPN_SUMMARY_URL,
        params={"event": str(event_id)},
    )


def fetch_summaries_parallel(
    event_ids: List[str], max_workers: int = config.MAX_WORKERS
) -> Dict[str, Dict[str, Any]]:
    """Fetch multiple ESPN NHL game summaries concurrently."""
    unique_ids = [str(eid) for eid in dict.fromkeys(event_ids) if str(eid).strip()]
    results: Dict[str, Dict[str, Any]] = {}
    if not unique_ids:
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(fetch_summary, eid): eid for eid in unique_ids}
        for future in as_completed(future_map):
            eid = future_map[future]
            try:
                payload = future.result()
                if payload:
                    results[eid] = payload
            except Exception:
                continue
    return results


def fetch_scoreboards_parallel(
    dates_yyyymmdd: List[str], max_workers: int = config.MAX_WORKERS
) -> Dict[str, Dict[str, Any]]:
    """Fetch multiple ESPN NHL daily scoreboards concurrently."""
    unique_dates = list(dict.fromkeys(dates_yyyymmdd))
    results: Dict[str, Dict[str, Any]] = {}
    if not unique_dates:
        return results

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_map = {executor.submit(fetch_scoreboard_date, d): d for d in unique_dates}
        for future in as_completed(future_map):
            d = future_map[future]
            try:
                payload = future.result()
                if payload:
                    results[d] = payload
            except Exception:
                continue
    return results


# =============================================================================
# SAFE TYPE PARSING & AMERICAN ODDS GUARDS
# =============================================================================
def _is_missing(val: Any) -> bool:
    if val is None:
        return True
    if isinstance(val, bool):
        return False
    if isinstance(val, float) and math.isnan(val):
        return True
    try:
        if pd.isna(val):
            return True
    except Exception:
        pass
    s = str(val).strip().lower()
    return s in {"", "nan", "<na>", "none", "null", "n/a", "-", "--"}


def clean_str(val: Any) -> str:
    if _is_missing(val):
        return ""
    return str(val).strip()


def normalize_provider_name(name: Any) -> str:
    raw = clean_str(name)
    if not raw:
        return ""
    low = raw.lower()
    if "draft kings" in low or "draftkings" in low:
        return "DraftKings"
    if "espn bet" in low:
        return "ESPN Bet"
    if "fanduel" in low or "fan duel" in low:
        return "FanDuel"
    return raw


def safe_float(val: Any) -> Optional[float]:
    if _is_missing(val) or isinstance(val, bool):
        return None
    try:
        num = float(str(val).strip())
        return num if math.isfinite(num) else None
    except Exception:
        return None


def safe_int(val: Any) -> Optional[int]:
    num = safe_float(val)
    return int(round(num)) if num is not None else None


def parse_american_odds(val: Any) -> Optional[int]:
    """
    Validate and parse American odds strictly requiring abs(val) >= 100.
    Prevents ESPN percentage trend splits (e.g., 49.07%) or spreads (-1.5)
    from ever being mistaken for American betting odds.
    """
    if _is_missing(val) or isinstance(val, bool):
        return None
    raw = str(val).strip().upper()
    if raw in {"EVEN", "EV", "PK", "PICK"}:
        return 100

    cleaned = raw.replace("+", "")
    num = safe_float(cleaned)
    if num is None:
        return None
    if abs(num - round(num)) > 1e-6:
        return None

    odds_int = int(round(num))
    if abs(odds_int) < config.MIN_AMERICAN_ODDS_ABS or abs(odds_int) > 10000:
        return None
    return odds_int


def parse_line_number(val: Any) -> Optional[float]:
    if _is_missing(val) or isinstance(val, bool):
        return None
    raw = str(val).strip().lower()
    if raw[0] in {"o", "u"} and len(raw) > 1:
        raw = raw[1:].strip()
    if raw in {"pk", "pick", "even"}:
        return 0.0
    return safe_float(raw)


def parse_toi_minutes(val: Any) -> float:
    if _is_missing(val):
        return 0.0
    s = str(val).strip()
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                return round(int(parts[0]) + int(parts[1]) / 60.0, 3)
            if len(parts) == 3:
                return round(int(parts[0]) * 60.0 + int(parts[1]) + int(parts[2]) / 60.0, 3)
        except Exception:
            return 0.0
    num = safe_float(s)
    if num is None or num <= 0:
        return 0.0
    return round(num / 60.0, 3)


# =============================================================================
# PROBABLE / CONFIRMED GOALIE EXTRACTION
# =============================================================================
def extract_probable_goalie(competitor: Optional[Dict[str, Any]]) -> Tuple[str, str, str]:
    """
    Extract (goalie_id, goalie_name, status_label) from ESPN competitor['probables'].
    Safely handles dict or string subfields; guards against 'unconfirmed' substring bug.
    """
    if not isinstance(competitor, dict):
        return ("", "", "")
    probables = competitor.get("probables") or []
    if not isinstance(probables, list) or not probables:
        return ("", "", "")

    for p in probables:
        if not isinstance(p, dict):
            continue
        raw_ath = p.get("athlete")
        ath = raw_ath if isinstance(raw_ath, dict) else {}

        name = str(
            ath.get("displayName")
            or ath.get("fullName")
            or ath.get("shortName")
            or p.get("displayName")
            or p.get("shortName")
            or ""
        ).strip()
        if not name or name.lower() in {"probablegoalie", "starting goalie", "goalie", "tbd"}:
            continue

        gid = str(ath.get("id") or p.get("playerId") or "").strip()

        raw_pos = ath.get("position") if ath.get("position") is not None else p.get("position")
        if isinstance(raw_pos, dict):
            pos_abbr = str(raw_pos.get("abbreviation") or raw_pos.get("name") or "").strip().upper()
        elif isinstance(raw_pos, str):
            pos_abbr = raw_pos.strip().upper()
        else:
            pos_abbr = ""
        if pos_abbr and pos_abbr not in {"G", "GOALIE"}:
            continue

        st_raw = p.get("status")
        st_text = ""
        if isinstance(st_raw, dict):
            raw_st_type = st_raw.get("type")
            st_type = raw_st_type if isinstance(raw_st_type, dict) else {}
            st_text = str(
                st_type.get("description")
                or st_type.get("name")
                or st_raw.get("name")
                or st_raw.get("abbreviation")
                or ""
            ).strip()
        elif isinstance(st_raw, str):
            st_text = st_raw.strip()

        st_low = st_text.lower()
        if (
            ("unconfirm" not in st_low)
            and ("not confirm" not in st_low)
            and ("confirm" in st_low or "starter" in st_low)
        ):
            status_lbl = "Confirmed"
        elif "likely" in st_low or "expect" in st_low:
            status_lbl = "Likely"
        else:
            status_lbl = "Probable"
        return (gid, name, status_lbl)

    return ("", "", "")


# =============================================================================
# ODDS EXTRACTION & STICKY ODDS CACHE (ATOMIC + TEAM-IDENTITY SAFE)
# =============================================================================
def _extract_nested_odds_val(node: Any, *keys: str) -> Any:
    cur = node
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _provider_rank(odd_entry: Dict[str, Any]) -> Tuple[int, str]:
    provider = odd_entry.get("provider") or {}
    name = str(provider.get("name") or "").strip() if isinstance(provider, dict) else ""
    lower = name.lower()
    if lower in BLOCKED_PROVIDERS:
        return (999, name)
    for key, rank in PROVIDER_PRIORITY.items():
        if key in lower:
            return (rank, name)
    return (100, name)


def _extract_odds_from_entry(
    odd: Dict[str, Any], home_abbr: str, away_abbr: str
) -> Dict[str, Any]:
    if not isinstance(odd, dict):
        return {}

    home_obj = odd.get("homeTeamOdds") if isinstance(odd.get("homeTeamOdds"), dict) else {}
    away_obj = odd.get("awayTeamOdds") if isinstance(odd.get("awayTeamOdds"), dict) else {}

    home_ml_candidates = [
        home_obj.get("moneyLine"),
        _extract_nested_odds_val(home_obj, "current", "moneyLine", "american"),
        _extract_nested_odds_val(odd, "moneyline", "home", "close", "odds"),
        _extract_nested_odds_val(odd, "moneyline", "home", "open", "odds"),
        _extract_nested_odds_val(odd, "moneyline", "home", "odds"),
    ]
    away_ml_candidates = [
        away_obj.get("moneyLine"),
        _extract_nested_odds_val(away_obj, "current", "moneyLine", "american"),
        _extract_nested_odds_val(odd, "moneyline", "away", "close", "odds"),
        _extract_nested_odds_val(odd, "moneyline", "away", "open", "odds"),
        _extract_nested_odds_val(odd, "moneyline", "away", "odds"),
    ]
    home_ml = next(
        (parse_american_odds(c) for c in home_ml_candidates if parse_american_odds(c) is not None),
        None,
    )
    away_ml = next(
        (parse_american_odds(c) for c in away_ml_candidates if parse_american_odds(c) is not None),
        None,
    )

    home_spread_candidates = [
        _extract_nested_odds_val(home_obj, "current", "pointSpread", "american"),
        _extract_nested_odds_val(home_obj, "current", "pointSpread", "alternateDisplayValue"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "close", "line"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "open", "line"),
    ]
    away_spread_candidates = [
        _extract_nested_odds_val(away_obj, "current", "pointSpread", "american"),
        _extract_nested_odds_val(away_obj, "current", "pointSpread", "alternateDisplayValue"),
        _extract_nested_odds_val(odd, "pointSpread", "away", "close", "line"),
        _extract_nested_odds_val(odd, "pointSpread", "away", "open", "line"),
    ]

    home_spread = None
    for cand in home_spread_candidates:
        val = parse_line_number(cand)
        if val is not None and 0.5 <= abs(val) <= 4.5:
            home_spread = round(val, 2)
            break

    away_spread = None
    for cand in away_spread_candidates:
        val = parse_line_number(cand)
        if val is not None and 0.5 <= abs(val) <= 4.5:
            away_spread = round(val, 2)
            break

    if home_spread is None and away_spread is None:
        raw_sp = parse_line_number(odd.get("spread"))
        if raw_sp is not None and 0.5 <= abs(raw_sp) <= 4.5:
            if home_obj.get("favorite") is True and away_obj.get("favorite") is not True:
                home_spread = round(-abs(raw_sp), 2)
                away_spread = round(abs(raw_sp), 2)
            elif away_obj.get("favorite") is True and home_obj.get("favorite") is not True:
                home_spread = round(abs(raw_sp), 2)
                away_spread = round(-abs(raw_sp), 2)
            else:
                home_spread = round(raw_sp, 2)
                away_spread = round(-raw_sp, 2)

    details = str(odd.get("details") or "").strip().upper()
    if details:
        m = re.match(r"^([A-Z]{2,4})\s+([+-]?\d+(?:\.\d+)?)$", details)
        if m:
            det_team = config.normalize_team(abbr=m.group(1))
            det_val = parse_line_number(m.group(2))
            if det_val is not None and 0.5 <= abs(det_val) <= 4.5:
                if det_team == home_abbr:
                    home_spread = round(det_val, 2)
                    away_spread = round(-det_val, 2)
                elif det_team == away_abbr:
                    away_spread = round(det_val, 2)
                    home_spread = round(-det_val, 2)

    if home_spread is not None and away_spread is None:
        away_spread = round(-home_spread, 2)
    elif away_spread is not None and home_spread is None:
        home_spread = round(-away_spread, 2)

    home_sp_odds_candidates = [
        home_obj.get("spreadOdds"),
        _extract_nested_odds_val(home_obj, "current", "spread", "american"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "close", "odds"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "open", "odds"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "odds"),
    ]
    away_sp_odds_candidates = [
        away_obj.get("spreadOdds"),
        _extract_nested_odds_val(away_obj, "current", "spread", "american"),
        _extract_nested_odds_val(odd, "pointSpread", "away", "close", "odds"),
        _extract_nested_odds_val(odd, "pointSpread", "away", "open", "odds"),
        _extract_nested_odds_val(odd, "pointSpread", "away", "odds"),
    ]
    home_spread_odds = next(
        (parse_american_odds(c) for c in home_sp_odds_candidates if parse_american_odds(c) is not None),
        None,
    )
    away_spread_odds = next(
        (parse_american_odds(c) for c in away_sp_odds_candidates if parse_american_odds(c) is not None),
        None,
    )

    total_candidates = [
        odd.get("overUnder"),
        _extract_nested_odds_val(odd, "total", "over", "close", "line"),
        _extract_nested_odds_val(odd, "total", "over", "open", "line"),
        _extract_nested_odds_val(odd, "current", "total", "alternateDisplayValue"),
        _extract_nested_odds_val(odd, "current", "total", "american"),
    ]
    total_line = None
    for cand in total_candidates:
        val = parse_line_number(cand)
        if val is not None and 3.5 <= val <= 10.5:
            total_line = round(val, 2)
            break

    over_odds_candidates = [
        odd.get("overOdds"),
        _extract_nested_odds_val(odd, "current", "over", "american"),
        _extract_nested_odds_val(odd, "total", "over", "close", "odds"),
        _extract_nested_odds_val(odd, "total", "over", "open", "odds"),
        _extract_nested_odds_val(odd, "total", "over", "odds"),
    ]
    under_odds_candidates = [
        odd.get("underOdds"),
        _extract_nested_odds_val(odd, "current", "under", "american"),
        _extract_nested_odds_val(odd, "total", "under", "close", "odds"),
        _extract_nested_odds_val(odd, "total", "under", "open", "odds"),
        _extract_nested_odds_val(odd, "total", "under", "odds"),
    ]
    over_odds = next(
        (parse_american_odds(c) for c in over_odds_candidates if parse_american_odds(c) is not None),
        None,
    )
    under_odds = next(
        (parse_american_odds(c) for c in under_odds_candidates if parse_american_odds(c) is not None),
        None,
    )

    prov_obj = odd.get("provider")
    provider_name = normalize_provider_name(prov_obj.get("name")) if isinstance(prov_obj, dict) else ""
    return {
        "odds_provider": provider_name,
        "home_ml": home_ml,
        "away_ml": away_ml,
        "home_spread": home_spread,
        "away_spread": away_spread,
        "home_spread_odds": home_spread_odds,
        "away_spread_odds": away_spread_odds,
        "total_line": total_line,
        "over_odds": over_odds,
        "under_odds": under_odds,
    }


def _same_num(a: Any, b: Any) -> bool:
    fa = safe_float(a)
    fb = safe_float(b)
    if fa is None or fb is None:
        return False
    return abs(fa - fb) < 1e-6


def extract_best_odds(
    odds_list: Optional[List[Dict[str, Any]]],
    home_abbr: str,
    away_abbr: str,
) -> Dict[str, Any]:
    """
    Select best available provider odds atomically per market so Spread lines/juice
    and Total lines/juice are never mixed across providers with different numbers.
    """
    merged: Dict[str, Any] = {
        "odds_provider": "",
        "home_ml": None,
        "away_ml": None,
        "home_spread": None,
        "away_spread": None,
        "home_spread_odds": None,
        "away_spread_odds": None,
        "total_line": None,
        "over_odds": None,
        "under_odds": None,
    }
    if not isinstance(odds_list, list) or not odds_list:
        return merged

    ranked = sorted(
        [o for o in odds_list if isinstance(o, dict)],
        key=lambda x: _provider_rank(x)[0],
    )
    parsed_entries: List[Dict[str, Any]] = []
    for entry in ranked:
        rank, _ = _provider_rank(entry)
        if rank >= 999:
            continue
        parsed = _extract_odds_from_entry(entry, home_abbr, away_abbr)
        if parsed:
            parsed_entries.append(parsed)

    if not parsed_entries:
        return merged

    # 1. Moneyline (prefer highest-priority provider with BOTH sides)
    ml_complete = [
        p for p in parsed_entries if p.get("home_ml") is not None and p.get("away_ml") is not None
    ]
    if ml_complete:
        p0 = ml_complete[0]
        merged["home_ml"] = p0["home_ml"]
        merged["away_ml"] = p0["away_ml"]
        if not merged["odds_provider"] and p0.get("odds_provider"):
            merged["odds_provider"] = p0["odds_provider"]
    else:
        for p in parsed_entries:
            if merged["home_ml"] is None and p.get("home_ml") is not None:
                merged["home_ml"] = p["home_ml"]
            if merged["away_ml"] is None and p.get("away_ml") is not None:
                merged["away_ml"] = p["away_ml"]
            if not merged["odds_provider"] and p.get("odds_provider") and (
                p.get("home_ml") is not None or p.get("away_ml") is not None
            ):
                merged["odds_provider"] = p["odds_provider"]

    # 2. Puck Line Spread (atomic per home_spread line)
    sp_complete = [
        p
        for p in parsed_entries
        if p.get("home_spread") is not None
        and p.get("home_spread_odds") is not None
        and p.get("away_spread_odds") is not None
    ]
    sp_base_pool = sp_complete if sp_complete else [
        p for p in parsed_entries if p.get("home_spread") is not None
    ]
    if sp_base_pool:
        p0 = sp_base_pool[0]
        merged["home_spread"] = p0["home_spread"]
        merged["away_spread"] = p0["away_spread"]
        merged["home_spread_odds"] = p0["home_spread_odds"]
        merged["away_spread_odds"] = p0["away_spread_odds"]
        if not merged["odds_provider"] and p0.get("odds_provider"):
            merged["odds_provider"] = p0["odds_provider"]

        for p in parsed_entries:
            if not _same_num(p.get("home_spread"), merged["home_spread"]):
                continue
            if merged["home_spread_odds"] is None and p.get("home_spread_odds") is not None:
                merged["home_spread_odds"] = p["home_spread_odds"]
            if merged["away_spread_odds"] is None and p.get("away_spread_odds") is not None:
                merged["away_spread_odds"] = p["away_spread_odds"]

    # 3. Game Total (atomic per total_line)
    tot_complete = [
        p
        for p in parsed_entries
        if p.get("total_line") is not None
        and p.get("over_odds") is not None
        and p.get("under_odds") is not None
    ]
    tot_base_pool = tot_complete if tot_complete else [
        p for p in parsed_entries if p.get("total_line") is not None
    ]
    if tot_base_pool:
        p0 = tot_base_pool[0]
        merged["total_line"] = p0["total_line"]
        merged["over_odds"] = p0["over_odds"]
        merged["under_odds"] = p0["under_odds"]
        if not merged["odds_provider"] and p0.get("odds_provider"):
            merged["odds_provider"] = p0["odds_provider"]

        for p in parsed_entries:
            if not _same_num(p.get("total_line"), merged["total_line"]):
                continue
            if merged["over_odds"] is None and p.get("over_odds") is not None:
                merged["over_odds"] = p["over_odds"]
            if merged["under_odds"] is None and p.get("under_odds") is not None:
                merged["under_odds"] = p["under_odds"]

    return merged


def _sanitize_odds_dict(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    src = raw or {}
    h_sp = safe_float(src.get("home_spread"))
    a_sp = safe_float(src.get("away_spread"))
    if h_sp is not None and a_sp is None:
        a_sp = round(-h_sp, 2)
    elif a_sp is not None and h_sp is None:
        h_sp = round(-a_sp, 2)

    return {
        "home_team": clean_str(src.get("home_team")),
        "away_team": clean_str(src.get("away_team")),
        "odds_provider": normalize_provider_name(src.get("odds_provider")),
        "home_ml": parse_american_odds(src.get("home_ml")),
        "away_ml": parse_american_odds(src.get("away_ml")),
        "home_spread": h_sp,
        "away_spread": a_sp,
        "home_spread_odds": parse_american_odds(src.get("home_spread_odds")),
        "away_spread_odds": parse_american_odds(src.get("away_spread_odds")),
        "total_line": safe_float(src.get("total_line")),
        "over_odds": parse_american_odds(src.get("over_odds")),
        "under_odds": parse_american_odds(src.get("under_odds")),
    }


def _flip_odds_sides(odds: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(odds)
    out["home_team"], out["away_team"] = out.get("away_team", ""), out.get("home_team", "")
    out["home_ml"], out["away_ml"] = out.get("away_ml"), out.get("home_ml")
    out["home_spread"], out["away_spread"] = out.get("away_spread"), out.get("home_spread")
    out["home_spread_odds"], out["away_spread_odds"] = (
        out.get("away_spread_odds"),
        out.get("home_spread_odds"),
    )
    return out


def merge_odds_dicts(primary: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    """
    Merge two odds dictionaries atomically per market so missing juice from
    `fallback` is only borrowed when `fallback` quotes the identical line.
    """
    out = _sanitize_odds_dict(primary)
    fb = _sanitize_odds_dict(fallback)

    if not out["home_team"] and fb["home_team"]:
        out["home_team"] = fb["home_team"]
    if not out["away_team"] and fb["away_team"]:
        out["away_team"] = fb["away_team"]
    if not out["odds_provider"] and fb["odds_provider"]:
        out["odds_provider"] = fb["odds_provider"]

    if out["home_ml"] is None and out["away_ml"] is None:
        out["home_ml"] = fb["home_ml"]
        out["away_ml"] = fb["away_ml"]
    else:
        if out["home_ml"] is None and fb["home_ml"] is not None:
            out["home_ml"] = fb["home_ml"]
        if out["away_ml"] is None and fb["away_ml"] is not None:
            out["away_ml"] = fb["away_ml"]

    if out["home_spread"] is None:
        if fb["home_spread"] is not None:
            out["home_spread"] = fb["home_spread"]
            out["away_spread"] = fb["away_spread"]
            out["home_spread_odds"] = fb["home_spread_odds"]
            out["away_spread_odds"] = fb["away_spread_odds"]
    elif _same_num(out["home_spread"], fb["home_spread"]):
        if out["home_spread_odds"] is None and fb["home_spread_odds"] is not None:
            out["home_spread_odds"] = fb["home_spread_odds"]
        if out["away_spread_odds"] is None and fb["away_spread_odds"] is not None:
            out["away_spread_odds"] = fb["away_spread_odds"]

    if out["total_line"] is None:
        if fb["total_line"] is not None:
            out["total_line"] = fb["total_line"]
            out["over_odds"] = fb["over_odds"]
            out["under_odds"] = fb["under_odds"]
    elif _same_num(out["total_line"], fb["total_line"]):
        if out["over_odds"] is None and fb["over_odds"] is not None:
            out["over_odds"] = fb["over_odds"]
        if out["under_odds"] is None and fb["under_odds"] is not None:
            out["under_odds"] = fb["under_odds"]

    return out


def odds_incomplete(odds: Dict[str, Any]) -> bool:
    """Check if any core line or juice field is missing (NaN-safe)."""
    required = (
        "home_ml",
        "away_ml",
        "home_spread",
        "home_spread_odds",
        "away_spread_odds",
        "total_line",
        "over_odds",
        "under_odds",
    )
    return any(_is_missing((odds or {}).get(k)) for k in required)


def load_odds_cache() -> Dict[str, Dict[str, Any]]:
    if not config.ODDS_CACHE_CSV.exists():
        return {}
    try:
        df = pd.read_csv(config.ODDS_CACHE_CSV, dtype={"game_id": str})
    except Exception:
        return {}
    if df.empty:
        return {}
    cache: Dict[str, Dict[str, Any]] = {}
    for _, row in df.iterrows():
        gid = clean_str(row.get("game_id"))
        if not gid:
            continue
        cache[gid] = _sanitize_odds_dict(row.to_dict())
    return cache


def _strip_team_keys(odds: Dict[str, Any]) -> Dict[str, Any]:
    return {k: odds.get(k) for k in ODDS_FIELDS}


def update_odds_cache(
    cache: Dict[str, Dict[str, Any]],
    game_id: str,
    game_state: str,
    fresh_odds: Dict[str, Any],
    home_team: str = "",
    away_team: str = "",
) -> Dict[str, Any]:
    """
    Maintain sticky pre-game closing lines with neutral-site swap protection:
      - Auto-flips cached home/away odds if ESPN reversed home/away designation.
      - pre: fresh_odds overrides cached atomically and persists to odds_cache.
      - in: strictly returns aligned cached pre-game lines (never writes live odds).
      - post: returns aligned cached if present; backfills missing historical closing odds.
    """
    gid = str(game_id)
    state = str(game_state or "pre").lower()
    h_t = clean_str(home_team) or clean_str((fresh_odds or {}).get("home_team"))
    a_t = clean_str(away_team) or clean_str((fresh_odds or {}).get("away_team"))

    cached_raw = cache.get(gid, {})
    cached = _sanitize_odds_dict(cached_raw) if cached_raw else {}

    if (
        cached
        and h_t
        and a_t
        and cached.get("home_team") == a_t
        and cached.get("away_team") == h_t
    ):
        cached = _flip_odds_sides(cached)

    if state == "pre":
        combined = merge_odds_dicts(fresh_odds, cached)
        if h_t:
            combined["home_team"] = h_t
        if a_t:
            combined["away_team"] = a_t
        if any(
            combined.get(k) is not None
            for k in ("home_ml", "away_ml", "home_spread", "total_line")
        ):
            cache[gid] = combined
        return _strip_team_keys(combined)

    if state == "in":
        return _strip_team_keys(cached) if cached else _strip_team_keys(_sanitize_odds_dict({}))

    # state == "post"
    combined = merge_odds_dicts(cached, fresh_odds)
    if h_t:
        combined["home_team"] = h_t
    if a_t:
        combined["away_team"] = a_t
    if any(
        combined.get(k) is not None
        for k in ("home_ml", "away_ml", "home_spread", "total_line")
    ):
        cache[gid] = combined
    return _strip_team_keys(combined)


def save_odds_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    config.ensure_directories()
    if not cache:
        return
    rows = []
    for gid, rec in sorted(cache.items()):
        row = {"game_id": gid}
        row.update(rec)
        rows.append(row)
    pd.DataFrame(rows).to_csv(config.ODDS_CACHE_CSV, index=False)


# =============================================================================
# SCOREBOARD & SUMMARY PARSERS
# =============================================================================
def utc_iso_to_et_date(iso_str: str) -> str:
    if not iso_str:
        return ""
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_ZONE)
        return dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")
    except Exception:
        return ""


def utc_iso_to_ct_display(iso_str: str) -> str:
    if not iso_str:
        return "TBD CT"
    try:
        dt = datetime.fromisoformat(iso_str.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=UTC_ZONE)
        ct = dt.astimezone(CT_ZONE)
        return ct.strftime("%I:%M %p CT").lstrip("0")
    except Exception:
        return "TBD CT"


def parse_scoreboard_event(event: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    if not isinstance(event, dict):
        return None

    season_obj = event.get("season") or {}
    season_year = safe_int(season_obj.get("year"))
    season_type = safe_int(season_obj.get("type"))
    if season_type not in (2, 3):
        return None

    competitions = event.get("competitions") or []
    if not competitions or not isinstance(competitions[0], dict):
        return None
    comp = competitions[0]

    competitors = comp.get("competitors") or []
    home_comp = None
    away_comp = None
    for c in competitors:
        if not isinstance(c, dict):
            continue
        ha = str(c.get("homeAway") or "").lower()
        if ha == "home":
            home_comp = c
        elif ha == "away":
            away_comp = c

    if not home_comp or not away_comp:
        return None

    home_team_obj = home_comp.get("team") or {}
    away_team_obj = away_comp.get("team") or {}
    home_id = str(home_team_obj.get("id") or "")
    away_id = str(away_team_obj.get("id") or "")
    home_abbr = config.normalize_team(abbr=home_team_obj.get("abbreviation"), team_id=home_id)
    away_abbr = config.normalize_team(abbr=away_team_obj.get("abbreviation"), team_id=away_id)

    if not home_abbr or not away_abbr or home_abbr == away_abbr:
        return None

    h_prob_id, h_prob_name, h_prob_st = extract_probable_goalie(home_comp)
    a_prob_id, a_prob_name, a_prob_st = extract_probable_goalie(away_comp)

    status_obj = comp.get("status") or event.get("status") or {}
    status_type = status_obj.get("type") or {}
    game_state = str(status_type.get("state") or "pre").lower()
    status_desc = str(status_type.get("description") or "")
    short_detail = str(status_type.get("shortDetail") or "")
    detail = str(status_type.get("detail") or "")
    period = safe_int(status_obj.get("period")) or 0

    iso_date = str(comp.get("date") or event.get("date") or "")
    game_date_et = utc_iso_to_et_date(iso_date)
    commence_ct = utc_iso_to_ct_display(iso_date)

    home_score = safe_int(home_comp.get("score")) if game_state == "post" else None
    away_score = safe_int(away_comp.get("score")) if game_state == "post" else None

    status_text = f"{status_desc} {short_detail} {detail}".upper()
    is_so = 1 if (
        game_state == "post"
        and (re.search(r"\bSO\b", status_text) or "SHOOTOUT" in status_text or "/SO" in status_text)
    ) else 0
    is_ot = 1 if (
        game_state == "post"
        and is_so == 0
        and (
            re.search(r"\b\d*OT\b", status_text)
            or "/OT" in status_text
            or "OVERTIME" in status_text
            or period >= 4
        )
    ) else 0
    is_ot_so = 1 if (is_ot == 1 or is_so == 1) else 0

    home_reg_goals = None
    away_reg_goals = None
    if game_state == "post" and home_score is not None and away_score is not None:
        h_ls = home_comp.get("linescores") or []
        a_ls = away_comp.get("linescores") or []
        h_p13 = [safe_int(x.get("value")) for x in h_ls if isinstance(x, dict) and safe_int(x.get("period")) in (1, 2, 3)]
        a_p13 = [safe_int(x.get("value")) for x in a_ls if isinstance(x, dict) and safe_int(x.get("period")) in (1, 2, 3)]
        if len(h_p13) == 3 and len(a_p13) == 3 and all(v is not None for v in h_p13 + a_p13):
            home_reg_goals = sum(h_p13)  # type: ignore[arg-type]
            away_reg_goals = sum(a_p13)  # type: ignore[arg-type]
        elif is_ot_so == 1:
            tie_score = min(home_score, away_score)
            home_reg_goals = tie_score
            away_reg_goals = tie_score
        else:
            home_reg_goals = home_score
            away_reg_goals = away_score

    home_real_goals = None
    away_real_goals = None
    if game_state == "post" and home_score is not None and away_score is not None:
        if is_so == 1:
            tie_score = min(home_score, away_score)
            home_real_goals = tie_score
            away_real_goals = tie_score
        else:
            home_real_goals = home_score
            away_real_goals = away_score

    home_winner = None
    if game_state == "post" and home_score is not None and away_score is not None:
        if home_comp.get("winner") is True:
            home_winner = 1
        elif away_comp.get("winner") is True:
            home_winner = 0
        else:
            home_winner = 1 if home_score > away_score else 0

    odds = extract_best_odds(comp.get("odds"), home_abbr, away_abbr)

    return {
        "game_id": str(event.get("id") or ""),
        "season": season_year,
        "season_type": season_type,
        "game_date_et": game_date_et,
        "commence_time_utc": iso_date,
        "commence_time_ct": commence_ct,
        "game_state": game_state,
        "status_desc": short_detail or status_desc,
        "home_team": home_abbr,
        "away_team": away_abbr,
        "home_team_id": home_id,
        "away_team_id": away_id,
        "home_probable_goalie": h_prob_name,
        "home_probable_goalie_id": h_prob_id,
        "home_probable_status": h_prob_st,
        "away_probable_goalie": a_prob_name,
        "away_probable_goalie_id": a_prob_id,
        "away_probable_status": a_prob_st,
        "home_score": home_score,
        "away_score": away_score,
        "home_reg_goals": home_reg_goals,
        "away_reg_goals": away_reg_goals,
        "home_real_goals": home_real_goals,
        "away_real_goals": away_real_goals,
        "is_ot": is_ot,
        "is_so": is_so,
        "is_ot_so": is_ot_so,
        "home_winner": home_winner,
        **odds,
    }


def parse_summary_boxscore_and_odds(
    summary: Dict[str, Any],
    game_row: Dict[str, Any],
) -> Tuple[Dict[str, Any], List[Dict[str, Any]]]:
    home_abbr = str(game_row["home_team"])
    away_abbr = str(game_row["away_team"])
    game_id = str(game_row["game_id"])
    season = safe_int(game_row.get("season")) or config.CURRENT_SEASON
    game_date_et = str(game_row.get("game_date_et") or "")

    pickcenter = summary.get("pickcenter") or []
    pick_odds = extract_best_odds(pickcenter, home_abbr, away_abbr)
    if odds_incomplete(pick_odds) and isinstance(summary.get("odds"), list):
        pick_odds = merge_odds_dicts(
            pick_odds, extract_best_odds(summary.get("odds"), home_abbr, away_abbr)
        )

    probables_out: Dict[str, str] = {}
    header_is_so = False
    header = summary.get("header") or {}
    h_comps = header.get("competitions") or []
    if h_comps and isinstance(h_comps[0], dict):
        h_comp0 = h_comps[0]
        h_st = h_comp0.get("status") or {}
        h_st_type = h_st.get("type") or {}
        h_st_text = " ".join(
            str(h_st_type.get(k) or "") for k in ("description", "shortDetail", "detail")
        ).upper()
        if re.search(r"\bSO\b", h_st_text) or "SHOOTOUT" in h_st_text or "/SO" in h_st_text:
            header_is_so = True

        for comp_team in h_comp0.get("competitors") or []:
            if not isinstance(comp_team, dict):
                continue
            ha = str(comp_team.get("homeAway") or "").lower()
            gid_p, gname_p, gst_p = extract_probable_goalie(comp_team)
            if gname_p and ha in ("home", "away"):
                probables_out[f"{ha}_probable_goalie"] = gname_p
                probables_out[f"{ha}_probable_goalie_id"] = gid_p
                probables_out[f"{ha}_probable_status"] = gst_p

    team_stats_out: Dict[str, Any] = {"boxscore_loaded": 0}
    has_shootout_stat = False

    boxscore = summary.get("boxscore") or {}
    teams_box = boxscore.get("teams") or []

    side_stats: Dict[str, Dict[str, Optional[float]]] = {"home": {}, "away": {}}
    if isinstance(teams_box, list) and len(teams_box) >= 2:
        for t_entry in teams_box:
            if not isinstance(t_entry, dict):
                continue
            t_info = t_entry.get("team") or {}
            t_abbr = config.normalize_team(
                abbr=t_info.get("abbreviation"), team_id=t_info.get("id")
            )
            ha = str(t_entry.get("homeAway") or "").lower()
            if ha not in ("home", "away"):
                if t_abbr == home_abbr:
                    ha = "home"
                elif t_abbr == away_abbr:
                    ha = "away"
                else:
                    continue

            stat_map: Dict[str, str] = {}
            for st in t_entry.get("statistics") or []:
                if not isinstance(st, dict):
                    continue
                k = str(st.get("name") or "").strip().lower()
                val_str = str(st.get("displayValue") or st.get("value") or "").strip()
                if k:
                    stat_map[k] = val_str

            sog = safe_float(stat_map.get("shotstotal"))
            if sog is None:
                sog = safe_float(stat_map.get("shotsongoal"))
            if sog is None:
                sog = safe_float(stat_map.get("shots"))

            ppg = safe_float(stat_map.get("powerplaygoals"))
            ppo = safe_float(stat_map.get("powerplayopportunities"))
            if (ppg is None or ppo is None) and stat_map.get("powerplay"):
                pp_raw = stat_map["powerplay"].replace("-", "/")
                if "/" in pp_raw:
                    parts = pp_raw.split("/")
                    if len(parts) == 2:
                        ppg = ppg if ppg is not None else safe_float(parts[0])
                        ppo = ppo if ppo is not None else safe_float(parts[1])

            shg = safe_float(stat_map.get("shorthandedgoals"))
            shg = 0.0 if shg is None else shg
            so_goals = safe_float(stat_map.get("shootoutgoals"))
            if so_goals is not None and so_goals > 0:
                has_shootout_stat = True
            pim = safe_float(stat_map.get("penaltyminutes"))
            penalties = safe_float(stat_map.get("penalties"))
            hits = safe_float(stat_map.get("hits"))
            blocks = safe_float(stat_map.get("blockedshots"))
            takeaways = safe_float(stat_map.get("takeaways"))
            giveaways = safe_float(stat_map.get("giveaways"))
            fo_won = safe_float(stat_map.get("faceoffswon"))
            fo_pct = safe_float(stat_map.get("faceoffpercent"))

            side_stats[ha] = {
                "sog": sog,
                "pp_goals": ppg,
                "pp_opps": ppo,
                "sh_goals": shg,
                "pim": pim,
                "penalties": penalties,
                "hits": hits,
                "blocked_shots": blocks,
                "takeaways": takeaways,
                "giveaways": giveaways,
                "fo_won": fo_won,
                "fo_pct": fo_pct,
            }

        if side_stats["home"].get("sog") is not None and side_stats["away"].get("sog") is not None:
            team_stats_out["boxscore_loaded"] = 1

        for side in ("home", "away"):
            for k, v in side_stats[side].items():
                team_stats_out[f"{side}_{k}"] = v

    if (
        game_row.get("game_state") == "post"
        and (has_shootout_stat or header_is_so)
        and (safe_int(game_row.get("is_so")) or 0) == 0
    ):
        h_s = safe_int(game_row.get("home_score"))
        a_s = safe_int(game_row.get("away_score"))
        if h_s is not None and a_s is not None:
            tie_score = min(h_s, a_s)
            team_stats_out["is_so"] = 1
            team_stats_out["is_ot"] = 0
            team_stats_out["is_ot_so"] = 1
            team_stats_out["home_reg_goals"] = tie_score
            team_stats_out["away_reg_goals"] = tie_score
            team_stats_out["home_real_goals"] = tie_score
            team_stats_out["away_real_goals"] = tie_score

    player_rows: List[Dict[str, Any]] = []
    players_box = boxscore.get("players") or []
    if isinstance(players_box, list):
        for team_block in players_box:
            if not isinstance(team_block, dict):
                continue
            t_info = team_block.get("team") or {}
            team_abbr = config.normalize_team(
                abbr=t_info.get("abbreviation"), team_id=t_info.get("id")
            )
            if not team_abbr:
                continue
            if team_abbr == home_abbr:
                ha = "home"
                opp_abbr = away_abbr
            elif team_abbr == away_abbr:
                ha = "away"
                opp_abbr = home_abbr
            else:
                continue

            for group in team_block.get("statistics") or []:
                if not isinstance(group, dict):
                    continue
                stat_group = str(group.get("name") or "").strip().lower()
                keys = [str(x).strip().lower() for x in (group.get("keys") or [])]
                names = [str(x).strip().lower() for x in (group.get("names") or [])]
                labels = [str(x).strip().lower() for x in (group.get("labels") or [])]

                col_keys = keys if keys else (names if names else labels)
                if not col_keys:
                    continue

                is_goalie_group = 1 if "goalie" in stat_group else 0

                for ath_entry in group.get("athletes") or []:
                    if not isinstance(ath_entry, dict):
                        continue
                    if bool(ath_entry.get("didNotPlay", False)):
                        continue

                    ath = ath_entry.get("athlete") or {}
                    if not isinstance(ath, dict):
                        continue
                    ath_id = str(ath.get("id") or "").strip()
                    player_name = str(ath.get("displayName") or ath.get("shortName") or "").strip()
                    if not ath_id or not player_name:
                        continue
                    pos_obj = ath.get("position")
                    if isinstance(pos_obj, dict):
                        pos_abbr = str(pos_obj.get("abbreviation") or "").strip().upper()
                    elif isinstance(pos_obj, str):
                        pos_abbr = pos_obj.strip().upper()
                    else:
                        pos_abbr = ""
                    if not pos_abbr:
                        if "forward" in stat_group:
                            pos_abbr = "F"
                        elif "defense" in stat_group:
                            pos_abbr = "D"
                        elif "goalie" in stat_group:
                            pos_abbr = "G"

                    raw_stats = ath_entry.get("stats") or []
                    if not isinstance(raw_stats, list) or not raw_stats:
                        continue
                    val_by_key: Dict[str, str] = {}
                    for idx, val in enumerate(raw_stats):
                        if idx < len(col_keys):
                            val_by_key[col_keys[idx]] = str(val)
                        if idx < len(labels):
                            val_by_key.setdefault(f"lbl_{labels[idx]}", str(val))

                    toi_raw = (
                        val_by_key.get("timeonice")
                        or val_by_key.get("toi")
                        or val_by_key.get("lbl_toi")
                    )
                    toi_min = parse_toi_minutes(toi_raw)
                    if toi_min <= 0.0:
                        continue

                    is_goalie = 1 if (is_goalie_group == 1 or pos_abbr == "G") else 0
                    starter = 1 if ath_entry.get("starter") is True else 0

                    if is_goalie == 1:
                        ga = safe_float(val_by_key.get("goalsagainst") or val_by_key.get("lbl_ga")) or 0.0
                        sa = safe_float(val_by_key.get("shotsagainst") or val_by_key.get("lbl_sa")) or 0.0
                        saves = safe_float(val_by_key.get("saves") or val_by_key.get("lbl_sv"))
                        if saves is None and sa >= ga:
                            saves = sa - ga
                        saves = saves or 0.0
                        sv_pct = safe_float(val_by_key.get("savepct") or val_by_key.get("lbl_sv%"))
                        if sv_pct is None and sa > 0:
                            sv_pct = round(saves / sa, 4)
                        elif sv_pct is not None and sv_pct > 1.0:
                            sv_pct = round(sv_pct / 100.0, 4)

                        player_rows.append(
                            {
                                "game_id": game_id,
                                "season": season,
                                "game_date_et": game_date_et,
                                "team": team_abbr,
                                "opponent": opp_abbr,
                                "home_away": ha,
                                "athlete_id": ath_id,
                                "player_name": player_name,
                                "position": pos_abbr or "G",
                                "stat_group": stat_group or "goalies",
                                "is_goalie": 1,
                                "starter": starter,
                                "toi_min": toi_min,
                                "goals": 0.0,
                                "assists": 0.0,
                                "points": 0.0,
                                "sog": 0.0,
                                "plus_minus": 0.0,
                                "blocked_shots": 0.0,
                                "hits": 0.0,
                                "pim": safe_float(val_by_key.get("penaltyminutes") or val_by_key.get("lbl_pim")) or 0.0,
                                "pp_toi_min": 0.0,
                                "sh_toi_min": 0.0,
                                "goalie_sa": sa,
                                "goalie_ga": ga,
                                "goalie_saves": saves,
                                "goalie_sv_pct": sv_pct if sv_pct is not None else 0.0,
                            }
                        )
                    else:
                        g = safe_float(val_by_key.get("goals") or val_by_key.get("lbl_g")) or 0.0
                        a = safe_float(val_by_key.get("assists") or val_by_key.get("lbl_a")) or 0.0
                        sog = safe_float(
                            val_by_key.get("shotstotal")
                            or val_by_key.get("shotsongoal")
                            or val_by_key.get("lbl_sog")
                            or val_by_key.get("lbl_s")
                        ) or 0.0
                        pm = safe_float(val_by_key.get("plusminus") or val_by_key.get("lbl_+/-")) or 0.0
                        bs = safe_float(val_by_key.get("blockedshots") or val_by_key.get("lbl_bs")) or 0.0
                        hits = safe_float(val_by_key.get("hits") or val_by_key.get("lbl_ht")) or 0.0
                        pim = safe_float(val_by_key.get("penaltyminutes") or val_by_key.get("lbl_pim")) or 0.0
                        pp_toi = parse_toi_minutes(val_by_key.get("powerplaytimeonice") or val_by_key.get("lbl_pptoi"))
                        sh_toi = parse_toi_minutes(val_by_key.get("shorthandedtimeonice") or val_by_key.get("lbl_shtoi"))

                        player_rows.append(
                            {
                                "game_id": game_id,
                                "season": season,
                                "game_date_et": game_date_et,
                                "team": team_abbr,
                                "opponent": opp_abbr,
                                "home_away": ha,
                                "athlete_id": ath_id,
                                "player_name": player_name,
                                "position": pos_abbr or "F",
                                "stat_group": stat_group or "skaters",
                                "is_goalie": 0,
                                "starter": starter,
                                "toi_min": toi_min,
                                "goals": g,
                                "assists": a,
                                "points": g + a,
                                "sog": sog,
                                "plus_minus": pm,
                                "blocked_shots": bs,
                                "hits": hits,
                                "pim": pim,
                                "pp_toi_min": pp_toi,
                                "sh_toi_min": sh_toi,
                                "goalie_sa": 0.0,
                                "goalie_ga": 0.0,
                                "goalie_saves": 0.0,
                                "goalie_sv_pct": 0.0,
                            }
                        )

    return {"odds": pick_odds, "stats": team_stats_out, "probables": probables_out}, player_rows


def date_range_yyyymmdd(start_date: str, end_date: str) -> List[str]:
    d0 = datetime.strptime(start_date, "%Y-%m-%d").date()
    d1 = datetime.strptime(end_date, "%Y-%m-%d").date()
    out: List[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return out
```


================================================================================
FILE: ingest.py
================================================================================

```python
from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Set, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

import config
import espn_client

ET_ZONE = ZoneInfo(config.TZ_ET)

GAME_COLUMNS = [
    "game_id",
    "season",
    "season_type",
    "game_date_et",
    "commence_time_utc",
    "commence_time_ct",
    "game_state",
    "status_desc",
    "home_team",
    "away_team",
    "home_team_id",
    "away_team_id",
    "home_probable_goalie",
    "home_probable_goalie_id",
    "home_probable_status",
    "away_probable_goalie",
    "away_probable_goalie_id",
    "away_probable_status",
    "home_score",
    "away_score",
    "home_reg_goals",
    "away_reg_goals",
    "home_real_goals",
    "away_real_goals",
    "is_ot",
    "is_so",
    "is_ot_so",
    "home_winner",
    "odds_provider",
    "home_ml",
    "away_ml",
    "home_spread",
    "away_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "boxscore_loaded",
    "home_sog",
    "away_sog",
    "home_pp_goals",
    "away_pp_goals",
    "home_pp_opps",
    "away_pp_opps",
    "home_sh_goals",
    "away_sh_goals",
    "home_pim",
    "away_pim",
    "home_penalties",
    "away_penalties",
    "home_hits",
    "away_hits",
    "home_blocked_shots",
    "away_blocked_shots",
    "home_takeaways",
    "away_takeaways",
    "home_giveaways",
    "away_giveaways",
    "home_fo_won",
    "away_fo_won",
    "home_fo_pct",
    "away_fo_pct",
]

PLAYER_COLUMNS = [
    "game_id",
    "season",
    "game_date_et",
    "team",
    "opponent",
    "home_away",
    "athlete_id",
    "player_name",
    "position",
    "stat_group",
    "is_goalie",
    "starter",
    "toi_min",
    "goals",
    "assists",
    "points",
    "sog",
    "plus_minus",
    "blocked_shots",
    "hits",
    "pim",
    "pp_toi_min",
    "sh_toi_min",
    "goalie_sa",
    "goalie_ga",
    "goalie_saves",
    "goalie_sv_pct",
]

GOALIE_COLUMNS = [
    "game_id",
    "season",
    "game_date_et",
    "team",
    "opponent",
    "home_away",
    "athlete_id",
    "player_name",
    "starter",
    "toi_min",
    "goalie_sa",
    "goalie_ga",
    "goalie_saves",
    "goalie_sv_pct",
]

STR_GAME_COLS = (
    "game_id",
    "game_date_et",
    "commence_time_utc",
    "commence_time_ct",
    "game_state",
    "status_desc",
    "home_team",
    "away_team",
    "home_team_id",
    "away_team_id",
    "home_probable_goalie",
    "home_probable_goalie_id",
    "home_probable_status",
    "away_probable_goalie",
    "away_probable_goalie_id",
    "away_probable_status",
    "odds_provider",
)

SHOOTOUT_GOAL_KEYS = (
    "is_ot",
    "is_so",
    "is_ot_so",
    "home_reg_goals",
    "away_reg_goals",
    "home_real_goals",
    "away_real_goals",
)


def today_et_str() -> str:
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d")


def tomorrow_et_str(base_date_et: str | None = None) -> str:
    if base_date_et:
        d0 = datetime.strptime(base_date_et, "%Y-%m-%d").date()
    else:
        d0 = datetime.now(ET_ZONE).date()
    return (d0 + timedelta(days=1)).strftime("%Y-%m-%d")


def _load_existing_games() -> pd.DataFrame:
    if not config.GAMES_CSV.exists():
        return pd.DataFrame(columns=GAME_COLUMNS)
    try:
        df = pd.read_csv(
            config.GAMES_CSV,
            dtype={
                "game_id": str,
                "home_team_id": str,
                "away_team_id": str,
                "home_probable_goalie_id": str,
                "away_probable_goalie_id": str,
            },
        )
        for col in GAME_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        for col in STR_GAME_COLS:
            df[col] = df[col].apply(espn_client.clean_str)
        return df[GAME_COLUMNS].copy()
    except Exception:
        return pd.DataFrame(columns=GAME_COLUMNS)


def _load_existing_player_logs() -> pd.DataFrame:
    if not config.PLAYER_LOGS_CSV.exists():
        return pd.DataFrame(columns=PLAYER_COLUMNS)
    try:
        df = pd.read_csv(
            config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str}
        )
        for col in PLAYER_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        return df[PLAYER_COLUMNS].copy()
    except Exception:
        return pd.DataFrame(columns=PLAYER_COLUMNS)


def _load_existing_goalie_logs(existing_players: pd.DataFrame) -> pd.DataFrame:
    if config.GOALIE_LOGS_CSV.exists():
        try:
            df = pd.read_csv(
                config.GOALIE_LOGS_CSV, dtype={"game_id": str, "athlete_id": str}
            )
            for col in GOALIE_COLUMNS:
                if col not in df.columns:
                    df[col] = pd.NA
            return df[GOALIE_COLUMNS].copy()
        except Exception:
            pass

    if existing_players is not None and not existing_players.empty:
        g = existing_players[
            pd.to_numeric(existing_players["is_goalie"], errors="coerce").fillna(0) == 1
        ].copy()
        if not g.empty:
            for col in GOALIE_COLUMNS:
                if col not in g.columns:
                    g[col] = pd.NA
            return g[GOALIE_COLUMNS].copy()

    return pd.DataFrame(columns=GOALIE_COLUMNS)


def _build_dates_to_fetch(existing_games: pd.DataFrame) -> List[str]:
    today_et = datetime.now(ET_ZONE).date()
    tomorrow_str = (today_et + timedelta(days=1)).strftime("%Y-%m-%d")

    all_expected_dates: List[str] = []
    for _, (start_str, end_str) in sorted(config.SEASON_WINDOWS.items()):
        bound_end = end_str if end_str is not None else tomorrow_str
        if bound_end > tomorrow_str:
            bound_end = tomorrow_str
        if start_str <= bound_end:
            all_expected_dates.extend(espn_client.date_range_yyyymmdd(start_str, bound_end))

    if existing_games.empty:
        return all_expected_dates

    lookback_start = (
        today_et - timedelta(days=config.INGEST_REFRESH_LOOKBACK_DAYS)
    ).strftime("%Y-%m-%d")
    refresh_dates = set(espn_client.date_range_yyyymmdd(lookback_start, tomorrow_str))

    recent_cutoff = (today_et - timedelta(days=14)).strftime("%Y-%m-%d")
    unfinished_mask = (
        existing_games["game_state"].isin(["pre", "in"])
        & (existing_games["game_date_et"].astype(str) >= recent_cutoff)
    )
    for d in existing_games.loc[unfinished_mask, "game_date_et"].dropna().astype(str):
        d_clean = espn_client.clean_str(d)
        if len(d_clean) == 10:
            refresh_dates.add(d_clean.replace("-", ""))

    covered_seasons = set(existing_games["season"].dropna().astype(int).tolist())
    max_existing_date = str(existing_games["game_date_et"].dropna().max() or "")
    missing_dates: Set[str] = set()

    for season_year, (start_str, end_str) in sorted(config.SEASON_WINDOWS.items()):
        bound_end = end_str if end_str is not None else tomorrow_str
        if bound_end > tomorrow_str:
            bound_end = tomorrow_str
        if season_year not in covered_seasons:
            missing_dates.update(espn_client.date_range_yyyymmdd(start_str, bound_end))
        elif max_existing_date and season_year == config.CURRENT_SEASON:
            gap_start = max(start_str, max_existing_date)
            if gap_start <= bound_end:
                missing_dates.update(espn_client.date_range_yyyymmdd(gap_start, bound_end))

    return sorted(refresh_dates | missing_dates)


def run_ingest(force_full: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Synchronize real historical (2023-present) and live ESPN NHL data into:
      - data/nhl_games.csv
      - data/player_gamelogs_2026.csv (season >= 2026 skaters & goalies)
      - data/goalie_gamelogs.csv (all seasons 2024-2027 goalie starts for causal training)
      - data/odds_cache.csv
    """
    config.ensure_directories()

    existing_games = (
        pd.DataFrame(columns=GAME_COLUMNS) if force_full else _load_existing_games()
    )
    existing_players = (
        pd.DataFrame(columns=PLAYER_COLUMNS)
        if force_full
        else _load_existing_player_logs()
    )
    existing_goalies = (
        pd.DataFrame(columns=GOALIE_COLUMNS)
        if force_full
        else _load_existing_goalie_logs(existing_players)
    )
    odds_cache = espn_client.load_odds_cache()

    dates_to_fetch = _build_dates_to_fetch(existing_games)
    print(f"[ingest] Fetching {len(dates_to_fetch)} scoreboard date(s) from ESPN...")
    scoreboards = espn_client.fetch_scoreboards_parallel(dates_to_fetch)

    games_map: Dict[str, Dict[str, Any]] = {}
    if not existing_games.empty:
        for _, row in existing_games.iterrows():
            gid = espn_client.clean_str(row["game_id"])
            if gid:
                games_map[gid] = row.to_dict()

    for _, payload in sorted(scoreboards.items()):
        for event in payload.get("events") or []:
            parsed = espn_client.parse_scoreboard_event(event)
            if not parsed or not parsed.get("game_id"):
                continue
            gid = str(parsed["game_id"])

            prior = games_map.get(gid, {})
            merged_row = dict(prior)
            odds_keys = {
                "odds_provider",
                "home_ml",
                "away_ml",
                "home_spread",
                "away_spread",
                "home_spread_odds",
                "away_spread_odds",
                "total_line",
                "over_odds",
                "under_odds",
            }
            probable_keys = {
                "home_probable_goalie",
                "home_probable_goalie_id",
                "home_probable_status",
                "away_probable_goalie",
                "away_probable_goalie_id",
                "away_probable_status",
            }

            preserve_verified_so = (
                str(prior.get("game_state") or "") == "post"
                and str(parsed.get("game_state") or "") == "post"
                and (espn_client.safe_int(prior.get("boxscore_loaded")) or 0) == 1
                and (espn_client.safe_int(prior.get("is_so")) or 0) == 1
                and (espn_client.safe_int(parsed.get("is_so")) or 0) == 0
                and espn_client.safe_int(prior.get("home_score")) == espn_client.safe_int(parsed.get("home_score"))
                and espn_client.safe_int(prior.get("away_score")) == espn_client.safe_int(parsed.get("away_score"))
            )

            for k, v in parsed.items():
                if k in odds_keys:
                    continue
                if k in probable_keys:
                    if v:
                        merged_row[k] = v
                    continue
                if preserve_verified_so and k in SHOOTOUT_GOAL_KEYS:
                    continue
                merged_row[k] = v

            fresh_odds = {k: parsed.get(k) for k in odds_keys}
            sticky = espn_client.update_odds_cache(
                odds_cache,
                gid,
                str(parsed["game_state"]),
                fresh_odds,
                home_team=str(parsed["home_team"]),
                away_team=str(parsed["away_team"]),
            )
            merged_row.update(sticky)

            if espn_client.safe_int(merged_row.get("boxscore_loaded")) is None:
                merged_row["boxscore_loaded"] = 0

            games_map[gid] = merged_row

    logged_player_game_ids: Set[str] = set()
    if not existing_players.empty:
        logged_player_game_ids = set(
            existing_players["game_id"].dropna().astype(str).unique()
        )

    logged_goalie_game_ids: Set[str] = set()
    if not existing_goalies.empty:
        logged_goalie_game_ids = set(
            existing_goalies["game_id"].dropna().astype(str).unique()
        )

    today_str = today_et_str()
    tomorrow_str = tomorrow_et_str(today_str)

    summaries_needed: List[str] = []
    for gid, row in games_map.items():
        state = espn_client.clean_str(row.get("game_state") or "pre").lower()
        status_desc = espn_client.clean_str(row.get("status_desc")).lower()
        if "postponed" in status_desc or "cancel" in status_desc:
            continue

        season_val = espn_client.safe_int(row.get("season")) or 0
        box_loaded = espn_client.safe_int(row.get("boxscore_loaded")) or 0
        gdate = espn_client.clean_str(row.get("game_date_et"))

        if state == "post":
            needs_box = box_loaded != 1
            needs_players = (season_val >= 2026) and (gid not in logged_player_game_ids)
            needs_goalies = (season_val >= 2024) and (gid not in logged_goalie_game_ids)
            if needs_box or needs_players or needs_goalies:
                summaries_needed.append(gid)
        elif state == "pre" and today_str <= gdate <= tomorrow_str:
            h_prob = espn_client.clean_str(row.get("home_probable_goalie"))
            a_prob = espn_client.clean_str(row.get("away_probable_goalie"))
            missing_prob = not (h_prob and a_prob)
            if gdate == today_str or espn_client.odds_incomplete(row) or missing_prob:
                summaries_needed.append(gid)

    print(
        f"[ingest] Fetching {len(summaries_needed)} ESPN game summaries (boxscores, goalies & pickcenter)..."
    )
    summaries = espn_client.fetch_summaries_parallel(summaries_needed)

    new_player_rows: List[Dict[str, Any]] = []
    updated_player_gids: Set[str] = set()
    new_goalie_rows: List[Dict[str, Any]] = []
    updated_goalie_gids: Set[str] = set()

    for gid, summary in summaries.items():
        row = games_map.get(gid)
        if not row:
            continue
        parsed_sum, p_rows = espn_client.parse_summary_boxscore_and_odds(summary, row)

        pick_odds = parsed_sum.get("odds") or {}
        if any(
            pick_odds.get(k) is not None
            for k in ("home_ml", "away_ml", "home_spread", "total_line")
        ):
            merged_odds = espn_client.update_odds_cache(
                odds_cache,
                gid,
                str(row.get("game_state") or "pre"),
                pick_odds,
                home_team=str(row.get("home_team") or ""),
                away_team=str(row.get("away_team") or ""),
            )
            row.update(merged_odds)

        prob_dict = parsed_sum.get("probables") or {}
        for k, v in prob_dict.items():
            if v:
                row[k] = v

        if str(row.get("game_state")) == "post":
            stats_dict = parsed_sum.get("stats") or {}
            row.update(stats_dict)

            season_val = espn_client.safe_int(row.get("season")) or 0
            if p_rows:
                g_only = [r for r in p_rows if int(r.get("is_goalie", 0)) == 1]
                if g_only:
                    new_goalie_rows.extend(g_only)
                    updated_goalie_gids.add(gid)
                if season_val >= 2026:
                    new_player_rows.extend(p_rows)
                    updated_player_gids.add(gid)

        games_map[gid] = row

    espn_client.save_odds_cache(odds_cache)

    games_df = pd.DataFrame(list(games_map.values()))
    for col in GAME_COLUMNS:
        if col not in games_df.columns:
            games_df[col] = pd.NA
    games_df = games_df[GAME_COLUMNS].copy()
    games_df = games_df.drop_duplicates(subset=["game_id"], keep="last")
    games_df = games_df.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    games_df.to_csv(config.GAMES_CSV, index=False)

    if new_player_rows:
        new_p_df = pd.DataFrame(new_player_rows)[PLAYER_COLUMNS]
        if not existing_players.empty:
            existing_players = existing_players[
                ~existing_players["game_id"].astype(str).isin(updated_player_gids)
            ].copy()
            players_df = pd.concat([existing_players, new_p_df], ignore_index=True)
        else:
            players_df = new_p_df
    else:
        players_df = existing_players.copy()

    if not players_df.empty:
        players_df = players_df.drop_duplicates(
            subset=["game_id", "team", "athlete_id"], keep="last"
        )
        players_df = players_df.sort_values(
            by=["game_date_et", "game_id", "team", "is_goalie", "toi_min"],
            ascending=[True, True, True, True, False],
        ).reset_index(drop=True)
        players_df.to_csv(config.PLAYER_LOGS_CSV, index=False)
    else:
        pd.DataFrame(columns=PLAYER_COLUMNS).to_csv(
            config.PLAYER_LOGS_CSV, index=False
        )

    if new_goalie_rows:
        new_g_df = pd.DataFrame(new_goalie_rows)[GOALIE_COLUMNS]
        if not existing_goalies.empty:
            existing_goalies = existing_goalies[
                ~existing_goalies["game_id"].astype(str).isin(updated_goalie_gids)
            ].copy()
            goalies_df = pd.concat([existing_goalies, new_g_df], ignore_index=True)
        else:
            goalies_df = new_g_df
    else:
        goalies_df = existing_goalies.copy()

    if not goalies_df.empty:
        goalies_df = goalies_df.drop_duplicates(
            subset=["game_id", "team", "athlete_id"], keep="last"
        )
        goalies_df = goalies_df.sort_values(
            by=["game_date_et", "game_id", "team", "toi_min"],
            ascending=[True, True, True, False],
        ).reset_index(drop=True)
        goalies_df.to_csv(config.GOALIE_LOGS_CSV, index=False)
    else:
        pd.DataFrame(columns=GOALIE_COLUMNS).to_csv(
            config.GOALIE_LOGS_CSV, index=False
        )

    post_count = int((games_df["game_state"] == "post").sum()) if not games_df.empty else 0
    print(
        f"[ingest] Complete: {len(games_df)} total games ({post_count} final), "
        f"{len(players_df)} player rows, {len(goalies_df)} historical goalie rows."
    )
    return games_df, players_df


if __name__ == "__main__":
    run_ingest()
```


================================================================================
FILE: moneypuck_client.py
================================================================================

```python
from __future__ import annotations

import io
from datetime import datetime, timezone
from typing import List
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import config

ET_ZONE = ZoneInfo(config.TZ_ET)
MP_CURRENT_SEASON = config.CURRENT_SEASON - 1

MP_TEAM_USECOLS = [
    "team",
    "season",
    "gameId",
    "opposingTeam",
    "home_or_away",
    "gameDate",
    "situation",
    "xGoalsPercentage",
    "corsiPercentage",
    "fenwickPercentage",
    "xGoalsFor",
    "xGoalsAgainst",
    "flurryScoreVenueAdjustedxGoalsFor",
    "flurryScoreVenueAdjustedxGoalsAgainst",
    "highDangerxGoalsFor",
    "highDangerxGoalsAgainst",
]

MP_GOALIE_USECOLS = [
    "playerId",
    "name",
    "team",
    "situation",
    "games_played",
    "icetime",
    "xGoals",
    "goals",
    "ongoal",
]


def _should_refresh_games_cache(latest_espn_post_date: str) -> bool:
    if not config.MONEYPUCK_GAMES_CSV.exists():
        return True
    try:
        cached = pd.read_csv(config.MONEYPUCK_GAMES_CSV, usecols=["game_date_et"])
        if cached.empty:
            return True
        min_cached = str(cached["game_date_et"].dropna().min() or "")
        max_cached = str(cached["game_date_et"].dropna().max() or "")
        if not min_cached or min_cached > "2023-11-01":
            return True
        if not max_cached or not latest_espn_post_date:
            return True
        d_cache = datetime.strptime(max_cached, "%Y-%m-%d").date()
        d_espn = datetime.strptime(latest_espn_post_date, "%Y-%m-%d").date()
        return (d_espn - d_cache).days >= 1
    except Exception:
        return True


def _should_refresh_goalies_cache() -> bool:
    if not config.MONEYPUCK_GOALIES_CSV.exists():
        return True
    try:
        cached = pd.read_csv(config.MONEYPUCK_GOALIES_CSV, nrows=5)
        if cached.empty or "synced_utc" not in cached.columns or "mp_season" not in cached.columns:
            return True
        max_szn = pd.to_numeric(cached["mp_season"], errors="coerce").max()
        if pd.isna(max_szn) or int(max_szn) < MP_CURRENT_SEASON:
            return True
        synced_raw = str(cached["synced_utc"].iloc[0] or "").strip()
        if not synced_raw:
            return True
        synced_dt = datetime.fromisoformat(synced_raw)
        if synced_dt.tzinfo is None:
            synced_dt = synced_dt.replace(tzinfo=timezone.utc)
        age_hours = (datetime.now(timezone.utc) - synced_dt).total_seconds() / 3600.0
        return age_hours >= 6.0
    except Exception:
        return True


def sync_moneypuck_games(latest_espn_post_date: str = "") -> pd.DataFrame:
    """
    Download and compact-cache MoneyPuck's free public game-by-game team xG dataset
    (season >= 2023; situations 'all' & '5on5').
    """
    config.ensure_directories()

    if not _should_refresh_games_cache(latest_espn_post_date):
        try:
            return pd.read_csv(config.MONEYPUCK_GAMES_CSV)
        except Exception:
            pass

    print("[moneypuck] Syncing game-by-game xG & 5v5 Corsi dataset (2023-present)...")
    try:
        resp = requests.get(
            config.MONEYPUCK_ALL_TEAMS_URL,
            headers={"Accept": "text/csv,*/*"},
            timeout=60,
        )
        if resp.status_code != 200 or not resp.content:
            raise RuntimeError(f"HTTP {resp.status_code}")

        chunks: List[pd.DataFrame] = []
        reader = pd.read_csv(
            io.BytesIO(resp.content),
            usecols=lambda c: c in set(MP_TEAM_USECOLS),
            chunksize=40000,
            low_memory=False,
        )
        for chunk in reader:
            chunk["season"] = pd.to_numeric(chunk["season"], errors="coerce")
            sub = chunk[
                (chunk["season"] >= 2023)
                & (chunk["situation"].isin(["all", "5on5"]))
            ].copy()
            if not sub.empty:
                chunks.append(sub)

        if not chunks:
            raise RuntimeError("No season >= 2023 rows parsed from MoneyPuck.")

        raw = pd.concat(chunks, ignore_index=True)
        raw["team_norm"] = raw["team"].apply(lambda x: config.normalize_team(abbr=x))
        raw = raw[raw["team_norm"] != ""].copy()

        gdt = pd.to_datetime(raw["gameDate"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        raw["game_date_et"] = gdt.dt.strftime("%Y-%m-%d")
        raw = raw.dropna(subset=["game_date_et"]).copy()

        all_sit = raw[raw["situation"] == "all"].copy()
        s5v5 = raw[raw["situation"] == "5on5"].copy()

        def norm_pct(s: pd.Series) -> pd.Series:
            vals = pd.to_numeric(s, errors="coerce")
            non_na = vals.dropna()
            if not non_na.empty and non_na.median() > 1.5:
                vals = vals / 100.0
            return vals.clip(0.05, 0.95)

        all_sit["mp_xgf_adj"] = pd.to_numeric(
            all_sit.get("flurryScoreVenueAdjustedxGoalsFor", all_sit.get("xGoalsFor")),
            errors="coerce",
        )
        all_sit["mp_xga_adj"] = pd.to_numeric(
            all_sit.get("flurryScoreVenueAdjustedxGoalsAgainst", all_sit.get("xGoalsAgainst")),
            errors="coerce",
        )
        all_sit["mp_hd_xgf"] = pd.to_numeric(all_sit.get("highDangerxGoalsFor"), errors="coerce")
        all_sit["mp_hd_xga"] = pd.to_numeric(all_sit.get("highDangerxGoalsAgainst"), errors="coerce")

        keep_all = all_sit[
            ["gameId", "game_date_et", "team_norm", "mp_xgf_adj", "mp_xga_adj", "mp_hd_xgf", "mp_hd_xga"]
        ].rename(columns={"team_norm": "team", "gameId": "mp_game_id"})

        s5v5["mp_xg_pct_5v5"] = norm_pct(s5v5["xGoalsPercentage"])
        s5v5["mp_corsi_5v5"] = norm_pct(s5v5["corsiPercentage"])
        keep_5v5 = s5v5[
            ["gameId", "team_norm", "mp_xg_pct_5v5", "mp_corsi_5v5"]
        ].rename(columns={"team_norm": "team", "gameId": "mp_game_id"})

        merged = keep_all.merge(keep_5v5, on=["mp_game_id", "team"], how="left")
        merged = merged.drop_duplicates(subset=["game_date_et", "team"], keep="last")
        merged = merged.sort_values(["game_date_et", "team"]).reset_index(drop=True)
        merged.to_csv(config.MONEYPUCK_GAMES_CSV, index=False)
        print(f"[moneypuck] Cached {len(merged)} MoneyPuck team-game xG rows (2023-present).")
        return merged

    except Exception as exc:
        print(f"[moneypuck] Warning: team xG sync skipped ({exc}); using cache/fallback.")
        if config.MONEYPUCK_GAMES_CSV.exists():
            try:
                return pd.read_csv(config.MONEYPUCK_GAMES_CSV)
            except Exception:
                pass
        return pd.DataFrame()


def sync_moneypuck_goalies() -> pd.DataFrame:
    """
    Fetch multi-season goalie raw & shrunk stats from MoneyPuck
    for heavy Bayesian pooling (K = 2,400 minutes = 40 full starts).
    Cached with a 6-hour UTC stamp to prevent redundant intraday fetches.
    """
    config.ensure_directories()

    if not _should_refresh_goalies_cache():
        try:
            return pd.read_csv(config.MONEYPUCK_GOALIES_CSV)
        except Exception:
            pass

    frames: List[pd.DataFrame] = []
    seasons_to_fetch = (MP_CURRENT_SEASON, MP_CURRENT_SEASON - 1, MP_CURRENT_SEASON - 2)
    cur_month = datetime.now(ET_ZONE).month

    urls_to_fetch: List[tuple[int, str]] = [
        (mp_season, config.MONEYPUCK_GOALIES_URL_TMPL.format(season=mp_season))
        for mp_season in seasons_to_fetch
    ]
    if cur_month in (4, 5, 6):
        urls_to_fetch.append(
            (
                MP_CURRENT_SEASON,
                f"https://moneypuck.com/moneypuck/playerData/seasonSummary/{MP_CURRENT_SEASON}/playoffs/goalies.csv",
            )
        )

    for mp_season, url in urls_to_fetch:
        try:
            resp = requests.get(url, headers={"Accept": "text/csv,*/*"}, timeout=20)
            if resp.status_code != 200 or not resp.content:
                continue
            df = pd.read_csv(
                io.BytesIO(resp.content),
                usecols=lambda c: c in set(MP_GOALIE_USECOLS),
            )
            df = df[df["situation"] == "all"].copy()
            if df.empty:
                continue
            df["mp_season"] = mp_season
            df["team_norm"] = df["team"].apply(lambda x: config.normalize_team(abbr=x))
            df["icetime"] = pd.to_numeric(df["icetime"], errors="coerce").fillna(0.0)
            df["xGoals"] = pd.to_numeric(df["xGoals"], errors="coerce").fillna(0.0)
            df["goals"] = pd.to_numeric(df["goals"], errors="coerce").fillna(0.0)
            df["ongoal"] = pd.to_numeric(df["ongoal"], errors="coerce").fillna(0.0)
            df["gsax"] = df["xGoals"] - df["goals"]
            df["name_norm"] = df["name"].astype(str).str.strip().str.lower()
            frames.append(df)
        except Exception:
            continue

    if frames:
        out = pd.concat(frames, ignore_index=True)
        out["synced_utc"] = datetime.now(timezone.utc).isoformat()
        out.to_csv(config.MONEYPUCK_GOALIES_CSV, index=False)
        print(f"[moneypuck] Cached {len(out)} multi-season goalie profiles.")
        return out

    if config.MONEYPUCK_GOALIES_CSV.exists():
        try:
            return pd.read_csv(config.MONEYPUCK_GOALIES_CSV)
        except Exception:
            pass
    return pd.DataFrame()
```


================================================================================
FILE: exchanges.py
================================================================================

```python
from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import config
import espn_client

ET_ZONE = ZoneInfo(config.TZ_ET)
UTC_ZONE = ZoneInfo("UTC")

_HTTP_HEADERS = {
    "User-Agent": "NHLQuantDesk/1.0 (+https://github.com)",
    "Accept": "application/json",
}
_KALSHI_BASES = (
    config.KALSHI_API_BASE,
    "https://api.elections.kalshi.com/trade-api/v2",
)
_MONTHS = {
    "JAN": "01", "FEB": "02", "MAR": "03", "APR": "04",
    "MAY": "05", "JUN": "06", "JUL": "07", "AUG": "08",
    "SEP": "09", "OCT": "10", "NOV": "11", "DEC": "12",
}
_BAD_PROP_TOKENS = (
    "1st period", "2nd period", "3rd period", "first period", "second period",
    "third period", "1st half", "2nd half", "team total", "team goals",
    "three-way", "3-way", "three_way", "shots", "sog", "goalscorer",
    "first goal", "both teams", "shutout", "race to", "player", "points",
    "assists", "saves", "period", "power play", "total goals scored by",
)
_KNOWN_CODES = sorted(
    set(config.TEAM_ABBR_ALIASES.keys()) | set(config.CANONICAL_TEAMS),
    key=len,
    reverse=True,
)


def calc_fee_per_contract(price: float, fee_coef: float) -> float:
    p = min(max(float(price), 0.01), 0.99)
    return float(max(0.0, fee_coef) * p * (1.0 - p))


def calc_ev_for_price(
    win_prob: float, price: float, fee_coef: float
) -> Tuple[float, float, float]:
    p = min(max(float(price), 0.01), 0.99)
    cost = p + calc_fee_per_contract(p, fee_coef)
    edge = float(win_prob) - cost
    ev_roi = edge / cost if cost > 1e-6 else -1.0
    return (float(ev_roi), float(edge), float(cost))


def solve_max_buy_price(
    win_prob: float, fee_coef: float, min_ev: float
) -> Optional[float]:
    best: Optional[float] = None
    for cents in range(1, 99):
        px = cents / 100.0
        ev_roi, _, _ = calc_ev_for_price(win_prob, px, fee_coef)
        if ev_roi >= min_ev - 1e-9:
            best = px
    return best


def maker_limit_price(bid: float, ask: float) -> float:
    b = round(min(max(float(bid), 0.01), 0.98), 2)
    a = round(min(max(float(ask), 0.02), 0.99), 2)
    if a - b >= 0.02:
        return round(min(b + 0.01, a - 0.01), 2)
    return round(min(b, a - 0.01), 2) if a > 0.01 else b


def price_to_american(price: Optional[float]) -> Optional[int]:
    if price is None or price <= 0.005 or price >= 0.995:
        return None
    if price >= 0.50:
        return int(round(-100.0 * price / (1.0 - price)))
    return int(round(100.0 * (1.0 - price) / price))


def _valid_px(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, dict):
        val = val.get("value")
    f = espn_client.safe_float(val)
    if f is None or f <= 0.0 or f >= 1.0:
        return None
    return round(float(f), 4)


def _normalize_book_pair(
    y_bid: Optional[float], y_ask: Optional[float],
    n_bid: Optional[float], n_ask: Optional[float],
) -> Optional[Dict[str, float]]:
    if y_bid is None and n_ask is not None:
        y_bid = round(1.0 - n_ask, 4)
    if y_ask is None and n_bid is not None:
        y_ask = round(1.0 - n_bid, 4)
    if n_bid is None and y_ask is not None:
        n_bid = round(1.0 - y_ask, 4)
    if n_ask is None and y_bid is not None:
        n_ask = round(1.0 - y_bid, 4)
    if any(v is None for v in (y_bid, y_ask, n_bid, n_ask)):
        return None
    yb, ya, nb, na = float(y_bid), float(y_ask), float(n_bid), float(n_ask)  # type: ignore[arg-type]
    if not (0.01 <= yb <= ya <= 0.99 and 0.01 <= nb <= na <= 0.99):
        return None
    spread = round(ya - yb, 4)
    if spread < 0.0 or spread > 0.25:
        return None
    return {"yes_bid": yb, "yes_ask": ya, "no_bid": nb, "no_ask": na, "yes_mid": round(0.5 * (yb + ya), 4), "spread": spread}


def _http_get_json(url: str, params: Optional[Dict[str, Any]] = None, tag: str = "") -> Optional[Dict[str, Any]]:
    try:
        resp = requests.get(url, params=params, headers=_HTTP_HEADERS, timeout=config.REQUEST_TIMEOUT)
        if resp.status_code != 200:
            if tag:
                print(f"[exchanges] {tag} HTTP {resp.status_code}")
            return None
        data = resp.json()
        return data if isinstance(data, dict) else None
    except Exception as exc:
        if tag:
            print(f"[exchanges] {tag} error ({type(exc).__name__})")
        return None


def _split_team_tail(tail: str) -> Tuple[str, str]:
    t = str(tail or "").upper().strip()
    for a_code in _KNOWN_CODES:
        if t.startswith(a_code):
            rem = t[len(a_code):]
            if rem in _KNOWN_CODES:
                na, nh = config.normalize_team(abbr=a_code), config.normalize_team(abbr=rem)
                if na and nh and na != nh:
                    return (na, nh)
    return ("", "")


def _extract_kalshi_event_meta(event: Dict[str, Any]) -> Tuple[str, str, str]:
    ticker = str(event.get("event_ticker") or "").upper()
    m = re.search(r"-(\d{2})([A-Z]{3})(\d{2})([A-Z]+)$", ticker)
    if not m:
        return ("", "", "")
    mm = _MONTHS.get(m.group(2))
    if not mm:
        return ("", "", "")
    date_et = f"20{m.group(1)}-{mm}-{m.group(3)}"
    away, home = _split_team_tail(m.group(4))
    if away and home:
        return (date_et, away, home)
    title = str(event.get("title") or "").lower()
    if " at " in title:
        p0, p1 = title.split(" at ", 1)
        a_n, h_n = config.normalize_team(name=p0.strip()), config.normalize_team(name=p1.strip())
        if a_n and h_n and a_n != h_n:
            return (date_et, a_n, h_n)
    return (date_et, "", "")


def _kalshi_fetch_series(series_ticker: str) -> List[Dict[str, Any]]:
    for base in _KALSHI_BASES:
        events: List[Dict[str, Any]] = []
        cursor = ""
        ok = False
        for _ in range(5):
            params: Dict[str, Any] = {"series_ticker": series_ticker, "status": "open", "with_nested_markets": "true", "limit": 200}
            if cursor:
                params["cursor"] = cursor
            payload = _http_get_json(f"{base}/events", params=params, tag=f"KAL:{series_ticker}")
            if payload is None:
                break
            ok = True
            batch = payload.get("events") or []
            if not isinstance(batch, list) or not batch:
                break
            events.extend(x for x in batch if isinstance(x, dict))
            cursor = str(payload.get("cursor") or "")
            if not cursor:
                break
        if ok:
            return events
    return []


def _kalshi_fees(market: Dict[str, Any], is_ml: bool) -> Tuple[float, float]:
    ftype = str(market.get("fee_type") or "").strip().lower()
    mult = espn_client.safe_float(market.get("fee_multiplier"))
    mult = 1.0 if (mult is None or mult <= 0.0) else float(mult)
    taker_c = config.KALSHI_TAKER_COEF * mult
    if ftype == "quadratic_with_maker_fees":
        maker_c = config.KALSHI_ML_MAKER_COEF * mult
    elif ftype == "quadratic":
        maker_c = 0.0
    else:
        maker_c = (config.KALSHI_ML_MAKER_COEF if is_ml else config.KALSHI_PROP_MAKER_COEF) * mult
    return (round(taker_c, 5), round(maker_c, 5))


def _kalshi_market_book(market: Dict[str, Any]) -> Optional[Dict[str, float]]:
    if str(market.get("status") or "active").lower() not in ("active", "open", "initialized", ""):
        return None
    return _normalize_book_pair(
        _valid_px(market.get("yes_bid_dollars")),
        _valid_px(market.get("yes_ask_dollars")),
        _valid_px(market.get("no_bid_dollars")),
        _valid_px(market.get("no_ask_dollars")),
    )


def _match_team_from_text(text: str, away: str, home: str) -> str:
    low = str(text or "").lower()
    a_full, h_full = config.TEAM_FULL_NAMES.get(away, "").lower(), config.TEAM_FULL_NAMES.get(home, "").lower()
    a_nick, h_nick = (a_full.split()[-1] if a_full else ""), (h_full.split()[-1] if h_full else "")
    a_city, h_city = (" ".join(a_full.split()[:-1]) if a_full else ""), (" ".join(h_full.split()[:-1]) if h_full else "")
    hit_a = bool((a_full and a_full in low) or (a_nick and a_nick in low) or (a_city and len(a_city) > 4 and a_city in low) or re.search(rf"\b{re.escape(away.lower())}\b", low))
    hit_h = bool((h_full and h_full in low) or (h_nick and h_nick in low) or (h_city and len(h_city) > 4 and h_city in low) or re.search(rf"\b{re.escape(home.lower())}\b", low))
    if hit_a and not hit_h:
        return away
    if hit_h and not hit_a:
        return home
    return ""


def _fetch_kalshi_slate(target_date_et: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}

    def _slot(away: str, home: str) -> Dict[str, Any]:
        return out.setdefault((away, home), {"ml": {}, "spreads": {}, "totals": {}})

    for ev in _kalshi_fetch_series(config.KALSHI_SERIES_ML):
        d_et, away, home = _extract_kalshi_event_meta(ev)
        if d_et != target_date_et or not away or not home:
            continue
        rec = _slot(away, home)
        for mk in ev.get("markets") or []:
            if not isinstance(mk, dict):
                continue
            book = _kalshi_market_book(mk)
            if not book:
                continue
            side_team = config.normalize_team(abbr=str(mk.get("ticker") or "").split("-")[-1].upper())
            if side_team not in (away, home):
                side_team = _match_team_from_text(str(mk.get("yes_sub_title") or ""), away, home)
            if side_team not in (away, home):
                continue
            t_fee, m_fee = _kalshi_fees(mk, is_ml=True)
            rec["ml"][side_team] = {**book, "taker_coef": t_fee, "maker_coef": m_fee, "ticker": str(mk.get("ticker") or "")}

    for ev in _kalshi_fetch_series(config.KALSHI_SERIES_SPREAD):
        d_et, away, home = _extract_kalshi_event_meta(ev)
        if d_et != target_date_et or not away or not home:
            continue
        rec = _slot(away, home)
        for mk in ev.get("markets") or []:
            if not isinstance(mk, dict):
                continue
            strike = espn_client.safe_float(mk.get("floor_strike"))
            if strike is None or strike <= 0.0 or abs((strike * 2) - round(strike * 2)) > 1e-4 or abs(strike - round(strike)) < 1e-4:
                continue
            strike = round(strike, 2)
            book = _kalshi_market_book(mk)
            if not book:
                continue
            fav_team = _match_team_from_text(str(mk.get("yes_sub_title") or mk.get("title") or ""), away, home)
            if not fav_team:
                m_t = re.search(r"-([A-Z]+)\d+$", str(mk.get("ticker") or "").upper())
                if m_t:
                    cand = config.normalize_team(abbr=m_t.group(1))
                    if cand in (away, home):
                        fav_team = cand
            if fav_team not in (away, home):
                continue
            t_fee, m_fee = _kalshi_fees(mk, is_ml=False)
            rec["spreads"][(fav_team, round(-strike, 2))] = {**book, "taker_coef": t_fee, "maker_coef": m_fee, "ticker": str(mk.get("ticker") or "")}

    for ev in _kalshi_fetch_series(config.KALSHI_SERIES_TOTAL):
        d_et, away, home = _extract_kalshi_event_meta(ev)
        if d_et != target_date_et or not away or not home:
            continue
        rec = _slot(away, home)
        for mk in ev.get("markets") or []:
            if not isinstance(mk, dict):
                continue
            strike = espn_client.safe_float(mk.get("floor_strike"))
            if strike is None or not (3.5 <= strike <= 10.5) or abs(strike - round(strike)) < 1e-4:
                continue
            strike = round(strike, 2)
            book = _kalshi_market_book(mk)
            if not book:
                continue
            t_fee, m_fee = _kalshi_fees(mk, is_ml=False)
            rec["totals"][strike] = {**book, "taker_coef": t_fee, "maker_coef": m_fee, "ticker": str(mk.get("ticker") or "")}
    return out


def _pmus_parse_event_key(ev: Dict[str, Any]) -> Tuple[str, str, str, str]:
    slug = str(ev.get("slug") or "")
    away = home = d_str = ""
    m = re.match(r"^nhl-([a-z0-9]+)-([a-z0-9]+)-(\d{4}-\d{2}-\d{2})", slug.lower())
    if m:
        away, home, d_str = config.normalize_team(abbr=m.group(1)), config.normalize_team(abbr=m.group(2)), m.group(3)
    if not (away and home):
        title = str(ev.get("title") or "").lower()
        for sep in (" at ", " vs. ", " vs "):
            if sep in title:
                p0, p1 = title.split(sep, 1)
                a_n, h_n = config.normalize_team(name=p0.strip()), config.normalize_team(name=p1.strip())
                if a_n and h_n and a_n != h_n:
                    away, home = a_n, h_n
                    break
    st = ev.get("startTime") or ev.get("gameStartTime") or ev.get("eventDate")
    if st:
        try:
            dt = datetime.fromisoformat(str(st).replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC_ZONE)
            d_str = dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")
        except Exception:
            pass
    return (d_str, away, home, slug)


def _pmus_fetch_bbo(slug: str) -> Optional[Dict[str, float]]:
    time.sleep(0.06)
    data = _http_get_json(f"{config.PMUS_API_BASE}/v1/markets/{slug}/bbo", tag="")
    if not data:
        return None
    md = data.get("marketData") if isinstance(data.get("marketData"), dict) else data
    return _normalize_book_pair(_valid_px(md.get("bestBid")), _valid_px(md.get("bestAsk")), None, None)


def _pmus_collect_markets(payload: Dict[str, Any]) -> List[Dict[str, Any]]:
    found: List[Dict[str, Any]] = []
    seen = set()

    def _walk(node: Any) -> None:
        if isinstance(node, dict):
            if node.get("slug") and (node.get("sportsMarketType") or node.get("sportsMarketTypeV2") or node.get("question") or node.get("title")):
                sl = str(node["slug"])
                if sl not in seen:
                    seen.add(sl)
                    found.append(node)
            for k in ("markets", "marketGroups", "groups", "event"):
                if k in node:
                    _walk(node[k])
        elif isinstance(node, list):
            for x in node:
                _walk(x)

    _walk(payload)
    return found


def _pmus_fee_coef(mk: Dict[str, Any]) -> float:
    f = espn_client.safe_float(mk.get("feeCoefficient"))
    return float(f) if (f is not None and 0.0 <= f <= 0.25) else float(config.PMUS_TAKER_COEF)


def _fetch_pmus_slate(target_date_et: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    out: Dict[Tuple[str, str], Dict[str, Any]] = {}
    listing = _http_get_json(
        f"{config.PMUS_API_BASE}/v2/leagues/nhl/events",
        params={"limit": 500, "active": "true", "closed": "false"},
        tag="PMUS:events",
    )
    if not listing:
        return out
    raw_events = listing.get("events") or listing.get("data") or []
    if not isinstance(raw_events, list):
        print(f"[exchanges] PMUS unexpected events payload keys={list(listing.keys())}")
        return out

    matched: List[Tuple[str, str, str]] = []
    for ev in raw_events:
        if not isinstance(ev, dict):
            continue
        d_et, away, home, slug = _pmus_parse_event_key(ev)
        if d_et == target_date_et and away and home and slug:
            matched.append((away, home, slug))
    if not matched:
        print(f"[exchanges] PMUS listing={len(raw_events)}, matched_date={target_date_et}: 0")
        return out

    candidates: List[Tuple[str, str, str, str, Any, float, str]] = []
    logged_samples = set()
    for away, home, ev_slug in matched:
        time.sleep(0.06)
        ev_data = _http_get_json(f"{config.PMUS_API_BASE}/v1/events/slug/{ev_slug}", params={"groups": "true"}, tag="")
        if not ev_data:
            continue
        for mk in _pmus_collect_markets(ev_data):
            if mk.get("closed") is True or mk.get("active") is False:
                continue
            q = str(mk.get("question") or mk.get("title") or "").strip()
            q_low = q.lower()
            mk_slug = str(mk.get("slug") or "")
            if not mk_slug:
                continue
            sl_low = mk_slug.lower()
            smt = str(mk.get("sportsMarketType") or mk.get("sportsMarketTypeV2") or mk.get("marketType") or "").lower()
            if any(tok in q_low or tok in smt for tok in _BAD_PROP_TOKENS):
                continue

            t_fee = _pmus_fee_coef(mk)
            sides = mk.get("marketSides") or []
            s0_desc = str(sides[0].get("description") or "") if (isinstance(sides, list) and sides and isinstance(sides[0], dict)) else ""
            s0_low = s0_desc.lower()
            line_v = espn_client.safe_float(mk.get("line"))
            is_no_line = line_v is None or abs(line_v) < 1e-6

            # Moneyline: accept aec-nhl- or explicit moneyline type (reject spread/total/prop)
            is_ml_slug = sl_low.startswith("aec-nhl-") or ("moneyline" in smt and "spread" not in smt and "total" not in smt)
            # Spread: strict asc-nhl- prefix (full-game puck line)
            is_sp_slug = sl_low.startswith("asc-nhl-")
            # Total: strict tsc-nhl- prefix (NEVER atc-/astatc- team-total props!)
            is_tt_slug = sl_low.startswith("tsc-nhl-")

            if is_ml_slug and is_no_line and not (is_sp_slug or is_tt_slug):
                yes_team = _match_team_from_text(s0_desc or q, away, home)
                if yes_team in (away, home):
                    candidates.append((away, home, "ml", yes_team, None, t_fee, mk_slug))
                    if "ml" not in logged_samples:
                        logged_samples.add("ml")
                        print(f"[exchanges] PMUS ML sample: {mk_slug} | smt={smt} | {q[:55]}")
            elif is_sp_slug and line_v is not None and abs(line_v) >= 0.5 and abs(line_v - round(line_v)) > 1e-4:
                yes_team = _match_team_from_text(s0_desc or q, away, home)
                m_ln = re.search(r"([+-]\d+\.5)", s0_desc or q)
                sp_ln = espn_client.safe_float(m_ln.group(1)) if m_ln else (-abs(line_v) if line_v > 0 else line_v)
                if yes_team in (away, home) and sp_ln is not None and sp_ln < 0:
                    candidates.append((away, home, "spread", yes_team, round(sp_ln, 2), t_fee, mk_slug))
                    if "spread" not in logged_samples:
                        logged_samples.add("spread")
                        print(f"[exchanges] PMUS SPREAD sample: {mk_slug} | smt={smt} | {q[:55]}")
            elif is_tt_slug and line_v is not None and 3.5 <= line_v <= 10.5 and abs(line_v - round(line_v)) > 1e-4:
                if "under" in s0_low and "over" not in s0_low:
                    continue
                if "team" in smt or _match_team_from_text(q, away, home):
                    continue
                candidates.append((away, home, "total", "OVER", round(line_v, 2), t_fee, mk_slug))
                if "total" not in logged_samples:
                    logged_samples.add("total")
                    print(f"[exchanges] PMUS TOTAL sample: {mk_slug} | smt={smt} | {q[:55]}")

    if not candidates:
        print(f"[exchanges] PMUS matched={len(matched)}, parsed_candidates=0")
        return out

    bbo_map: Dict[str, Dict[str, float]] = {}
    unique_slugs = list(dict.fromkeys(c[6] for c in candidates))
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_pmus_fetch_bbo, sl): sl for sl in unique_slugs}
        for fut in as_completed(futs):
            sl = futs[fut]
            try:
                res = fut.result()
                if res:
                    bbo_map[sl] = res
            except Exception:
                continue

    for away, home, kind, key_a, line_v, t_fee, mk_slug in candidates:
        book = bbo_map.get(mk_slug)
        if not book:
            continue
        if kind == "total" and line_v in (5.5, 6.5) and not (0.20 <= book["yes_mid"] <= 0.80):
            print(f"[exchanges] PMUS dropped out-of-range total {mk_slug} mid={book['yes_mid']:.2f}")
            continue
        rec = out.setdefault((away, home), {"ml": {}, "spreads": {}, "totals": {}})
        payload = {**book, "taker_coef": t_fee, "maker_coef": config.PMUS_MAKER_COEF, "ticker": mk_slug}
        if kind == "ml":
            rec["ml"][key_a] = payload
        elif kind == "spread" and line_v is not None:
            rec["spreads"][(key_a, line_v)] = payload
        elif kind == "total" and line_v is not None:
            rec["totals"][line_v] = payload
    print(f"[exchanges] PMUS matched={len(matched)}, cands={len(candidates)}, bbo_ok={len(bbo_map)}")
    return out


def _cross_venue_sanity_filter(kal_data: Dict[Tuple[str, str], Dict[str, Any]], pm_data: Dict[Tuple[str, str], Dict[str, Any]]) -> None:
    """Drop any PMUS market diverging >20c from Kalshi's same-strike midpoint."""
    for k, pd_g in pm_data.items():
        kd_g = kal_data.get(k) or kal_data.get((k[1], k[0])) or {}
        if not kd_g:
            continue
        for ln in list((pd_g.get("totals") or {}).keys()):
            kq = (kd_g.get("totals") or {}).get(ln)
            pq = pd_g["totals"][ln]
            if kq and abs(pq["yes_mid"] - kq["yes_mid"]) > 0.20:
                print(f"[exchanges] Dropped mismatched PMUS total {k} {ln}: PMUS={pq['yes_mid']:.2f} vs KAL={kq['yes_mid']:.2f}")
                del pd_g["totals"][ln]
        for sk in list((pd_g.get("spreads") or {}).keys()):
            kq = (kd_g.get("spreads") or {}).get(sk)
            pq = pd_g["spreads"][sk]
            if kq and abs(pq["yes_mid"] - kq["yes_mid"]) > 0.20:
                print(f"[exchanges] Dropped mismatched PMUS spread {k} {sk}: PMUS={pq['yes_mid']:.2f} vs KAL={kq['yes_mid']:.2f}")
                del pd_g["spreads"][sk]


def fetch_exchange_quotes(target_date_et: str) -> Dict[Tuple[str, str], Dict[str, Any]]:
    config.ensure_directories()
    combined: Dict[Tuple[str, str], Dict[str, Any]] = {}
    kal_data: Dict[Tuple[str, str], Dict[str, Any]] = {}
    pm_data: Dict[Tuple[str, str], Dict[str, Any]] = {}
    try:
        kal_data = _fetch_kalshi_slate(target_date_et)
    except Exception as exc:
        print(f"[exchanges] Kalshi skipped ({type(exc).__name__}).")
    try:
        pm_data = _fetch_pmus_slate(target_date_et)
    except Exception as exc:
        print(f"[exchanges] Polymarket US skipped ({type(exc).__name__}).")

    _cross_venue_sanity_filter(kal_data, pm_data)

    snap_rows: List[Dict[str, Any]] = []
    for k in sorted(set(kal_data.keys()) | set(pm_data.keys())):
        combined[k] = {"KAL": kal_data.get(k, {}), "PMUS": pm_data.get(k, {})}
        for venue, vdata in (("KAL", kal_data.get(k, {})), ("PMUS", pm_data.get(k, {}))):
            for team_s, q in (vdata.get("ml") or {}).items():
                snap_rows.append({"date_et": target_date_et, "away_team": k[0], "home_team": k[1], "venue": venue, "market": "ML", "line": 0.0, "selection": team_s, "yes_bid": q["yes_bid"], "yes_ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            for (team_s, ln), q in (vdata.get("spreads") or {}).items():
                snap_rows.append({"date_et": target_date_et, "away_team": k[0], "home_team": k[1], "venue": venue, "market": "SPREAD", "line": ln, "selection": team_s, "yes_bid": q["yes_bid"], "yes_ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            for ln, q in (vdata.get("totals") or {}).items():
                snap_rows.append({"date_et": target_date_et, "away_team": k[0], "home_team": k[1], "venue": venue, "market": "TOTAL", "line": ln, "selection": "OVER", "yes_bid": q["yes_bid"], "yes_ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
    if snap_rows:
        pd.DataFrame(snap_rows).to_csv(config.EXCHANGE_QUOTES_CSV, index=False)

    print(f"[exchanges] {target_date_et}: Kalshi={len(kal_data)} game(s), Polymarket US={len(pm_data)} game(s).")
    return combined
```


================================================================================
FILE: goalies.py
================================================================================

```python
from __future__ import annotations

import json
import re
import unicodedata
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import config

ET_ZONE = ZoneInfo(config.TZ_ET)
UTC_ZONE = ZoneInfo("UTC")

LEAGUE_AVG_SV_PCT = 0.902
REPLACEMENT_SV_PCT = 0.896
REPLACEMENT_GSAX_60 = -0.10
ROOKIE_FULL_VET_SEC = 54000.0      # 15 full NHL starts transitions smoothly to league-avg prior

AVG_SHOTS_FACED = 29.5
AVG_B2B_BACKUP_PENALTY = 0.036     # Fallback matched to learned def_is_b2b (~0.0127 / 0.35)

# Responsive multi-season Bayesian shrinkage (K = 25 starts)
GOALIE_GSAX_PRIOR_SEC = 90000.0    # 1,500 minutes = 25 full starts
GOALIE_SV_PRIOR_SHOTS = 750.0      # ~25 starts of shots

MP_CURRENT_SEASON = config.CURRENT_SEASON - 1
SEASON_WEIGHTS = {
    MP_CURRENT_SEASON: 1.00,
    MP_CURRENT_SEASON - 1: 0.40,
    MP_CURRENT_SEASON - 2: 0.15,
}

DFO_STATUS_RANK = {
    "Confirmed": 3,
    "Likely": 2,
    "Unconfirmed": 1,
}


def _norm_name(name: Any) -> str:
    if name is None:
        return ""
    s = str(name).strip()
    if not s or s.lower() in {"nan", "<na>", "none", "null", "tbd"}:
        return ""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode("ascii")
    s = re.sub(r"[^a-zA-Z\s]", " ", s).lower()
    return " ".join(s.split())


def _last_name(norm_name: str) -> str:
    parts = norm_name.split()
    return parts[-1] if parts else ""


def _first_initial(norm_name: str) -> str:
    parts = norm_name.split()
    return parts[0][0] if parts and parts[0] else ""


def _short_goalie_name(full_name: str) -> str:
    parts = str(full_name).strip().split()
    if len(parts) >= 2:
        return f"{parts[0][0]}. {' '.join(parts[1:])}"
    return str(full_name).strip()


def _walk_json_for_matchups(node: Any, out: List[Dict[str, Any]]) -> None:
    if isinstance(node, dict):
        keys_l = {str(k).lower(): k for k in node.keys()}
        has_home = any(k in keys_l for k in ("homegoaliename", "homegoalie", "home_goalie"))
        has_away = any(k in keys_l for k in ("awaygoaliename", "awaygoalie", "away_goalie"))
        if has_home and has_away:
            out.append(node)
        for v in node.values():
            _walk_json_for_matchups(v, out)
    elif isinstance(node, list):
        for item in node:
            _walk_json_for_matchups(item, out)


def _norm_dfo_status(raw_status: Any, confirmed_flag: Any = None) -> str:
    if confirmed_flag is True:
        return "Confirmed"
    s = str(raw_status or "").strip().lower()
    if "unconfirm" in s or "not confirm" in s:
        return "Unconfirmed"
    if "confirm" in s:
        return "Confirmed"
    if "likely" in s or "expect" in s or "prob" in s:
        return "Likely"
    return "Unconfirmed"


def _extract_dfo_et_date(m_obj: Dict[str, Any]) -> str:
    for key in ("dateUtc", "startTime", "gameDate", "date", "dateTime", "commenceTime"):
        raw = m_obj.get(key)
        if not raw:
            continue
        s = str(raw).strip()
        if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
            return s
        try:
            dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=UTC_ZONE)
            return dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")
        except Exception:
            continue
    return ""


def fetch_dailyfaceoff_goalies(target_date_et: Optional[str] = None) -> Dict[str, Dict[str, str]]:
    result: Dict[str, Dict[str, str]] = {}
    try:
        resp = requests.get(
            config.DAILYFACEOFF_GOALIES_URL,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/129.0.0.0 Safari/537.36"
                ),
                "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            },
            timeout=10,
        )
        if resp.status_code != 200 or "__NEXT_DATA__" not in resp.text:
            return result

        m = re.search(
            r'<script id="__NEXT_DATA__"[^>]*>(.*?)</script>',
            resp.text,
            flags=re.DOTALL,
        )
        if not m:
            return result
        payload = json.loads(m.group(1))
        matchups: List[Dict[str, Any]] = []
        _walk_json_for_matchups(payload, matchups)

        for m_obj in matchups:
            if target_date_et:
                m_date = _extract_dfo_et_date(m_obj)
                if m_date and m_date != str(target_date_et):
                    continue

            h_team = config.normalize_team(
                abbr=m_obj.get("homeTeamSlug") or m_obj.get("homeTeamAbbreviation"),
                name=m_obj.get("homeTeamName") or m_obj.get("homeTeamSlug"),
            )
            a_team = config.normalize_team(
                abbr=m_obj.get("awayTeamSlug") or m_obj.get("awayTeamAbbreviation"),
                name=m_obj.get("awayTeamName") or m_obj.get("awayTeamSlug"),
            )

            h_g = m_obj.get("homeGoalieName") or (
                (m_obj.get("homeGoalie") or {}).get("name")
                if isinstance(m_obj.get("homeGoalie"), dict)
                else ""
            )
            a_g = m_obj.get("awayGoalieName") or (
                (m_obj.get("awayGoalie") or {}).get("name")
                if isinstance(m_obj.get("awayGoalie"), dict)
                else ""
            )

            h_st = _norm_dfo_status(
                m_obj.get("homeNewsStrengthName") or m_obj.get("homeGoalieStatus"),
                m_obj.get("homeGoalieConfirmed"),
            )
            a_st = _norm_dfo_status(
                m_obj.get("awayNewsStrengthName") or m_obj.get("awayGoalieStatus"),
                m_obj.get("awayGoalieConfirmed"),
            )

            for team_k, g_name, g_st in ((h_team, h_g, h_st), (a_team, a_g, a_st)):
                if not team_k or not g_name:
                    continue
                clean_g = str(g_name).strip()
                if clean_g.lower() in {"tbd", "none", "nan", ""}:
                    continue
                prev = result.get(team_k)
                if prev is not None and DFO_STATUS_RANK.get(g_st, 0) < DFO_STATUS_RANK.get(prev["status"], 0):
                    continue
                result[team_k] = {
                    "name": clean_g,
                    "status": g_st,
                    "source": "DailyFaceoff",
                }

        if result:
            print(f"[goalies] DailyFaceoff matched {len(result)} team goalie assignments.")
    except Exception as exc:
        print(f"[goalies] DailyFaceoff skipped ({exc}); using ESPN probables & logs.")
    return result


def _load_moneypuck_goalie_map() -> Dict[Tuple[str, str], Dict[str, float]]:
    out: Dict[Tuple[str, str], Dict[str, float]] = {}
    if not config.MONEYPUCK_GOALIES_CSV.exists():
        return out
    try:
        df = pd.read_csv(config.MONEYPUCK_GOALIES_CSV)
    except Exception:
        return out
    if df.empty:
        return out

    df["n_norm"] = df["name"].apply(_norm_name)
    df = df[df["n_norm"] != ""].copy()

    by_name: Dict[str, Dict[str, float]] = {}
    teams_for_name: Dict[str, set] = {}

    for _, r in df.iterrows():
        n_norm = str(r["n_norm"])
        team = str(r.get("team_norm") or "")
        szn = int(r.get("mp_season", MP_CURRENT_SEASON))
        w = SEASON_WEIGHTS.get(szn, 0.15)

        ice = float(r.get("icetime", 0.0)) * w
        gsax = float(r.get("gsax", 0.0)) * w
        ongoal = float(r.get("ongoal", 0.0)) * w
        goals = float(r.get("goals", 0.0)) * w

        agg = by_name.setdefault(
            n_norm, {"ice": 0.0, "gsax": 0.0, "ongoal": 0.0, "goals": 0.0}
        )
        agg["ice"] += ice
        agg["gsax"] += gsax
        agg["ongoal"] += ongoal
        agg["goals"] += goals
        if team:
            teams_for_name.setdefault(n_norm, set()).add(team)

    prior_hours = GOALIE_GSAX_PRIOR_SEC / 3600.0
    for n_norm, agg in by_name.items():
        # Smooth replacement-level prior for unproven rookies -> league-avg prior for veterans
        vet_blend = min(max(agg["ice"] / ROOKIE_FULL_VET_SEC, 0.0), 1.0)
        prior_gsax_60 = (1.0 - vet_blend) * REPLACEMENT_GSAX_60
        prior_sv = (1.0 - vet_blend) * REPLACEMENT_SV_PCT + vet_blend * LEAGUE_AVG_SV_PCT

        hours = (agg["ice"] + GOALIE_GSAX_PRIOR_SEC) / 3600.0
        shrunk_gsax_60 = float(
            np.clip((agg["gsax"] + prior_gsax_60 * prior_hours) / hours, -0.60, 0.60)
        )
        saves = max(0.0, agg["ongoal"] - agg["goals"])
        shrunk_sv = float(
            np.clip(
                (GOALIE_SV_PRIOR_SHOTS * prior_sv + saves)
                / (GOALIE_SV_PRIOR_SHOTS + agg["ongoal"]),
                0.870,
                0.925,
            )
        )
        prof = {
            "gsax_60": shrunk_gsax_60,
            "mp_sv_pct": shrunk_sv,
            "icetime": agg["ice"],
        }
        out[("*", n_norm)] = prof
        for tm in teams_for_name.get(n_norm, set()):
            out[(tm, n_norm)] = prof

    return out


def _lookup_mp_by_name(
    team: str, n_norm: str, mp_map: Dict[Tuple[str, str], Dict[str, float]]
) -> Optional[Dict[str, float]]:
    if not n_norm:
        return None
    if (team, n_norm) in mp_map:
        return mp_map[(team, n_norm)]
    if ("*", n_norm) in mp_map:
        return mp_map[("*", n_norm)]

    ln = _last_name(n_norm)
    fi = _first_initial(n_norm)

    team_matches = [
        mv
        for (mt, mn), mv in mp_map.items()
        if mt == team and _last_name(mn) == ln and (not fi or _first_initial(mn) == fi)
    ]
    if len(team_matches) == 1:
        return team_matches[0]

    global_matches = [
        mv
        for (mt, mn), mv in mp_map.items()
        if mt == "*" and _last_name(mn) == ln and (not fi or _first_initial(mn) == fi)
    ]
    if len(global_matches) == 1:
        return global_matches[0]

    return None


def _load_team_goalie_history(
    slate_dt: pd.Timestamp,
) -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Dict[str, float]]]:
    ranked_by_team: Dict[str, List[Dict[str, Any]]] = {}
    team_baseline: Dict[str, Dict[str, float]] = {}

    if not config.PLAYER_LOGS_CSV.exists():
        return ranked_by_team, team_baseline
    try:
        df = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str})
    except Exception:
        return ranked_by_team, team_baseline
    if df.empty:
        return ranked_by_team, team_baseline

    g = df[pd.to_numeric(df["is_goalie"], errors="coerce").fillna(0) == 1].copy()
    g["dt"] = pd.to_datetime(g["game_date_et"], errors="coerce")
    g = g.dropna(subset=["dt"])
    g = g[g["dt"] < slate_dt].copy()
    if g.empty:
        return ranked_by_team, team_baseline

    for col in ("goalie_sa", "goalie_saves", "goalie_ga", "toi_min"):
        g[col] = pd.to_numeric(g[col], errors="coerce").fillna(0.0)

    mp_map = _load_moneypuck_goalie_map()

    cutoff_60d = slate_dt - pd.Timedelta(days=60)
    recent_g = g[g["dt"] >= cutoff_60d].copy()
    if recent_g.empty:
        recent_g = g.copy()

    for team, tgrp in recent_g.groupby("team"):
        t_str = str(team)
        goalies_list: List[Dict[str, Any]] = []
        for aid, agrp in tgrp.groupby("athlete_id"):
            tail = agrp.sort_values("dt").tail(config.PLAYER_IMPACT_WINDOW)
            gp = int(len(tail))
            sa = float(tail["goalie_sa"].sum())
            saves = float(tail["goalie_saves"].sum())
            vet_b = min(gp / 15.0, 1.0)
            p_sv = (1.0 - vet_b) * REPLACEMENT_SV_PCT + vet_b * LEAGUE_AVG_SV_PCT
            shrunk_sv = (GOALIE_SV_PRIOR_SHOTS * p_sv + saves) / (
                GOALIE_SV_PRIOR_SHOTS + max(sa, 0.0)
            )
            full_name = str(tail.iloc[-1]["player_name"]).strip()
            n_norm = _norm_name(full_name)

            mp_info = _lookup_mp_by_name(t_str, n_norm, mp_map)
            gsax_60 = (
                float(mp_info["gsax_60"])
                if mp_info
                else (AVG_SHOTS_FACED * (shrunk_sv - LEAGUE_AVG_SV_PCT))
            )
            sv_val = float(mp_info["mp_sv_pct"]) if mp_info else float(shrunk_sv)
            goalies_list.append(
                {
                    "athlete_id": str(aid),
                    "name": full_name,
                    "name_norm": n_norm,
                    "gp": gp,
                    "total_sa": sa,
                    "sv_pct": sv_val,
                    "gsax_60": gsax_60,
                    "last_dt": tail["dt"].max(),
                    "last_toi": float(tail.iloc[-1]["toi_min"]),
                }
            )

        goalies_list.sort(key=lambda x: (x["total_sa"], x["gp"]), reverse=True)
        ranked_by_team[t_str] = goalies_list

        ordered_gids = (
            tgrp.sort_values(["dt", "game_id"])["game_id"]
            .drop_duplicates()
            .tail(10)
            .tolist()
        )
        t10 = tgrp[tgrp["game_id"].isin(ordered_gids)]
        tot_sa_10 = float(t10["goalie_sa"].sum())
        if tot_sa_10 > 0:
            by_g = {x["athlete_id"]: x for x in goalies_list}
            w_gsax = 0.0
            w_sv = 0.0
            for _, gr in t10.iterrows():
                w = float(gr["goalie_sa"]) / tot_sa_10
                prof = by_g.get(str(gr["athlete_id"]))
                if prof:
                    w_gsax += w * prof["gsax_60"]
                    w_sv += w * prof["sv_pct"]
                else:
                    w_sv += w * REPLACEMENT_SV_PCT
            team_baseline[t_str] = {"base_gsax_60": w_gsax, "base_sv_pct": w_sv}
        elif goalies_list:
            team_baseline[t_str] = {
                "base_gsax_60": goalies_list[0]["gsax_60"],
                "base_sv_pct": goalies_list[0]["sv_pct"],
            }
        else:
            team_baseline[t_str] = {"base_gsax_60": 0.0, "base_sv_pct": LEAGUE_AVG_SV_PCT}

    return ranked_by_team, team_baseline


def _lookup_goalie_profile(
    team: str,
    goalie_name: str,
    goalie_id: str,
    ranked_goalies: List[Dict[str, Any]],
    mp_map: Dict[Tuple[str, str], Dict[str, float]],
) -> Dict[str, Any]:
    if goalie_id:
        for g in ranked_goalies:
            if g["athlete_id"] == str(goalie_id):
                return g

    n_norm = _norm_name(goalie_name)
    if n_norm:
        for g in ranked_goalies:
            if g["name_norm"] == n_norm:
                return g
        ln = _last_name(n_norm)
        fi = _first_initial(n_norm)
        ln_matches = [
            g
            for g in ranked_goalies
            if _last_name(g["name_norm"]) == ln
            and (not fi or _first_initial(g["name_norm"]) == fi)
        ]
        if len(ln_matches) == 1:
            return ln_matches[0]

        mp_info = _lookup_mp_by_name(team, n_norm, mp_map)
        if mp_info:
            return {
                "athlete_id": goalie_id,
                "name": goalie_name,
                "name_norm": n_norm,
                "sv_pct": float(mp_info["mp_sv_pct"]),
                "gsax_60": float(mp_info["gsax_60"]),
                "last_dt": pd.NaT,
                "last_toi": 0.0,
            }

    # Unproven NHL debut / call-up uses replacement-level prior
    return {
        "athlete_id": goalie_id,
        "name": goalie_name or "Projected Starter",
        "name_norm": n_norm,
        "sv_pct": REPLACEMENT_SV_PCT,
        "gsax_60": REPLACEMENT_GSAX_60,
        "last_dt": pd.NaT,
        "last_toi": 0.0,
    }


def resolve_slate_goalies(
    slate_df: pd.DataFrame,
    slate_date_et: str,
    inj_report: Dict[str, Dict[str, Any]],
    use_dailyfaceoff: bool = True,
    model_b2b_def_effect: float = AVG_B2B_BACKUP_PENALTY,
) -> Dict[str, Dict[str, Any]]:
    slate_dt = pd.to_datetime(slate_date_et)
    ranked_by_team, team_baseline = _load_team_goalie_history(slate_dt)
    mp_map = _load_moneypuck_goalie_map()
    dfo_map = fetch_dailyfaceoff_goalies(target_date_et=slate_date_et) if use_dailyfaceoff else {}
    b2b_offset = float(np.clip(model_b2b_def_effect, 0.0, 0.15))

    out_goalies_by_team: Dict[str, set] = {}
    for team, rep in (inj_report or {}).items():
        s = set()
        for item in rep.get("items") or []:
            if item.get("is_out") and str(item.get("position", "")).upper() == "G":
                s.add(_norm_name(item.get("player_name")))
        out_goalies_by_team[team] = s

    assignments: Dict[str, Dict[str, Any]] = {}

    for _, row in slate_df.iterrows():
        for side in ("away", "home"):
            team = str(row[f"{side}_team"])
            is_b2b = bool(float(row.get(f"{side}_is_b2b", 0.0)) >= 0.5)
            ranked = ranked_by_team.get(team, [])
            out_set = out_goalies_by_team.get(team, set())
            healthy_ranked = [g for g in ranked if g["name_norm"] not in out_set]
            pool = healthy_ranked if healthy_ranked else ranked

            starter_1 = pool[0] if len(pool) >= 1 else None
            backup_2 = pool[1] if len(pool) >= 2 else None

            espn_name = str(row.get(f"{side}_probable_goalie") or "").strip()
            if espn_name.lower() in {"nan", "<na>", "none", "null"}:
                espn_name = ""
            espn_id = str(row.get(f"{side}_probable_goalie_id") or "").strip()
            if espn_id.lower() in {"nan", "<na>", "none", "null"}:
                espn_id = ""
            espn_status = str(row.get(f"{side}_probable_status") or "Probable").strip()

            dfo_entry = dfo_map.get(team)
            chosen_name = ""
            chosen_id = ""
            chosen_status = "Projected"
            chosen_source = "Logs"

            if dfo_entry and dfo_entry["status"] in ("Confirmed", "Likely"):
                chosen_name = dfo_entry["name"]
                chosen_status = dfo_entry["status"]
                chosen_source = "DailyFaceoff"
            elif espn_name:
                chosen_name = espn_name
                chosen_id = espn_id
                chosen_status = espn_status
                chosen_source = "ESPN"
            elif dfo_entry and dfo_entry.get("name"):
                chosen_name = dfo_entry["name"]
                chosen_status = "Probable"
                chosen_source = "DailyFaceoff"
            elif pool:
                played_yesterday = False
                if starter_1 and pd.notna(starter_1.get("last_dt")):
                    played_yesterday = (
                        (slate_dt - starter_1["last_dt"]).days == 1
                        and starter_1.get("last_toi", 0.0) >= 30.0
                    )
                if (is_b2b or played_yesterday) and backup_2 is not None:
                    chosen_name = backup_2["name"]
                    chosen_id = backup_2["athlete_id"]
                    chosen_status = "Proj B2B"
                else:
                    chosen_name = starter_1["name"]  # type: ignore[index]
                    chosen_id = starter_1["athlete_id"]  # type: ignore[index]
                    chosen_status = "Projected"
                chosen_source = "Logs"

            prof = _lookup_goalie_profile(team, chosen_name, chosen_id, ranked, mp_map)
            base = team_baseline.get(team, {"base_gsax_60": 0.0, "base_sv_pct": LEAGUE_AVG_SV_PCT})

            gsax_diff = float(base["base_gsax_60"] - prof["gsax_60"])
            sv_diff_goals = AVG_SHOTS_FACED * float(base["base_sv_pct"] - prof["sv_pct"])
            raw_adj = 0.70 * (0.70 * gsax_diff + 0.30 * sv_diff_goals)

            goalie_ga_adj_raw = round(
                float(np.clip(raw_adj, -0.24, config.MAX_GOALIE_MATCHUP_ADJ)), 3
            )

            # Dynamically cancel only the exact def_is_b2b penalty learned by Unified Goal Ridge
            side_adj = raw_adj - (b2b_offset if is_b2b else 0.0)
            goalie_ga_adj = round(
                float(np.clip(side_adj, -0.24, config.MAX_GOALIE_MATCHUP_ADJ)), 3
            )

            short_nm = _short_goalie_name(prof["name"] or chosen_name)
            st_icon = (
                "✅"
                if chosen_status == "Confirmed"
                else ("🟡" if chosen_status in ("Likely", "Probable") else "🔄")
            )
            assignments[team] = {
                "team": team,
                "goalie_name": prof["name"] or chosen_name,
                "goalie_short": short_nm,
                "goalie_status": chosen_status,
                "status_icon": st_icon,
                "goalie_source": chosen_source,
                "goalie_sv_pct": round(float(prof["sv_pct"]), 3),
                "goalie_gsax_60": round(float(prof["gsax_60"]), 2),
                "goalie_ga_adj": goalie_ga_adj,
                "goalie_ga_adj_raw": goalie_ga_adj_raw,
                "is_b2b": is_b2b,
            }

    return assignments
```


================================================================================
FILE: injuries.py
================================================================================

```python
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config
import espn_client

ET_ZONE = ZoneInfo(config.TZ_ET)

OUT_STATUS_TOKENS = {
    "out",
    "doubtful",
    "injured reserve",
    "ir",
    "ir-lt",
    "ltir",
    "suspended",
    "suspension",
}
NON_OUT_STATUS_TOKENS = {
    "questionable",
    "day-to-day",
    "day to day",
    "probable",
    "active",
}
OUT_TYPE_NAMES = {
    "INJURY_STATUS_OUT",
    "INJURY_STATUS_DOUBTFUL",
    "INJURY_STATUS_IR",
    "INJURY_STATUS_SUSPENDED",
}
OUT_FANTASY_CODES = {"OUT", "IR", "IR-LT", "LTIR", "SUSP", "D"}

LEAGUE_REPLACEMENT_OFF_PER_MIN = 0.014
LEAGUE_GOALIE_SV_PCT = 0.902
DEFAULT_BACKUP_SV_PCT = 0.892
AVG_SHOTS_PER_GAME = 29.5
GHOST_TEAM_GAMES_MISSED = 13
DISPLAY_MIN_IMPACT = 0.04


def _extract_athlete_id(athlete_obj: Dict[str, Any]) -> str:
    aid = str(athlete_obj.get("id") or "").strip()
    if aid and aid.isdigit():
        return aid
    for lnk in athlete_obj.get("links") or []:
        if not isinstance(lnk, dict):
            continue
        href = str(lnk.get("href") or "")
        m = re.search(r"/id/(\d+)", href)
        if m:
            return m.group(1)
    return ""


def _classify_strict_status(entry: Dict[str, Any]) -> Tuple[str, bool]:
    """
    Strictly determine injury status from structured fields only.
    Never marks Day-To-Day or Questionable as Out from comment text.
    """
    raw_status = str(entry.get("status") or "").strip()
    type_obj = entry.get("type") or {}
    type_name = str(type_obj.get("name") or "").strip().upper()
    type_desc = str(type_obj.get("description") or "").strip()
    details = entry.get("details") or {}
    fantasy = details.get("fantasyStatus") or {}
    f_abbr = str(fantasy.get("abbreviation") or "").strip().upper()

    norm_status = raw_status.lower()
    norm_type_desc = type_desc.lower()

    if norm_status in NON_OUT_STATUS_TOKENS or norm_type_desc in NON_OUT_STATUS_TOKENS:
        return (raw_status or type_desc or "Day-To-Day", False)

    is_out = (
        norm_status in OUT_STATUS_TOKENS
        or norm_type_desc in OUT_STATUS_TOKENS
        or type_name in OUT_TYPE_NAMES
        or f_abbr in OUT_FANTASY_CODES
    )
    label = raw_status or type_desc or f_abbr or "Unknown"
    return (label, bool(is_out))


def fetch_espn_injuries() -> List[Dict[str, Any]]:
    payload = espn_client.fetch_json(config.ESPN_INJURIES_URL)
    if not payload or not isinstance(payload, dict):
        print("[injuries] Warning: ESPN /injuries returned empty or invalid payload.")
        return []

    records: List[Dict[str, Any]] = []
    team_blocks = payload.get("injuries") or []
    if not isinstance(team_blocks, list):
        print("[injuries] Warning: ESPN /injuries payload missing team list.")
        return records

    for block in team_blocks:
        if not isinstance(block, dict):
            continue
        block_team = block.get("team") or {}
        block_team_id = str(block_team.get("id") or block.get("id") or "")
        block_abbr = config.normalize_team(
            abbr=block_team.get("abbreviation"), team_id=block_team_id
        )

        for item in block.get("injuries") or []:
            if not isinstance(item, dict):
                continue
            athlete = item.get("athlete") or {}
            if not isinstance(athlete, dict):
                continue
            ath_team = athlete.get("team") or {}
            team_abbr = config.normalize_team(
                abbr=ath_team.get("abbreviation") or block_abbr,
                team_id=str(ath_team.get("id") or block_team_id),
            )
            if not team_abbr:
                continue

            name = str(
                athlete.get("displayName") or athlete.get("shortName") or ""
            ).strip()
            if not name:
                continue

            pos_raw = athlete.get("position")
            if isinstance(pos_raw, dict):
                pos = str(pos_raw.get("abbreviation") or pos_raw.get("name") or "").strip().upper()
            elif isinstance(pos_raw, str):
                pos = pos_raw.strip().upper()
            else:
                pos = ""

            aid = _extract_athlete_id(athlete)
            status_label, is_out = _classify_strict_status(item)

            details = item.get("details") or {}
            inj_type = str(details.get("type") or details.get("location") or "").strip()

            records.append(
                {
                    "team": team_abbr,
                    "athlete_id": aid,
                    "player_name": name,
                    "position": pos,
                    "status": status_label,
                    "is_out": is_out,
                    "injury_detail": inj_type,
                }
            )

    if not records:
        print("[injuries] Warning: ESPN /injuries parsed 0 injury records.")
    return records


def _load_recent_player_logs() -> pd.DataFrame:
    if not config.PLAYER_LOGS_CSV.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(
            config.PLAYER_LOGS_CSV,
            dtype={"game_id": str, "athlete_id": str},
        )
    except Exception:
        return pd.DataFrame()
    if df.empty:
        return df

    for col in (
        "toi_min",
        "goals",
        "assists",
        "sog",
        "blocked_shots",
        "sh_toi_min",
        "goalie_sa",
        "goalie_ga",
        "goalie_saves",
        "is_goalie",
        "starter",
    ):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    df["team"] = df["team"].astype(str)
    df["player_name_norm"] = df["player_name"].astype(str).str.strip().str.lower()
    df["dt"] = pd.to_datetime(df["game_date_et"], errors="coerce")
    df = df.dropna(subset=["dt"]).sort_values(["dt", "game_id"]).reset_index(drop=True)
    return df


def _team_replacement_rates(skaters_df: pd.DataFrame) -> Dict[str, float]:
    rates: Dict[str, float] = {}
    if skaters_df.empty:
        return rates

    for team, grp in skaters_df.groupby("team"):
        p_agg = (
            grp.groupby("athlete_id", as_index=False)
            .agg(
                gp=("game_id", "count"),
                toi=("toi_min", "mean"),
                g=("goals", "mean"),
                a=("assists", "mean"),
                sog=("sog", "mean"),
            )
        )
        p_agg = p_agg[p_agg["gp"] >= 3].copy()
        if len(p_agg) < 6:
            rates[str(team)] = LEAGUE_REPLACEMENT_OFF_PER_MIN
            continue
        cutoff = p_agg["toi"].quantile(0.45)
        depth = p_agg[p_agg["toi"] <= cutoff]
        tot_toi = float(depth["toi"].sum())
        if tot_toi <= 1.0:
            rates[str(team)] = LEAGUE_REPLACEMENT_OFF_PER_MIN
            continue
        raw_off = float(
            (0.45 * depth["g"] + 0.22 * depth["a"] + 0.015 * depth["sog"]).sum()
        )
        rates[str(team)] = float(np.clip(raw_off / tot_toi, 0.008, 0.020))
    return rates


def _team_goalie_profiles(
    goalies_df: pd.DataFrame, slate_dt: pd.Timestamp
) -> Dict[str, Dict[str, Any]]:
    profiles: Dict[str, Dict[str, Any]] = {}
    if goalies_df.empty:
        return profiles

    recent_cutoff = slate_dt - pd.Timedelta(days=45)
    recent = goalies_df[goalies_df["dt"] >= recent_cutoff].copy()
    if recent.empty:
        recent = goalies_df.copy()

    for team, grp in recent.groupby("team"):
        g_stats = []
        for aid, agrp in grp.groupby("athlete_id"):
            tail = agrp.sort_values("dt").tail(config.PLAYER_IMPACT_WINDOW)
            total_sa = float(tail["goalie_sa"].sum())
            total_saves = float(tail["goalie_saves"].sum())
            gp = int(len(tail))
            shrunk_sv = (250.0 * LEAGUE_GOALIE_SV_PCT + total_saves) / (
                250.0 + max(total_sa, 0.0)
            )
            g_stats.append(
                {
                    "athlete_id": str(aid),
                    "player_name": str(tail.iloc[-1]["player_name"]),
                    "gp": gp,
                    "total_sa": total_sa,
                    "shrunk_sv": float(shrunk_sv),
                }
            )
        g_stats.sort(key=lambda x: (x["total_sa"], x["gp"]), reverse=True)
        starter = g_stats[0] if len(g_stats) >= 1 else None
        backup = g_stats[1] if len(g_stats) >= 2 else None

        dropoff_goals = 0.0
        if starter and backup:
            dropoff_goals = AVG_SHOTS_PER_GAME * max(
                0.0, starter["shrunk_sv"] - backup["shrunk_sv"]
            )
        elif starter:
            dropoff_goals = AVG_SHOTS_PER_GAME * max(
                0.0, starter["shrunk_sv"] - DEFAULT_BACKUP_SV_PCT
            )

        profiles[str(team)] = {
            "starter": starter,
            "backup": backup,
            "dropoff_goals": float(np.clip(dropoff_goals, 0.0, 0.40)),
        }
    return profiles


def _games_missed_decay(games_missed: int) -> float:
    """
    Decay proportional to residual healthy production still in features.py
    (60% Season Baseline + 40% Trailing 10G):
      - 0-3 GP missed: ~85-100% still baked in -> 1.00
      - 4-6 GP missed: ~64-75% still baked in -> 0.80
      - 7-9 GP missed: ~45-55% still baked in -> 0.50
      - 10-12 GP missed: residual Season only  -> 0.25
      - 13+ GP missed: baked into team stats   -> 0.00
    """
    if games_missed <= 3:
        return 1.00
    if games_missed <= 6:
        return 0.80
    if games_missed <= 9:
        return 0.50
    if games_missed <= 12:
        return 0.25
    return 0.00


def compute_team_injury_report(
    slate_date_et: str,
    b2b_teams: Optional[Dict[str, bool]] = None,
) -> Dict[str, Dict[str, Any]]:
    """
    Compute strictly causal empirical skater & defenseman replacement adjustments
    from ESPN /injuries and trailing 15-game boxscores strictly prior to slate_date_et.
    Also logs key DTD/Questionable players (1+ GP missed) in `dtd_items` (unpenalized).
    """
    _ = b2b_teams
    slate_dt = pd.to_datetime(slate_date_et)
    raw_injuries = fetch_espn_injuries()
    logs = _load_recent_player_logs()
    if not logs.empty:
        logs = logs[logs["dt"] < slate_dt].copy()

    skaters_df = logs[logs["is_goalie"] == 0].copy() if not logs.empty else pd.DataFrame()
    goalies_df = logs[logs["is_goalie"] == 1].copy() if not logs.empty else pd.DataFrame()

    recent_90d = slate_dt - pd.Timedelta(days=90)
    recent_skaters = (
        skaters_df[skaters_df["dt"] >= recent_90d] if not skaters_df.empty else skaters_df
    )
    repl_rates = _team_replacement_rates(recent_skaters)
    goalie_profiles = _team_goalie_profiles(goalies_df, slate_dt)

    team_d_toi: Dict[str, float] = {}
    if not recent_skaters.empty:
        d_only = recent_skaters[recent_skaters["position"] == "D"]
        if not d_only.empty:
            team_d_toi = d_only.groupby("team")["toi_min"].mean().to_dict()

    team_game_dates: Dict[str, pd.Series] = {}
    if not logs.empty:
        tg = logs[["team", "game_id", "dt"]].drop_duplicates(subset=["team", "game_id"])
        for t, tgrp in tg.groupby("team"):
            team_game_dates[str(t)] = tgrp["dt"].sort_values().reset_index(drop=True)

    team_report: Dict[str, Dict[str, Any]] = {
        t: {
            "off_loss": 0.0,
            "def_loss": 0.0,
            "starter_out": False,
            "items": [],
            "display_items": [],
            "dtd_items": [],
        }
        for t in config.CANONICAL_TEAMS
    }

    for inj in raw_injuries:
        team = inj["team"]
        if team not in team_report:
            continue

        aid = inj["athlete_id"]
        pname_norm = inj["player_name"].strip().lower()
        is_out = bool(inj["is_out"])

        p_logs = pd.DataFrame()
        if not logs.empty:
            if aid:
                p_logs = logs[(logs["team"] == team) & (logs["athlete_id"] == aid)]
                if len(p_logs) < 3:
                    all_team_p = logs[logs["athlete_id"] == aid]
                    if len(all_team_p) > len(p_logs):
                        p_logs = all_team_p
            if p_logs.empty:
                p_logs = logs[(logs["team"] == team) & (logs["player_name_norm"] == pname_norm)]

        if not p_logs.empty:
            p_logs = p_logs.sort_values("dt")

        if p_logs.empty:
            days_inactive = 999
            games_missed = 999
            is_ghost = True
        else:
            last_played_dt = p_logs["dt"].max()
            days_inactive = int((slate_dt - last_played_dt).days)
            t_dates = team_game_dates.get(team)
            if t_dates is not None and not t_dates.empty:
                games_missed = int((t_dates > last_played_dt).sum())
                is_ghost = games_missed >= GHOST_TEAM_GAMES_MISSED
            else:
                games_missed = 0
                is_ghost = days_inactive > config.GHOST_PLAYER_DAYS

        off_imp = 0.0
        def_imp = 0.0
        display_imp = 0.0
        note = ""
        is_goalie_player = inj["position"] == "G"
        avg_toi_watch = 0.0

        if not p_logs.empty:
            tail_w = p_logs.tail(config.PLAYER_IMPACT_WINDOW)
            is_goalie_player = bool(is_goalie_player or tail_w["is_goalie"].mean() >= 0.5)
            avg_toi_watch = float(tail_w["toi_min"].mean())

        if is_out and not is_ghost and not p_logs.empty:
            tail = p_logs.tail(config.PLAYER_IMPACT_WINDOW)
            decay_w = _games_missed_decay(games_missed)

            if is_goalie_player:
                g_prof = goalie_profiles.get(team) or {}
                starter = g_prof.get("starter")
                is_starter = (
                    starter is not None
                    and (
                        (aid and starter["athlete_id"] == aid)
                        or starter["player_name"].strip().lower() == pname_norm
                    )
                )
                if is_starter:
                    team_report[team]["starter_out"] = True
                    display_imp = float(g_prof.get("dropoff_goals", 0.15))
                    note = f"Starter G out ({games_missed} GP ago)"
                else:
                    note = "Backup G"
            else:
                avg_toi = float(tail["toi_min"].mean())
                avg_g = float(tail["goals"].mean())
                avg_a = float(tail["assists"].mean())
                avg_sog = float(tail["sog"].mean())
                pos = str(inj["position"] or tail.iloc[-1]["position"] or "F").upper()

                repl_rate = repl_rates.get(team, LEAGUE_REPLACEMENT_OFF_PER_MIN)
                raw_off = 0.45 * avg_g + 0.22 * avg_a + 0.015 * avg_sog
                repl_off = avg_toi * repl_rate
                off_imp = float(np.clip(decay_w * 0.85 * max(0.0, raw_off - repl_off), 0.0, 0.28))

                if pos == "D":
                    avg_d = float(team_d_toi.get(team, 18.0))
                    if avg_toi > max(18.0, avg_d):
                        def_imp = float(np.clip(decay_w * 0.012 * (avg_toi - 17.5), 0.0, 0.12))

                display_imp = off_imp + def_imp
                note = f"{avg_toi:.1f}m TOI | {avg_g + avg_a:.2f} P/G ({games_missed} GP)"
        elif is_out and is_ghost:
            note = f"Baked In ({games_missed} GP out)"
        elif not is_out:
            note = f"{inj['status']} (unpenalized)"

        total_imp = round(display_imp, 3)
        entry = {
            "team": team,
            "player_name": inj["player_name"],
            "position": "G" if is_goalie_player else (inj["position"] or "F"),
            "status": inj["status"],
            "is_out": is_out,
            "is_ghost": is_ghost,
            "days_inactive": days_inactive,
            "games_missed": games_missed,
            "off_impact": round(off_imp, 3),
            "def_impact": round(def_imp, 3),
            "total_impact": total_imp,
            "note": note,
        }
        team_report[team]["items"].append(entry)

        if is_out and not is_ghost and total_imp >= DISPLAY_MIN_IMPACT:
            team_report[team]["display_items"].append(entry)
        elif (
            not is_out
            and not is_ghost
            and not p_logs.empty
            and games_missed >= 1
            and str(inj["status"]).lower() in {"day-to-day", "day to day", "questionable"}
            and (avg_toi_watch >= 17.0 or is_goalie_player)
        ):
            team_report[team]["dtd_items"].append(entry)

    for team, rep in team_report.items():
        raw_off = sum(x["off_impact"] for x in rep["items"] if x["is_out"] and not x["is_ghost"])
        raw_def = sum(x["def_impact"] for x in rep["items"] if x["is_out"] and not x["is_ghost"])
        rep["off_loss"] = round(float(min(raw_off, config.MAX_TEAM_INJURY_GOAL_CAP)), 3)
        rep["def_loss"] = round(float(min(raw_def, 0.35)), 3)
        rep["display_items"].sort(key=lambda x: x["total_impact"], reverse=True)
        rep["dtd_items"].sort(key=lambda x: x["games_missed"], reverse=True)

    return team_report
```


================================================================================
FILE: features.py
================================================================================

```python
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config

ET_ZONE = ZoneInfo(config.TZ_ET)

# League baseline priors for Empirical Bayes early-season shrinkage
PRIOR_GF = 3.00
PRIOR_GA = 3.00
PRIOR_XGF = 3.00
PRIOR_XGA = 3.00
PRIOR_HD_XGF = 1.02
PRIOR_HD_XGA = 1.02
PRIOR_SOG = 29.50
PRIOR_XG_PCT = 0.500
PRIOR_CORSI = 0.500
PRIOR_SH_PCT = 0.100
PRIOR_SV_PCT = 0.902
PRIOR_PP_PCT = 0.210
PRIOR_PK_PCT = 0.790
PRIOR_PPO = 3.00
PRIOR_PIM = 8.00

SEASON_SHRINK_GAMES = 4.0
SPECIAL_TEAMS_PRIOR_OPPS = 14.0
PRIOR_SEASON_CARRY_WEIGHT = 0.25
GOALIE_SV_PRIOR_SHOTS = 1200.0
GOALIE_EWMA_HALFLIFE_STARTS = 25.0

SIDE_FEATURE_COLS = [
    "att_sos_xgf_side",
    "att_sos_gf_side",
    "att_xg_pct_5v5_side",
    "att_corsi_5v5_side",
    "att_sh_pct_10g",
    "att_pp_pct_side",
    "att_ppo_f_side",
    "def_sos_xga_side",
    "def_sos_ga_side",
    "def_xg_pct_5v5_side",
    "def_corsi_5v5_side",
    "def_sv_pct_10g",
    "def_goalie_sv_pct",
    "def_pk_pct_side",
    "def_ppo_a_side",
    "att_is_b2b",
    "def_is_b2b",
    "rest_diff",
    "compression_diff",
]

TOTAL_FEATURE_COLS = [
    "tot_sos_xgf_combined",
    "tot_sos_xga_combined",
    "tot_hd_xg_combined",
    "tot_sos_gf_combined",
    "tot_sos_ga_combined",
    "tot_sos_sog_f_combined",
    "tot_sos_sog_a_combined",
    "tot_sh_pct_combined",
    "tot_sv_pct_combined",
    "tot_goalie_sv_combined",
    "tot_home_pp_vs_away_pk",
    "tot_away_pp_vs_home_pk",
    "tot_ppo_combined",
    "tot_pim_combined",
    "home_is_b2b",
    "away_is_b2b",
    "sum_rest_days",
    "tot_xg_mismatch",
    "is_playoff_game",
]


def _canon_hist_team(abbr: str) -> str:
    """Link 2023-24 Arizona Coyotes (ARI) continuity directly to Utah (UTA)."""
    s = str(abbr).strip().upper()
    return "UTA" if s == "ARI" else s


def _num(series: pd.Series, default: float) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


def _load_moneypuck_games() -> pd.DataFrame:
    if not config.MONEYPUCK_GAMES_CSV.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(config.MONEYPUCK_GAMES_CSV)
        return df if not df.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _load_causal_starter_goalie_sv() -> pd.DataFrame:
    """
    Build stationary strictly causal .shift(1) starting goalie SV% using
    exponentially weighted trailing starts (halflife=25 starts, K=1,200 shots)
    so feature variance stays consistent across seasons.
    """
    path = config.GOALIE_LOGS_CSV if config.GOALIE_LOGS_CSV.exists() else config.PLAYER_LOGS_CSV
    if not path.exists():
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])
    try:
        df = pd.read_csv(path, dtype={"game_id": str, "athlete_id": str})
    except Exception:
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])
    if df.empty:
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])

    if "is_goalie" in df.columns:
        df = df[pd.to_numeric(df["is_goalie"], errors="coerce").fillna(0) == 1].copy()
    if df.empty:
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])

    df["team"] = df["team"].astype(str).apply(_canon_hist_team)
    df["toi_min"] = pd.to_numeric(df["toi_min"], errors="coerce").fillna(0.0)
    df["goalie_sa"] = pd.to_numeric(df["goalie_sa"], errors="coerce").fillna(0.0)
    df["goalie_saves"] = pd.to_numeric(df["goalie_saves"], errors="coerce").fillna(0.0)
    df["game_date_et"] = df["game_date_et"].astype(str)

    df = df.sort_values(["athlete_id", "game_date_et", "game_id"]).reset_index(drop=True)
    g_grp = df.groupby("athlete_id", sort=False)
    ewm_saves = g_grp["goalie_saves"].transform(
        lambda s: s.shift(1).ewm(halflife=GOALIE_EWMA_HALFLIFE_STARTS, min_periods=1).sum()
    ).fillna(0.0)
    ewm_sa = g_grp["goalie_sa"].transform(
        lambda s: s.shift(1).ewm(halflife=GOALIE_EWMA_HALFLIFE_STARTS, min_periods=1).sum()
    ).fillna(0.0)
    df["starter_sv_pre"] = (
        (GOALIE_SV_PRIOR_SHOTS * PRIOR_SV_PCT + ewm_saves)
        / (GOALIE_SV_PRIOR_SHOTS + ewm_sa)
    ).clip(0.880, 0.922)

    starters = (
        df.sort_values(["game_id", "team", "toi_min"], ascending=[True, True, False])
        .drop_duplicates(subset=["game_id", "team"], keep="first")
    )
    return starters[["game_id", "team", "starter_sv_pre"]].reset_index(drop=True)


def _build_team_gamelogs(
    games_df: pd.DataFrame, mp_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    post = games_df[games_df["game_state"] == "post"].copy()
    if post.empty:
        return pd.DataFrame()

    post = post.dropna(subset=["home_score", "away_score"]).copy()
    post["home_real_goals"] = pd.to_numeric(
        post["home_real_goals"], errors="coerce"
    ).fillna(pd.to_numeric(post["home_score"], errors="coerce"))
    post["away_real_goals"] = pd.to_numeric(
        post["away_real_goals"], errors="coerce"
    ).fillna(pd.to_numeric(post["away_score"], errors="coerce"))
    post["home_reg_goals"] = pd.to_numeric(
        post["home_reg_goals"], errors="coerce"
    ).fillna(post["home_real_goals"])
    post["away_reg_goals"] = pd.to_numeric(
        post["away_reg_goals"], errors="coerce"
    ).fillna(post["away_real_goals"])

    home_rows = pd.DataFrame(
        {
            "game_id": post["game_id"].astype(str),
            "season": pd.to_numeric(post["season"], errors="coerce").astype(int),
            "season_type": pd.to_numeric(post["season_type"], errors="coerce").fillna(2).astype(int),
            "game_date_et": post["game_date_et"].astype(str),
            "commence_time_utc": post["commence_time_utc"].astype(str),
            "team": post["home_team"].astype(str).apply(_canon_hist_team),
            "opponent": post["away_team"].astype(str).apply(_canon_hist_team),
            "is_home": 1,
            "gf": _num(post["home_real_goals"], PRIOR_GF),
            "ga": _num(post["away_real_goals"], PRIOR_GA),
            "reg_gf": _num(post["home_reg_goals"], PRIOR_GF),
            "reg_ga": _num(post["away_reg_goals"], PRIOR_GA),
            "sog_f": _num(post["home_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "sog_a": _num(post["away_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "ppg": _num(post["home_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_f": _num(post["home_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "opp_ppg": _num(post["away_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_a": _num(post["away_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "pim": _num(post["home_pim"], PRIOR_PIM).clip(lower=0.0, upper=80.0),
        }
    )

    away_rows = pd.DataFrame(
        {
            "game_id": post["game_id"].astype(str),
            "season": pd.to_numeric(post["season"], errors="coerce").astype(int),
            "season_type": pd.to_numeric(post["season_type"], errors="coerce").fillna(2).astype(int),
            "game_date_et": post["game_date_et"].astype(str),
            "commence_time_utc": post["commence_time_utc"].astype(str),
            "team": post["away_team"].astype(str).apply(_canon_hist_team),
            "opponent": post["home_team"].astype(str).apply(_canon_hist_team),
            "is_home": 0,
            "gf": _num(post["away_real_goals"], PRIOR_GF),
            "ga": _num(post["home_real_goals"], PRIOR_GA),
            "reg_gf": _num(post["away_reg_goals"], PRIOR_GF),
            "reg_ga": _num(post["home_reg_goals"], PRIOR_GA),
            "sog_f": _num(post["away_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "sog_a": _num(post["home_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "ppg": _num(post["away_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_f": _num(post["away_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "opp_ppg": _num(post["home_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_a": _num(post["home_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "pim": _num(post["away_pim"], PRIOR_PIM).clip(lower=0.0, upper=80.0),
        }
    )

    logs = pd.concat([home_rows, away_rows], ignore_index=True)

    g_sv = _load_causal_starter_goalie_sv()
    if not g_sv.empty:
        logs = logs.merge(g_sv, on=["game_id", "team"], how="left")
    else:
        logs["starter_sv_pre"] = PRIOR_SV_PCT
    logs["starter_sv_pre"] = pd.to_numeric(logs["starter_sv_pre"], errors="coerce").fillna(PRIOR_SV_PCT)

    mp = mp_df if mp_df is not None else _load_moneypuck_games()
    if mp is not None and not mp.empty:
        mp_cols = ["game_date_et", "team", "mp_xgf_adj", "mp_xga_adj", "mp_xg_pct_5v5", "mp_corsi_5v5"]
        for opt_c in ("mp_hd_xgf", "mp_hd_xga"):
            if opt_c in mp.columns:
                mp_cols.append(opt_c)
        mp_sub = mp[mp_cols].copy()
        mp_sub["team"] = mp_sub["team"].astype(str).apply(_canon_hist_team)
        mp_sub = mp_sub.drop_duplicates(subset=["game_date_et", "team"], keep="last")
        logs = logs.merge(mp_sub, on=["game_date_et", "team"], how="left")
    else:
        logs["mp_xgf_adj"] = np.nan
        logs["mp_xga_adj"] = np.nan
        logs["mp_xg_pct_5v5"] = np.nan
        logs["mp_corsi_5v5"] = np.nan

    if "mp_hd_xgf" not in logs.columns:
        logs["mp_hd_xgf"] = np.nan
    if "mp_hd_xga" not in logs.columns:
        logs["mp_hd_xga"] = np.nan

    shot_share_game = logs["sog_f"] / (logs["sog_f"] + logs["sog_a"]).clip(lower=1.0)
    logs["xgf"] = pd.to_numeric(logs["mp_xgf_adj"], errors="coerce").fillna(
        0.088 * logs["sog_f"] + 0.15 * logs["gf"]
    ).clip(0.5, 8.5)
    logs["xga"] = pd.to_numeric(logs["mp_xga_adj"], errors="coerce").fillna(
        0.088 * logs["sog_a"] + 0.15 * logs["ga"]
    ).clip(0.5, 8.5)
    logs["hd_xgf"] = pd.to_numeric(logs["mp_hd_xgf"], errors="coerce").fillna(
        0.34 * logs["xgf"]
    ).clip(0.1, 4.5)
    logs["hd_xga"] = pd.to_numeric(logs["mp_hd_xga"], errors="coerce").fillna(
        0.34 * logs["xga"]
    ).clip(0.1, 4.5)
    logs["xg_pct_5v5"] = pd.to_numeric(logs["mp_xg_pct_5v5"], errors="coerce").fillna(
        shot_share_game
    ).clip(0.15, 0.85)
    logs["corsi_5v5"] = pd.to_numeric(logs["mp_corsi_5v5"], errors="coerce").fillna(
        shot_share_game
    ).clip(0.15, 0.85)

    logs = logs.sort_values(
        by=["team", "game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    return logs


def _compute_pass1_team_stats(logs: pd.DataFrame) -> pd.DataFrame:
    df = logs.copy()
    df["dt"] = pd.to_datetime(df["game_date_et"])

    season_end_stats: Dict[Tuple[str, int], Dict[str, float]] = {}
    for (team, szn), grp in df.groupby(["team", "season"], sort=True):
        n = len(grp)
        if n == 0:
            continue
        season_end_stats[(str(team), int(szn))] = {
            "gf": float((SEASON_SHRINK_GAMES * PRIOR_GF + grp["gf"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "ga": float((SEASON_SHRINK_GAMES * PRIOR_GA + grp["ga"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "xgf": float((SEASON_SHRINK_GAMES * PRIOR_XGF + grp["xgf"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "xga": float((SEASON_SHRINK_GAMES * PRIOR_XGA + grp["xga"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "hd_xgf": float((SEASON_SHRINK_GAMES * PRIOR_HD_XGF + grp["hd_xgf"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "hd_xga": float((SEASON_SHRINK_GAMES * PRIOR_HD_XGA + grp["hd_xga"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "sog_f": float((SEASON_SHRINK_GAMES * PRIOR_SOG + grp["sog_f"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "sog_a": float((SEASON_SHRINK_GAMES * PRIOR_SOG + grp["sog_a"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "xg_pct_5v5": float((SEASON_SHRINK_GAMES * PRIOR_XG_PCT + grp["xg_pct_5v5"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "corsi_5v5": float((SEASON_SHRINK_GAMES * PRIOR_CORSI + grp["corsi_5v5"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "ppo_f": float((SEASON_SHRINK_GAMES * PRIOR_PPO + grp["ppo_f"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "ppo_a": float((SEASON_SHRINK_GAMES * PRIOR_PPO + grp["ppo_a"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "pim": float((SEASON_SHRINK_GAMES * PRIOR_PIM + grp["pim"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "pp_pct": float(
                (SPECIAL_TEAMS_PRIOR_OPPS * PRIOR_PP_PCT + grp["ppg"].sum())
                / (SPECIAL_TEAMS_PRIOR_OPPS + grp["ppo_f"].sum())
            ),
            "pk_pct": float(
                1.0
                - (SPECIAL_TEAMS_PRIOR_OPPS * (1.0 - PRIOR_PK_PCT) + grp["opp_ppg"].sum())
                / (SPECIAL_TEAMS_PRIOR_OPPS + grp["ppo_a"].sum())
            ),
        }

    def get_prior(team: str, season: int, key: str, league_default: float) -> float:
        prev = season_end_stats.get((team, season - 1))
        if prev is None:
            return league_default
        return PRIOR_SEASON_CARRY_WEIGHT * prev[key] + (1.0 - PRIOR_SEASON_CARRY_WEIGHT) * league_default

    teams_arr = df["team"].astype(str).tolist()
    seasons_arr = df["season"].astype(int).tolist()

    def prior_vec(key: str, league_default: float) -> pd.Series:
        return pd.Series(
            [get_prior(t, s, key, league_default) for t, s in zip(teams_arr, seasons_arr)],
            index=df.index,
            dtype=float,
        )

    ts_grp = df.groupby(["team", "season"], sort=False)
    df["szn_gp"] = ts_grp.cumcount()

    for col, key, default_val in [
        ("gf", "gf", PRIOR_GF),
        ("ga", "ga", PRIOR_GA),
        ("xgf", "xgf", PRIOR_XGF),
        ("xga", "xga", PRIOR_XGA),
        ("hd_xgf", "hd_xgf", PRIOR_HD_XGF),
        ("hd_xga", "hd_xga", PRIOR_HD_XGA),
        ("sog_f", "sog_f", PRIOR_SOG),
        ("sog_a", "sog_a", PRIOR_SOG),
        ("xg_pct_5v5", "xg_pct_5v5", PRIOR_XG_PCT),
        ("corsi_5v5", "corsi_5v5", PRIOR_CORSI),
        ("ppo_f", "ppo_f", PRIOR_PPO),
        ("ppo_a", "ppo_a", PRIOR_PPO),
        ("pim", "pim", PRIOR_PIM),
    ]:
        prior_series = prior_vec(key, default_val)
        szn_cumsum = ts_grp[col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        df[f"{col}_szn"] = (SEASON_SHRINK_GAMES * prior_series + szn_cumsum) / (
            SEASON_SHRINK_GAMES + df["szn_gp"]
        )

    szn_ppg_sum = ts_grp["ppg"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    szn_ppo_f_sum = ts_grp["ppo_f"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    prior_pp = prior_vec("pp_pct", PRIOR_PP_PCT)
    df["pp_pct_szn"] = (SPECIAL_TEAMS_PRIOR_OPPS * prior_pp + szn_ppg_sum) / (
        SPECIAL_TEAMS_PRIOR_OPPS + szn_ppo_f_sum
    )

    szn_opp_ppg_sum = ts_grp["opp_ppg"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    szn_ppo_a_sum = ts_grp["ppo_a"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    prior_pk = prior_vec("pk_pct", PRIOR_PK_PCT)
    df["pk_pct_szn"] = 1.0 - (
        (SPECIAL_TEAMS_PRIOR_OPPS * (1.0 - prior_pk) + szn_opp_ppg_sum)
        / (SPECIAL_TEAMS_PRIOR_OPPS + szn_ppo_a_sum)
    )

    df["shot_share_szn"] = df["sog_f_szn"] / (df["sog_f_szn"] + df["sog_a_szn"]).clip(lower=1.0)
    df["sh_pct_szn"] = (df["gf_szn"] / df["sog_f_szn"].clip(lower=1.0)).clip(0.04, 0.20)
    df["sv_pct_szn"] = (1.0 - df["ga_szn"] / df["sog_a_szn"].clip(lower=1.0)).clip(0.82, 0.96)

    t_grp = df.groupby("team", sort=False)

    prev_dt = t_grp["dt"].shift(1)
    df["days_rest"] = (df["dt"] - prev_dt).dt.days.fillna(3).clip(lower=1, upper=6).astype(float)
    df["is_b2b"] = (df["days_rest"] == 1.0).astype(float)

    prev2_dt = t_grp["dt"].shift(2)
    days_since_2back = (df["dt"] - prev2_dt).dt.days
    df["is_3_in_4"] = (days_since_2back.notna() & (days_since_2back <= 3)).astype(float)

    # Strictly within-season rolling windows (ts_grp) so October Week-1 never leaks April/June stats
    for win in (10, 5):
        for col, szn_fallback in [
            ("gf", "gf_szn"),
            ("ga", "ga_szn"),
            ("xgf", "xgf_szn"),
            ("xga", "xga_szn"),
            ("hd_xgf", "hd_xgf_szn"),
            ("hd_xga", "hd_xga_szn"),
            ("sog_f", "sog_f_szn"),
            ("sog_a", "sog_a_szn"),
            ("xg_pct_5v5", "xg_pct_5v5_szn"),
            ("corsi_5v5", "corsi_5v5_szn"),
            ("ppo_f", "ppo_f_szn"),
            ("ppo_a", "ppo_a_szn"),
            ("pim", "pim_szn"),
        ]:
            rolled = ts_grp[col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).mean()
            )
            cnt = ts_grp[col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).count()
            ).fillna(0.0)
            w = (cnt / float(win)).clip(0.0, 1.0)
            df[f"{col}_{win}g"] = w * rolled.fillna(df[szn_fallback]) + (1.0 - w) * df[szn_fallback]

        gf_sum = ts_grp["gf"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ga_sum = ts_grp["ga"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        sogf_sum = ts_grp["sog_f"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        soga_sum = ts_grp["sog_a"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ppg_sum = ts_grp["ppg"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ppof_sum = ts_grp["ppo_f"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        oppg_sum = ts_grp["opp_ppg"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ppoa_sum = ts_grp["ppo_a"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)

        pseudo_sog = 90.0 if win == 5 else 150.0
        df[f"sh_pct_{win}g"] = (pseudo_sog * df["sh_pct_szn"] + gf_sum) / (pseudo_sog + sogf_sum)
        df[f"sv_pct_{win}g"] = 1.0 - (
            (pseudo_sog * (1.0 - df["sv_pct_szn"]) + ga_sum) / (pseudo_sog + soga_sum)
        )
        df[f"shot_share_{win}g"] = df[f"sog_f_{win}g"] / (df[f"sog_f_{win}g"] + df[f"sog_a_{win}g"]).clip(lower=1.0)

        pseudo_ppo = 12.0 if win == 5 else 18.0
        df[f"pp_pct_{win}g"] = (pseudo_ppo * df["pp_pct_szn"] + ppg_sum) / (pseudo_ppo + ppof_sum)
        df[f"pk_pct_{win}g"] = 1.0 - (
            (pseudo_ppo * (1.0 - df["pk_pct_szn"]) + oppg_sum) / (pseudo_ppo + ppoa_sum)
        )

    for metric in (
        "gf",
        "ga",
        "xgf",
        "xga",
        "hd_xgf",
        "hd_xga",
        "sog_f",
        "sog_a",
        "xg_pct_5v5",
        "corsi_5v5",
        "shot_share",
        "pp_pct",
        "pk_pct",
        "ppo_f",
        "ppo_a",
        "pim",
    ):
        df[f"{metric}_side_raw"] = 0.60 * df[f"{metric}_szn"] + 0.40 * df[f"{metric}_10g"]
        df[f"{metric}_tot_raw"] = (
            0.50 * df[f"{metric}_szn"] + 0.35 * df[f"{metric}_10g"] + 0.15 * df[f"{metric}_5g"]
        )

    df["sh_pct_tot_raw"] = 0.50 * df["sh_pct_szn"] + 0.35 * df["sh_pct_10g"] + 0.15 * df["sh_pct_5g"]
    df["sv_pct_tot_raw"] = 0.50 * df["sv_pct_szn"] + 0.35 * df["sv_pct_10g"] + 0.15 * df["sv_pct_5g"]

    return df


def _compute_pass2_sos(pass1_df: pd.DataFrame) -> pd.DataFrame:
    df = pass1_df.copy()

    opp_lookup = df[
        [
            "game_id",
            "team",
            "gf_side_raw",
            "ga_side_raw",
            "xgf_side_raw",
            "xga_side_raw",
            "sog_f_side_raw",
            "sog_a_side_raw",
        ]
    ].rename(
        columns={
            "team": "opponent",
            "gf_side_raw": "opp_pre_gf",
            "ga_side_raw": "opp_pre_ga",
            "xgf_side_raw": "opp_pre_xgf",
            "xga_side_raw": "opp_pre_xga",
            "sog_f_side_raw": "opp_pre_sog_f",
            "sog_a_side_raw": "opp_pre_sog_a",
        }
    )

    df = df.merge(opp_lookup, on=["game_id", "opponent"], how="left")
    df["opp_pre_gf"] = df["opp_pre_gf"].fillna(PRIOR_GF)
    df["opp_pre_ga"] = df["opp_pre_ga"].fillna(PRIOR_GA)
    df["opp_pre_xgf"] = df["opp_pre_xgf"].fillna(PRIOR_XGF)
    df["opp_pre_xga"] = df["opp_pre_xga"].fillna(PRIOR_XGA)
    df["opp_pre_sog_f"] = df["opp_pre_sog_f"].fillna(PRIOR_SOG)
    df["opp_pre_sog_a"] = df["opp_pre_sog_a"].fillna(PRIOR_SOG)

    df = df.sort_values(by=["game_date_et", "commence_time_utc", "game_id", "team"]).reset_index(drop=True)
    daily_means = (
        df.groupby("game_date_et", as_index=False)
        .agg(
            d_gf=("gf", "mean"),
            d_xgf=("xgf", "mean"),
            d_sog=("sog_f", "mean"),
            d_n=("gf", "count"),
        )
        .sort_values("game_date_et")
    )
    daily_means["cum_gf_sum"] = (daily_means["d_gf"] * daily_means["d_n"]).cumsum().shift(1).fillna(0.0)
    daily_means["cum_xgf_sum"] = (daily_means["d_xgf"] * daily_means["d_n"]).cumsum().shift(1).fillna(0.0)
    daily_means["cum_sog_sum"] = (daily_means["d_sog"] * daily_means["d_n"]).cumsum().shift(1).fillna(0.0)
    daily_means["cum_n"] = daily_means["d_n"].cumsum().shift(1).fillna(0.0)
    daily_means["lg_gf_pre"] = (200.0 * PRIOR_GF + daily_means["cum_gf_sum"]) / (200.0 + daily_means["cum_n"])
    daily_means["lg_xgf_pre"] = (200.0 * PRIOR_XGF + daily_means["cum_xgf_sum"]) / (200.0 + daily_means["cum_n"])
    daily_means["lg_sog_pre"] = (200.0 * PRIOR_SOG + daily_means["cum_sog_sum"]) / (200.0 + daily_means["cum_n"])

    df = df.merge(
        daily_means[["game_date_et", "lg_gf_pre", "lg_xgf_pre", "lg_sog_pre"]],
        on="game_date_et",
        how="left",
    )

    df["sos_gf_game"] = (df["gf"] - (df["opp_pre_ga"] - df["lg_gf_pre"])).clip(0.0, 9.5)
    df["sos_ga_game"] = (df["ga"] - (df["opp_pre_gf"] - df["lg_gf_pre"])).clip(0.0, 9.5)
    df["sos_xgf_game"] = (df["xgf"] - (df["opp_pre_xga"] - df["lg_xgf_pre"])).clip(0.2, 8.5)
    df["sos_xga_game"] = (df["xga"] - (df["opp_pre_xgf"] - df["lg_xgf_pre"])).clip(0.2, 8.5)
    df["sos_sog_f_game"] = (df["sog_f"] - (df["opp_pre_sog_a"] - df["lg_sog_pre"])).clip(10.0, 65.0)
    df["sos_sog_a_game"] = (df["sog_a"] - (df["opp_pre_sog_f"] - df["lg_sog_pre"])).clip(10.0, 65.0)

    df = df.sort_values(
        by=["team", "game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    ts_grp = df.groupby(["team", "season"], sort=False)

    for col, fallback_col in [
        ("sos_gf", "gf_szn"),
        ("sos_ga", "ga_szn"),
        ("sos_xgf", "xgf_szn"),
        ("sos_xga", "xga_szn"),
        ("sos_sog_f", "sog_f_szn"),
        ("sos_sog_a", "sog_a_szn"),
    ]:
        g_col = f"{col}_game"
        szn_cumsum = ts_grp[g_col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        df[f"{col}_szn"] = (SEASON_SHRINK_GAMES * df[fallback_col] + szn_cumsum) / (
            SEASON_SHRINK_GAMES + df["szn_gp"]
        )

        for win in (10, 5):
            rolled = ts_grp[g_col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).mean()
            )
            cnt = ts_grp[g_col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).count()
            ).fillna(0.0)
            w = (cnt / float(win)).clip(0.0, 1.0)
            df[f"{col}_{win}g"] = w * rolled.fillna(df[f"{col}_szn"]) + (1.0 - w) * df[f"{col}_szn"]

        df[f"{col}_side"] = 0.60 * df[f"{col}_szn"] + 0.40 * df[f"{col}_10g"]
        df[f"{col}_tot"] = (
            0.50 * df[f"{col}_szn"] + 0.35 * df[f"{col}_10g"] + 0.15 * df[f"{col}_5g"]
        )

    return df


def _latest_team_snapshots(
    games_df: pd.DataFrame, logs: pd.DataFrame
) -> Dict[str, Dict[str, Any]]:
    _ = games_df
    if logs.empty:
        return {}

    latest_date = str(logs["game_date_et"].max())
    anchor_dt = (pd.to_datetime(latest_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    max_season = int(logs["season"].max())

    anchors = []
    for team in sorted(logs["team"].unique()):
        t_rows = logs[logs["team"] == team]
        last_opp = str(t_rows.iloc[-1]["opponent"])
        anchors.append(
            {
                "game_id": f"ANCHOR_{team}",
                "season": max_season,
                "season_type": 2,
                "game_date_et": anchor_dt,
                "commence_time_utc": f"{anchor_dt}T23:59:00Z",
                "team": team,
                "opponent": last_opp,
                "is_home": 1,
                "starter_sv_pre": float(t_rows.iloc[-1]["starter_sv_pre"]),
                "gf": PRIOR_GF,
                "ga": PRIOR_GA,
                "reg_gf": PRIOR_GF,
                "reg_ga": PRIOR_GA,
                "xgf": PRIOR_XGF,
                "xga": PRIOR_XGA,
                "hd_xgf": PRIOR_HD_XGF,
                "hd_xga": PRIOR_HD_XGA,
                "xg_pct_5v5": PRIOR_XG_PCT,
                "corsi_5v5": PRIOR_CORSI,
                "sog_f": PRIOR_SOG,
                "sog_a": PRIOR_SOG,
                "ppg": 0.6,
                "ppo_f": PRIOR_PPO,
                "opp_ppg": 0.6,
                "ppo_a": PRIOR_PPO,
                "pim": PRIOR_PIM,
            }
        )

    anchor_df = pd.DataFrame(anchors)
    combined_logs = pd.concat([logs, anchor_df], ignore_index=True)
    p1 = _compute_pass1_team_stats(combined_logs)
    p2 = _compute_pass2_sos(p1)

    snap_rows = p2[p2["game_id"].astype(str).str.startswith("ANCHOR_")].copy()

    last_dates: Dict[str, List[pd.Timestamp]] = {}
    for team, grp in logs.groupby("team"):
        dts = pd.to_datetime(grp["game_date_et"]).sort_values().tolist()
        last_dates[str(team)] = dts[-2:]

    snapshots: Dict[str, Dict[str, Any]] = {}
    for _, row in snap_rows.iterrows():
        t = str(row["team"])
        rec = row.to_dict()
        rec["_recent_dates"] = last_dates.get(t, [])
        snapshots[t] = rec
    return snapshots


def _schedule_context_for_upcoming(
    team: str,
    game_date_et: str,
    commence_utc: str,
    games_df: pd.DataFrame,
    recent_post_dates: List[pd.Timestamp],
    today_et_str: str,
) -> Tuple[float, float, float]:
    _ = commence_utc
    target_dt = pd.to_datetime(game_date_et)
    all_dates = list(recent_post_dates)

    g_dates = games_df["game_date_et"].astype(str)
    g_states = games_df["game_state"].astype(str).str.lower()
    g_status = games_df.get("status_desc", pd.Series("", index=games_df.index)).astype(str).str.lower()
    valid_played_or_tonight = (
        (g_states == "post")
        | (g_states == "in")
        | ((g_states == "pre") & (g_dates >= today_et_str))
    ) & (~g_status.str.contains("postponed|cancel", na=False))

    sched = games_df[
        ((games_df["home_team"] == team) | (games_df["away_team"] == team))
        & (g_dates < str(game_date_et))
        & valid_played_or_tonight
    ]
    for d in sched["game_date_et"].dropna().astype(str):
        dt_val = pd.to_datetime(d)
        if dt_val not in all_dates:
            all_dates.append(dt_val)

    all_dates = sorted([d for d in all_dates if d < target_dt])
    if not all_dates:
        return (3.0, 0.0, 0.0)

    days_rest = float(min(max((target_dt - all_dates[-1]).days, 1), 6))
    is_b2b = 1.0 if days_rest == 1.0 else 0.0
    is_3_in_4 = (
        1.0
        if (len(all_dates) >= 2 and (target_dt - all_dates[-2]).days <= 3)
        else 0.0
    )
    return (days_rest, is_b2b, is_3_in_4)


def _assemble_matchup_features(
    h: Dict[str, Any],
    a: Dict[str, Any],
    season_type: int,
    h_rest: float,
    h_b2b: float,
    h_3in4: float,
    a_rest: float,
    a_b2b: float,
    a_3in4: float,
) -> Dict[str, float]:
    h_goalie_sv = float(h.get("starter_sv_pre", PRIOR_SV_PCT))
    a_goalie_sv = float(a.get("starter_sv_pre", PRIOR_SV_PCT))

    home_feats = {
        "att_sos_xgf_side": float(h["sos_xgf_side"]),
        "att_sos_gf_side": float(h["sos_gf_side"]),
        "att_xg_pct_5v5_side": float(h["xg_pct_5v5_side_raw"]),
        "att_corsi_5v5_side": float(h["corsi_5v5_side_raw"]),
        "att_sh_pct_10g": float(h["sh_pct_10g"]),
        "att_pp_pct_side": float(h["pp_pct_side_raw"]),
        "att_ppo_f_side": float(h["ppo_f_side_raw"]),
        "def_sos_xga_side": float(a["sos_xga_side"]),
        "def_sos_ga_side": float(a["sos_ga_side"]),
        "def_xg_pct_5v5_side": float(a["xg_pct_5v5_side_raw"]),
        "def_corsi_5v5_side": float(a["corsi_5v5_side_raw"]),
        "def_sv_pct_10g": float(a["sv_pct_10g"]),
        "def_goalie_sv_pct": a_goalie_sv,
        "def_pk_pct_side": float(a["pk_pct_side_raw"]),
        "def_ppo_a_side": float(a["ppo_a_side_raw"]),
        "att_is_b2b": float(h_b2b),
        "def_is_b2b": float(a_b2b),
        "rest_diff": float(np.clip(h_rest - a_rest, -4.0, 4.0)),
        "compression_diff": float(h_3in4 - a_3in4),
    }

    away_feats = {
        "att_sos_xgf_side": float(a["sos_xgf_side"]),
        "att_sos_gf_side": float(a["sos_gf_side"]),
        "att_xg_pct_5v5_side": float(a["xg_pct_5v5_side_raw"]),
        "att_corsi_5v5_side": float(a["corsi_5v5_side_raw"]),
        "att_sh_pct_10g": float(a["sh_pct_10g"]),
        "att_pp_pct_side": float(a["pp_pct_side_raw"]),
        "att_ppo_f_side": float(a["ppo_f_side_raw"]),
        "def_sos_xga_side": float(h["sos_xga_side"]),
        "def_sos_ga_side": float(h["sos_ga_side"]),
        "def_xg_pct_5v5_side": float(h["xg_pct_5v5_side_raw"]),
        "def_corsi_5v5_side": float(h["corsi_5v5_side_raw"]),
        "def_sv_pct_10g": float(h["sv_pct_10g"]),
        "def_goalie_sv_pct": h_goalie_sv,
        "def_pk_pct_side": float(h["pk_pct_side_raw"]),
        "def_ppo_a_side": float(h["ppo_a_side_raw"]),
        "att_is_b2b": float(a_b2b),
        "def_is_b2b": float(h_b2b),
        "rest_diff": float(np.clip(a_rest - h_rest, -4.0, 4.0)),
        "compression_diff": float(a_3in4 - h_3in4),
    }

    home_pp_exp = (
        float(h["pp_pct_tot_raw"])
        * (1.0 - float(a["pk_pct_tot_raw"]))
        * 0.5
        * (float(h["ppo_f_tot_raw"]) + float(a["ppo_a_tot_raw"]))
    )
    away_pp_exp = (
        float(a["pp_pct_tot_raw"])
        * (1.0 - float(h["pk_pct_tot_raw"]))
        * 0.5
        * (float(a["ppo_f_tot_raw"]) + float(h["ppo_a_tot_raw"]))
    )
    total_feats = {
        "tot_sos_xgf_combined": float(h["sos_xgf_tot"] + a["sos_xgf_tot"]),
        "tot_sos_xga_combined": float(h["sos_xga_tot"] + a["sos_xga_tot"]),
        "tot_hd_xg_combined": float(
            0.5 * (h["hd_xgf_tot_raw"] + a["hd_xga_tot_raw"] + a["hd_xgf_tot_raw"] + h["hd_xga_tot_raw"])
        ),
        "tot_sos_gf_combined": float(h["sos_gf_tot"] + a["sos_gf_tot"]),
        "tot_sos_ga_combined": float(h["sos_ga_tot"] + a["sos_ga_tot"]),
        "tot_sos_sog_f_combined": float(h["sos_sog_f_tot"] + a["sos_sog_f_tot"]),
        "tot_sos_sog_a_combined": float(h["sos_sog_a_tot"] + a["sos_sog_a_tot"]),
        "tot_sh_pct_combined": float(h["sh_pct_tot_raw"] + a["sh_pct_tot_raw"]),
        "tot_sv_pct_combined": float(h["sv_pct_tot_raw"] + a["sv_pct_tot_raw"]),
        "tot_goalie_sv_combined": float(h_goalie_sv + a_goalie_sv),
        "tot_home_pp_vs_away_pk": float(home_pp_exp),
        "tot_away_pp_vs_home_pk": float(away_pp_exp),
        "tot_ppo_combined": float(
            0.5
            * (
                h["ppo_f_tot_raw"]
                + a["ppo_f_tot_raw"]
                + h["ppo_a_tot_raw"]
                + a["ppo_a_tot_raw"]
            )
        ),
        "tot_pim_combined": float(h["pim_tot_raw"] + a["pim_tot_raw"]),
        "home_is_b2b": float(h_b2b),
        "away_is_b2b": float(a_b2b),
        "sum_rest_days": float(h_rest + a_rest),
        "tot_xg_mismatch": float(abs(h["xg_pct_5v5_tot_raw"] - a["xg_pct_5v5_tot_raw"])),
        "is_playoff_game": 1.0 if int(season_type) == 3 else 0.0,
    }

    out: Dict[str, float] = {}
    for k, v in home_feats.items():
        out[f"h_{k}"] = v
    for k, v in away_feats.items():
        out[f"a_{k}"] = v
    for k, v in total_feats.items():
        out[k] = v

    out["home_sv_pct_10g"] = float(h["sv_pct_10g"])
    out["away_sv_pct_10g"] = float(a["sv_pct_10g"])
    out["home_shot_share_side"] = float(h["shot_share_side_raw"])
    out["away_shot_share_side"] = float(a["shot_share_side_raw"])
    out["home_xg_pct_5v5"] = float(h["xg_pct_5v5_side_raw"])
    out["away_xg_pct_5v5"] = float(a["xg_pct_5v5_side_raw"])
    out["home_days_rest"] = float(h_rest)
    out["away_days_rest"] = float(a_rest)
    out["home_szn_gp"] = float(h.get("szn_gp", 0.0))
    out["away_szn_gp"] = float(a.get("szn_gp", 0.0))
    return out


def build_feature_table(
    games_df: pd.DataFrame, mp_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    if games_df.empty:
        return pd.DataFrame()

    games_clean = games_df.drop_duplicates(subset=["game_id"], keep="last").copy()
    logs = _build_team_gamelogs(games_clean, mp_df=mp_df)
    if logs.empty:
        return pd.DataFrame()

    pass1 = _compute_pass1_team_stats(logs)
    pass2 = _compute_pass2_sos(pass1)
    snapshots = _latest_team_snapshots(games_clean, logs)
    today_et_str = datetime.now(ET_ZONE).strftime("%Y-%m-%d")

    hist_index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for _, r in pass2.iterrows():
        hist_index[(str(r["game_id"]), str(r["team"]))] = r.to_dict()

    feature_rows: List[Dict[str, Any]] = []
    for _, g in games_clean.iterrows():
        gid = str(g["game_id"])
        home = _canon_hist_team(str(g["home_team"]))
        away = _canon_hist_team(str(g["away_team"]))
        state = str(g["game_state"])
        szn_type = int(pd.to_numeric(g.get("season_type"), errors="coerce") or 2)

        if state == "post" and (gid, home) in hist_index and (gid, away) in hist_index:
            h = hist_index[(gid, home)]
            a = hist_index[(gid, away)]
            h_rest, h_b2b, h_3in4 = float(h["days_rest"]), float(h["is_b2b"]), float(h["is_3_in_4"])
            a_rest, a_b2b, a_3in4 = float(a["days_rest"]), float(a["is_b2b"]), float(a["is_3_in_4"])
        elif home in snapshots and away in snapshots:
            h = snapshots[home]
            a = snapshots[away]
            h_rest, h_b2b, h_3in4 = _schedule_context_for_upcoming(
                home,
                str(g["game_date_et"]),
                str(g.get("commence_time_utc") or ""),
                games_clean,
                h.get("_recent_dates", []),
                today_et_str,
            )
            a_rest, a_b2b, a_3in4 = _schedule_context_for_upcoming(
                away,
                str(g["game_date_et"]),
                str(g.get("commence_time_utc") or ""),
                games_clean,
                a.get("_recent_dates", []),
                today_et_str,
            )
        else:
            continue

        feats = _assemble_matchup_features(
            h, a, szn_type, h_rest, h_b2b, h_3in4, a_rest, a_b2b, a_3in4
        )
        feats["game_id"] = gid
        feature_rows.append(feats)

    if not feature_rows:
        return pd.DataFrame()

    feat_df = pd.DataFrame(feature_rows).drop_duplicates(subset=["game_id"], keep="last")
    merged = games_clean.merge(feat_df, on="game_id", how="inner")

    merged["target_home_reg"] = pd.to_numeric(merged["home_reg_goals"], errors="coerce")
    merged["target_away_reg"] = pd.to_numeric(merged["away_reg_goals"], errors="coerce")
    merged["target_official_total"] = (
        pd.to_numeric(merged["home_score"], errors="coerce")
        + pd.to_numeric(merged["away_score"], errors="coerce")
    )
    return merged


def get_side_feature_matrix(df: pd.DataFrame, side: str) -> pd.DataFrame:
    prefix = "h_" if side == "home" else "a_"
    cols = [f"{prefix}{c}" for c in SIDE_FEATURE_COLS]
    X = df[cols].copy()
    X.columns = SIDE_FEATURE_COLS
    return X.astype(float)


def get_total_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[TOTAL_FEATURE_COLS].copy().astype(float)
```


================================================================================
FILE: model.py
================================================================================

```python
from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize, minimize_scalar
from scipy.special import expit, logit
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

CAL_VERSION = 20
ALPHA_GRID = np.logspace(1.5, 4.5, 28)
C_GRID = np.logspace(-3.5, -0.3, 18)
MODEL_ML_PKL = config.MODELS_DIR / "model_ml.pkl"
TRAIN_DECAY_SCALE_GAMES = 1600.0
CAL_DECAY_SCALE_GAMES = 750.0
TOT_SHIFT_DECAY_SCALE_GAMES = 450.0
HOME_UNPEN_SCALE = 10.0

SIDE_TRAIN_COLS = [c for c in features.SIDE_FEATURE_COLS if c != "def_goalie_sv_pct"]
TOTAL_TRAIN_COLS = [c for c in features.TOTAL_FEATURE_COLS if c != "tot_goalie_sv_combined"]

# Drop exact -1x mirror pairs inside (X_home - X_away) so L2 doesn't double-weight them
_MIRROR_DROP_COLS = {"def_xg_pct_5v5_side", "def_corsi_5v5_side", "def_is_b2b"}
ML_DIFF_COLS = [c for c in SIDE_TRAIN_COLS if c not in _MIRROR_DROP_COLS]


def _interleave_home_away(
    X_h: pd.DataFrame, y_h: pd.Series, X_a: pd.DataFrame, y_a: pd.Series, w_games: np.ndarray
) -> Tuple[pd.DataFrame, pd.Series, np.ndarray]:
    xh = X_h.copy()
    xh["is_home"] = 1.0
    xh["_g_idx"] = np.arange(len(xh))
    xh["_side_ord"] = 0

    xa = X_a.copy()
    xa["is_home"] = 0.0
    xa["_g_idx"] = np.arange(len(xa))
    xa["_side_ord"] = 1

    yh = pd.Series(y_h.to_numpy(dtype=float), index=xh.index)
    ya = pd.Series(y_a.to_numpy(dtype=float), index=xa.index)
    w_comb = np.concatenate([w_games, w_games])

    comb_X = pd.concat([xh, xa], ignore_index=True)
    comb_y = pd.concat([yh, ya], ignore_index=True)
    order = np.lexsort((comb_X["_side_ord"].to_numpy(), comb_X["_g_idx"].to_numpy()))

    comb_X = comb_X.iloc[order].drop(columns=["_g_idx", "_side_ord"]).reset_index(drop=True)
    comb_y = comb_y.iloc[order].reset_index(drop=True)
    w_comb = w_comb[order]
    return comb_X, comb_y, w_comb


def _fit_weighted_ridge_ts(
    X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray
) -> Tuple[Pipeline, float]:
    tscv = TimeSeriesSplit(n_splits=4)
    best_alpha = float(ALPHA_GRID[len(ALPHA_GRID) // 2])
    best_loss = float("inf")

    y_arr = y.to_numpy(dtype=float)
    n_full = max(float(sample_weight.sum()), 1.0)

    for alpha in ALPHA_GRID:
        fold_errs, fold_ws = [], []
        for tr, va in tscv.split(X):
            alpha_fold = float(alpha) * (max(float(sample_weight[tr].sum()), 1.0) / n_full)
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            reg = Ridge(alpha=alpha_fold)
            reg.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            pred = reg.predict(X_va)
            fold_errs.append(float(np.average((y_arr[va] - pred) ** 2, weights=sample_weight[va])))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_err = float(np.average(fold_errs, weights=fold_ws))
        if avg_err < best_loss:
            best_loss = avg_err
            best_alpha = float(alpha)

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))])
    pipe.fit(X, y_arr, ridge__sample_weight=sample_weight)
    return pipe, best_alpha


def _fit_unpenalized_home_goal_model(
    X_u: pd.DataFrame, y_u: pd.Series, sample_weight: np.ndarray
) -> Tuple[Dict[str, Any], float]:
    """
    Fit 2xN Unified Team-Goal Ridge with is_home effectively unpenalized (scaled 10x after
    standardization -> 100x lower L2 shrinkage). Stored as a pure pickle-safe dict bundle.
    """
    cols_nh = [c for c in X_u.columns if c != "is_home"]
    y_arr = y_u.to_numpy(dtype=float)
    ih_all = (X_u["is_home"].to_numpy(dtype=float) - 0.5) * HOME_UNPEN_SCALE

    tscv = TimeSeriesSplit(n_splits=4)
    best_alpha = float(ALPHA_GRID[len(ALPHA_GRID) // 2])
    best_loss = float("inf")
    n_full = max(float(sample_weight.sum()), 1.0)

    for alpha in ALPHA_GRID:
        fold_errs, fold_ws = [], []
        for tr, va in tscv.split(X_u):
            alpha_fold = float(alpha) * (max(float(sample_weight[tr].sum()), 1.0) / n_full)
            scaler = StandardScaler()
            X_tr = np.column_stack([scaler.fit_transform(X_u.iloc[tr][cols_nh]), ih_all[tr]])
            X_va = np.column_stack([scaler.transform(X_u.iloc[va][cols_nh]), ih_all[va]])
            reg = Ridge(alpha=alpha_fold)
            reg.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            pred = reg.predict(X_va)
            fold_errs.append(float(np.average((y_arr[va] - pred) ** 2, weights=sample_weight[va])))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_err = float(np.average(fold_errs, weights=fold_ws))
        if avg_err < best_loss:
            best_loss = avg_err
            best_alpha = float(alpha)

    scaler_full = StandardScaler()
    X_full = np.column_stack([scaler_full.fit_transform(X_u[cols_nh]), ih_all])
    reg_full = Ridge(alpha=best_alpha)
    reg_full.fit(X_full, y_arr, sample_weight=sample_weight)
    bundle: Dict[str, Any] = {
        "kind": "unpen_home",
        "scaler": scaler_full,
        "ridge": reg_full,
        "cols_nh": cols_nh,
        "home_scale": HOME_UNPEN_SCALE,
    }
    return bundle, best_alpha


def predict_goal_model(goal_bundle: Any, X_df: pd.DataFrame) -> np.ndarray:
    """Predict expected regulation goals from either v20 dict bundle or legacy Pipeline."""
    if isinstance(goal_bundle, dict) and goal_bundle.get("kind") == "unpen_home":
        cols_nh = goal_bundle["cols_nh"]
        h_scale = float(goal_bundle.get("home_scale", HOME_UNPEN_SCALE))
        Xn = goal_bundle["scaler"].transform(X_df[cols_nh])
        ih = (X_df["is_home"].to_numpy(dtype=float) - 0.5) * h_scale
        return goal_bundle["ridge"].predict(np.column_stack([Xn, ih]))
    return goal_bundle.predict(X_df)


def extract_b2b_def_effect(goal_bundle: Any, fallback: float = 0.036) -> float:
    """Extract exact unstandardized goal impact of def_is_b2b from Unified Goal Ridge."""
    try:
        if isinstance(goal_bundle, dict) and goal_bundle.get("kind") == "unpen_home":
            cols_nh = list(goal_bundle["cols_nh"])
            idx = cols_nh.index("def_is_b2b")
            scale = float(goal_bundle["scaler"].scale_[idx])
            coef = float(goal_bundle["ridge"].coef_[idx])
        else:
            col_names = list(SIDE_TRAIN_COLS) + ["is_home"]
            idx = col_names.index("def_is_b2b")
            scale = float(goal_bundle.named_steps["scaler"].scale_[idx])
            coef = float(goal_bundle.named_steps["ridge"].coef_[idx])
        if scale <= 1e-9:
            return fallback
        return float(np.clip(max(0.0, coef / scale), 0.0, 0.15))
    except Exception:
        return fallback


def _fit_weighted_logit_ts(
    X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray
) -> Tuple[Pipeline, float]:
    tscv = TimeSeriesSplit(n_splits=4)
    best_c = 0.02
    best_ll = float("inf")

    y_arr = y.to_numpy(dtype=int)
    n_full = max(float(sample_weight.sum()), 1.0)

    for c_val in C_GRID:
        fold_lls, fold_ws = [], []
        for tr, va in tscv.split(X):
            c_fold = float(c_val) * (n_full / max(float(sample_weight[tr].sum()), 1.0))
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            clf = LogisticRegression(C=c_fold, max_iter=500)
            clf.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            prob = np.clip(clf.predict_proba(X_va)[:, 1], 0.005, 0.995)
            fold_lls.append(float(log_loss(y_arr[va], prob, sample_weight=sample_weight[va])))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_ll = float(np.average(fold_lls, weights=fold_ws))
        if avg_ll < best_ll:
            best_ll = avg_ll
            best_c = float(c_val)

    pipe = Pipeline([("scaler", StandardScaler()), ("logit", LogisticRegression(C=best_c, max_iter=500))])
    pipe.fit(X, y_arr, logit__sample_weight=sample_weight)
    return pipe, best_c


def _walk_forward_unified_and_tot(
    X_home: pd.DataFrame,
    y_home: pd.Series,
    X_away: pd.DataFrame,
    y_away: pd.Series,
    X_tot: pd.DataFrame,
    y_tot: pd.Series,
    y_win: pd.Series,
    w_games: np.ndarray,
    n_splits: int = 5,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    n_games = len(X_home)
    X_diff = (X_home - X_away)[ML_DIFF_COLS].astype(float)

    oof_home = np.full(n_games, np.nan, dtype=float)
    oof_away = np.full(n_games, np.nan, dtype=float)
    oof_tot = np.full(n_games, np.nan, dtype=float)
    oof_logit = np.full(n_games, np.nan, dtype=float)

    tscv = TimeSeriesSplit(n_splits=n_splits)
    for tr_idx, te_idx in tscv.split(X_home):
        w_tr = w_games[tr_idx] / np.mean(w_games[tr_idx])
        X_u_tr, y_u_tr, w_u_tr = _interleave_home_away(
            X_home.iloc[tr_idx], y_home.iloc[tr_idx], X_away.iloc[tr_idx], y_away.iloc[tr_idx], w_tr
        )
        goal_bundle, _ = _fit_unpenalized_home_goal_model(X_u_tr, y_u_tr, w_u_tr)
        Xh_te, Xa_te = X_home.iloc[te_idx].copy(), X_away.iloc[te_idx].copy()
        Xh_te["is_home"], Xa_te["is_home"] = 1.0, 0.0
        oof_home[te_idx] = predict_goal_model(goal_bundle, Xh_te)
        oof_away[te_idx] = predict_goal_model(goal_bundle, Xa_te)

        ml_pipe, _ = _fit_weighted_logit_ts(X_diff.iloc[tr_idx], y_win.iloc[tr_idx], w_tr)
        oof_logit[te_idx] = ml_pipe.predict_proba(X_diff.iloc[te_idx])[:, 1]

        tot_pipe, _ = _fit_weighted_ridge_ts(X_tot.iloc[tr_idx], y_tot.iloc[tr_idx], w_tr)
        oof_tot[te_idx] = tot_pipe.predict(X_tot.iloc[te_idx])

    valid = ~np.isnan(oof_home)
    yh_v, ya_v, yt_v = y_home.to_numpy(dtype=float)[valid], y_away.to_numpy(dtype=float)[valid], y_tot.to_numpy(dtype=float)[valid]
    ph_v, pa_v, pt_v = oof_home[valid], oof_away[valid], oof_tot[valid]

    side_mae = 0.5 * (mean_absolute_error(yh_v, ph_v) + mean_absolute_error(ya_v, pa_v))
    side_rmse = 0.5 * (np.sqrt(mean_squared_error(yh_v, ph_v)) + np.sqrt(mean_squared_error(ya_v, pa_v)))
    metrics = {
        "home_cv": {"cv_mae": round(float(mean_absolute_error(yh_v, ph_v)), 4), "cv_rmse": round(float(np.sqrt(mean_squared_error(yh_v, ph_v))), 4), "cv_samples": int(valid.sum())},
        "away_cv": {"cv_mae": round(float(mean_absolute_error(ya_v, pa_v)), 4), "cv_rmse": round(float(np.sqrt(mean_squared_error(ya_v, pa_v))), 4), "cv_samples": int(valid.sum())},
        "tot_cv": {"cv_mae": round(float(mean_absolute_error(yt_v, pt_v)), 4), "cv_rmse": round(float(np.sqrt(mean_squared_error(yt_v, pt_v))), 4), "cv_samples": int(valid.sum())},
        "side_cv_mae": round(float(side_mae), 4),
        "side_cv_rmse": round(float(side_rmse), 4),
    }
    return oof_home, oof_away, oof_tot, oof_logit, metrics


def _extract_feature_weights(coefs: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
    pairs = sorted(zip(feature_names, coefs), key=lambda x: abs(float(x[1])), reverse=True)
    return {name: round(float(val), 4) for name, val in pairs}


def ot_adjusted_total_pmf(
    lh: np.ndarray, la: np.ndarray, tau: float, eps: float, scale: float = 1.0, max_total: int = 25
) -> np.ndarray:
    """
    Physical NHL official final-total PMF (T=0..25) directly from the 11x11 regulation Poisson grid:
      - Natural ties (i == j) go to OT/SO (+1 goal -> 2i + 1)
      - 1-goal games (|i - j| == 1): (1-eps-tau) stay i+j, eps empty-net -> i+j+1,
        tau goalie-pull tie + OT -> i+j+2
      - 2+ goal regulation games stay i+j
    Captures NHL's true odd-total spikes (T=5, 7, 9) without NegBin phantom tails.
    """
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    lh_s = np.clip(np.asarray(lh, dtype=float) * float(scale), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    la_s = np.clip(np.asarray(la, dtype=float) * float(scale), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    ph = poisson.pmf(k[None, :], lh_s[:, None]); ph /= ph.sum(axis=1, keepdims=True)
    pa = poisson.pmf(k[None, :], la_s[:, None]); pa /= pa.sum(axis=1, keepdims=True)
    g = ph[:, :, None] * pa[:, None, :]

    n_k = len(k)
    pmf = np.zeros((len(lh_s), max_total + 1), dtype=float)
    for i in range(n_k):
        for j in range(n_k):
            pij = g[:, i, j]
            s = i + j
            diff = abs(i - j)
            if diff == 0:
                if s + 1 <= max_total:
                    pmf[:, s + 1] += pij
            elif diff == 1:
                if s <= max_total:
                    pmf[:, s] += (1.0 - eps - tau) * pij
                if s + 1 <= max_total:
                    pmf[:, s + 1] += eps * pij
                if s + 2 <= max_total:
                    pmf[:, s + 2] += tau * pij
            else:
                if s <= max_total:
                    pmf[:, s] += pij
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return pmf


def _over_prob_from_pmf(pmf: np.ndarray, line: float) -> np.ndarray:
    t = np.arange(pmf.shape[1])
    po = pmf[:, t > line + 1e-9].sum(axis=1)
    pu = pmf[:, t < line - 1e-9].sum(axis=1)
    return np.clip(po / np.maximum(po + pu, 1e-9), 0.01, 0.99)


def _fit_calibration_params(
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    p_logit: np.ndarray,
    y_home_win: np.ndarray,
    y_is_ot: np.ndarray,
    h_sc: np.ndarray,
    a_sc: np.ndarray,
) -> Dict[str, float]:
    n = len(raw_h)
    age = np.arange(n - 1, -1, -1, dtype=float)
    rec_w = np.exp(-age / CAL_DECAY_SCALE_GAMES); rec_w /= np.mean(rec_w)
    rec_w_shift = np.exp(-age / TOT_SHIFT_DECAY_SCALE_GAMES); rec_w_shift /= np.mean(rec_w_shift)

    lam_sum = raw_h + raw_a
    raw_diff = raw_h - raw_a
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    m_h2p, m_a2p = margin >= 2, margin <= -2
    m_h1, m_a1, m_eq = margin == 1, margin == -1, margin == 0

    obs_tie = float(np.average(y_is_ot, weights=rec_w))
    obs_2plus = float(np.average((np.abs(h_sc - a_sc) >= 2.0).astype(float), weights=rec_w))

    def _grid_comp(b0: float, b1: float):
        cd = b0 + b1 * raw_diff
        lh = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        ph = poisson.pmf(k[None, :], lh[:, None]); pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
        g = ph[:, :, None] * pa[:, None, :]
        return g[:, m_h2p].sum(axis=1), g[:, m_a2p].sum(axis=1), g[:, m_h1].sum(axis=1), g[:, m_a1].sum(axis=1), g[:, m_eq].sum(axis=1)

    tau, eps, intercept, slope = 0.0, 0.0, 0.0, 1.15
    for _ in range(2):
        def ml_obj(params: np.ndarray, cur_tau: float = tau, cur_eps: float = eps) -> float:
            rh2p, ra2p, rh1, ra1, rtie = _grid_comp(float(params[0]), float(params[1]))
            ch2p, ca2p = rh2p + cur_eps * rh1, ra2p + cur_eps * ra1
            ch1, ca1 = (1.0 - cur_eps - cur_tau) * rh1, (1.0 - cur_eps - cur_tau) * ra1
            ctie = rtie + cur_tau * (rh1 + ra1)
            hr, ar = ch2p + ch1, ca2p + ca1
            ot_s = np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62)
            return float(log_loss(y_home_win, np.clip(hr + ot_s * ctie, 0.01, 0.99), sample_weight=rec_w))

        opt = minimize(ml_obj, x0=np.array([intercept, slope]), bounds=[(-0.06, 0.06), (0.95, 1.35)], method="L-BFGS-B")
        if opt.success:
            intercept, slope = float(opt.x[0]), float(opt.x[1])
        rh2p, ra2p, rh1, ra1, rtie = _grid_comp(intercept, slope)
        mean_1g = float(np.average(rh1 + ra1, weights=rec_w))
        tau = float(np.clip((obs_tie - float(np.average(rtie, weights=rec_w))) / max(mean_1g, 0.05), 0.0, 0.28))
        eps = float(np.clip((obs_2plus - float(np.average(rh2p + ra2p, weights=rec_w))) / max(mean_1g, 0.05), 0.0, 0.34))
        if tau + eps > 0.58:
            sc = 0.58 / (tau + eps)
            tau *= sc; eps *= sc

    rh2p, ra2p, rh1, ra1, rtie = _grid_comp(intercept, slope)
    ch2p, ca2p = rh2p + eps * rh1, ra2p + eps * ra1
    ch1, ca1 = (1.0 - eps - tau) * rh1, (1.0 - eps - tau) * ra1
    ctie = rtie + tau * (rh1 + ra1)
    hr, ar = ch2p + ch1, ca2p + ca1
    p_grid_ml = np.clip(hr + np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62) * ctie, 0.01, 0.99)
    p_log_c = np.clip(p_logit, 0.01, 0.99)

    b_opt = minimize(
        lambda p: float(log_loss(y_home_win, np.clip(expit(float(p[1]) + float(p[2]) * logit(np.clip(float(p[0]) * p_log_c + (1.0 - float(p[0])) * p_grid_ml, 0.01, 0.99))), 0.01, 0.99), sample_weight=rec_w)),
        x0=np.array([0.35, 0.0, 1.00]),
        bounds=[(0.0, 0.65), (-0.06, 0.06), (0.80, 1.15)],
        method="L-BFGS-B",
    )
    w_logit, temp_a, temp_b = (float(b_opt.x[0]), float(b_opt.x[1]), float(b_opt.x[2])) if b_opt.success else (0.35, 0.0, 1.00)

    # Fit 1 single physical scoring-level scalar so E[OT-Adjusted Grid PMF] == recent actual NHL total
    obs_tot = h_sc + a_sc
    target_mean = float(np.average(obs_tot, weights=rec_w_shift))
    t_arr = np.arange(26)

    def _mean_diff_sq(sc_v: float) -> float:
        pmf_s = ot_adjusted_total_pmf(raw_h, raw_a, tau, eps, scale=float(sc_v))
        exp_m = (pmf_s * t_arr[None, :]).sum(axis=1)
        return float((np.average(exp_m, weights=rec_w_shift) - target_mean) ** 2)

    s_opt = minimize_scalar(_mean_diff_sq, bounds=(0.92, 1.12), method="bounded")
    tot_grid_scale = float(s_opt.x) if s_opt.success else 1.0
    pmf_fit = ot_adjusted_total_pmf(raw_h, raw_a, tau, eps, scale=tot_grid_scale)
    mean_shift = float(np.average((pmf_fit * t_arr[None, :]).sum(axis=1) - lam_sum, weights=rec_w_shift))

    return {
        "margin_slope": round(slope, 4),
        "margin_intercept": round(intercept, 4),
        "tau_tie_pull": round(tau, 4),
        "eps_empty_net": round(eps, 4),
        "w_logit_ml": round(w_logit, 4),
        "temp_a": round(temp_a, 4),
        "temp_b": round(temp_b, 4),
        "tot_grid_scale": round(tot_grid_scale, 4),
        "tot_w_sum": 1.0,
        "tot_mean_shift": round(mean_shift, 4),
        "tot_disp": 1.0,
        "tot_platt_a": 0.0,
        "tot_platt_b": 1.0,
    }


def _evaluate_calibrated_oos(
    sub: pd.DataFrame,
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    p_logit: np.ndarray,
    cal: Dict[str, float],
) -> Dict[str, Any]:
    y_home_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    y_is_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)

    lam_sum = raw_h + raw_a
    cd = cal["margin_intercept"] + cal["margin_slope"] * (raw_h - raw_a)
    lam_h = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    tau, eps = cal["tau_tie_pull"], cal["eps_empty_net"]

    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    ph = poisson.pmf(k[None, :], lam_h[:, None]); pa = poisson.pmf(k[None, :], lam_a[:, None])
    ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
    grids = ph[:, :, None] * pa[:, None, :]

    rh2, ra2 = grids[:, margin >= 2].sum(axis=1), grids[:, margin <= -2].sum(axis=1)
    rh1, ra1, rtie = grids[:, margin == 1].sum(axis=1), grids[:, margin == -1].sum(axis=1), grids[:, margin == 0].sum(axis=1)
    cal_h2p, cal_a2p = rh2 + eps * rh1, ra2 + eps * ra1
    cal_h1, cal_a1 = (1.0 - eps - tau) * rh1, (1.0 - eps - tau) * ra1
    cal_tie = rtie + tau * (rh1 + ra1)
    h_reg, a_reg = cal_h2p + cal_h1, cal_a2p + cal_a1
    p_grid_ml = np.clip(h_reg + np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62) * cal_tie, 0.01, 0.99)

    p_blend = np.clip(cal["w_logit_ml"] * p_logit + (1.0 - cal["w_logit_ml"]) * p_grid_ml, 0.01, 0.99)
    cal_home_ml = np.clip(expit(cal["temp_a"] + cal["temp_b"] * logit(p_blend)), 0.01, 0.99)

    ml_acc = float(np.mean((cal_home_ml >= 0.50).astype(int) == y_home_win))
    ml_brier = float(brier_score_loss(y_home_win, cal_home_ml))
    ml_logloss = float(log_loss(y_home_win, cal_home_ml))
    home_bias_pp = round(float((cal_home_ml.mean() - y_home_win.mean()) * 100.0), 2)

    pl_h_brier = float(brier_score_loss(((h_sc - a_sc) >= 2.0).astype(int), np.clip(cal_h2p, 0.01, 0.99)))
    pl_a_brier = float(brier_score_loss(((a_sc - h_sc) >= 2.0).astype(int), np.clip(cal_a2p, 0.01, 0.99)))

    buckets = []
    for lo, hi, lbl in ((0.0, 0.42, "<42%"), (0.42, 0.50, "42–50%"), (0.50, 0.58, "50–58%"), (0.58, 1.01, "58%+")):
        mask = (cal_home_ml >= lo) & (cal_home_ml < hi)
        if mask.any():
            buckets.append({"bucket": lbl, "n": int(mask.sum()), "pred_win_pct": round(float(cal_home_ml[mask].mean() * 100.0), 1), "actual_win_pct": round(float(y_home_win[mask].mean() * 100.0), 1)})

    tot_actual = h_sc + a_sc
    pmf = ot_adjusted_total_pmf(lam_h, lam_a, tau, eps, scale=float(cal.get("tot_grid_scale", 1.0)))
    exp_tot = (pmf * np.arange(pmf.shape[1])[None, :]).sum(axis=1)
    total_bias_goals = round(float(exp_tot.mean() - tot_actual.mean()), 3)

    p55 = _over_prob_from_pmf(pmf, 5.5)
    p60 = _over_prob_from_pmf(pmf, 6.0)
    p65 = _over_prob_from_pmf(pmf, 6.5)
    m60 = tot_actual != 6.0
    ou_summary = [
        {"line": "O/U 5.5", "pred_over_pct": round(float(p55.mean() * 100.0), 1), "actual_over_pct": round(float((tot_actual > 5.5).mean() * 100.0), 1), "acc_pct": round(float(np.mean((p55 >= 0.50) == (tot_actual > 5.5)) * 100.0), 1)},
        {"line": "O/U 6.0", "pred_over_pct": round(float(p60[m60].mean() * 100.0), 1), "actual_over_pct": round(float((tot_actual[m60] > 6.0).mean() * 100.0), 1), "acc_pct": round(float(np.mean((p60[m60] >= 0.50) == (tot_actual[m60] > 6.0)) * 100.0), 1)},
        {"line": "O/U 6.5", "pred_over_pct": round(float(p65.mean() * 100.0), 1), "actual_over_pct": round(float((tot_actual > 6.5).mean() * 100.0), 1), "acc_pct": round(float(np.mean((p65 >= 0.50) == (tot_actual > 6.5)) * 100.0), 1)},
    ]

    return {
        "calibration_check": {
            "obs_ot_so_pct": round(float(y_is_ot.mean() * 100.0), 1),
            "cal_ot_so_pct": round(float(cal_tie.mean() * 100.0), 1),
            "obs_2plus_margin_pct": round(float((np.abs(h_sc - a_sc) >= 2.0).mean() * 100.0), 1),
            "cal_2plus_margin_pct": round(float((cal_h2p + cal_a2p).mean() * 100.0), 1),
            "home_bias_pp": home_bias_pp,
            "total_bias_goals": total_bias_goals,
        },
        "validation": {
            "oof_games": int(len(sub)),
            "ml_accuracy_pct": round(ml_acc * 100.0, 1),
            "ml_brier": round(ml_brier, 4),
            "ml_log_loss": round(ml_logloss, 4),
            "home_bias_pp": home_bias_pp,
            "total_bias_goals": total_bias_goals,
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
    oof_logit: np.ndarray,
) -> Dict[str, Any]:
    valid = (~np.isnan(oof_home)) & (~np.isnan(oof_away)) & (~np.isnan(oof_logit))
    sub = train_df.loc[valid].copy().reset_index(drop=True)
    rh, ra, pl = oof_home[valid], oof_away[valid], oof_logit[valid]
    y_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    y_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)

    split_idx = max(len(sub) // 2, 100)
    fit_cal = _fit_calibration_params(rh[:split_idx], ra[:split_idx], pl[:split_idx], y_win[:split_idx], y_ot[:split_idx], h_sc[:split_idx], a_sc[:split_idx])
    audit = _evaluate_calibrated_oos(sub.iloc[split_idx:].reset_index(drop=True), rh[split_idx:], ra[split_idx:], pl[split_idx:], fit_cal)

    prod_cal = _fit_calibration_params(rh, ra, pl, y_win, y_ot, h_sc, a_sc)
    prod_cal.update(audit["calibration_check"])
    prod_cal["cal_version"] = CAL_VERSION
    return {"calibration": prod_cal, "validation": audit["validation"]}


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train v20 modern (season >= 2025) time-decayed Unified Goal Ridge (unpenalized is_home)
    + deduplicated ML Logistic + Physical OT-Adjusted Score-Grid Totals calibration.
    """
    config.ensure_directories()
    train = feat_df[(feat_df["game_state"] == "post") & (pd.to_numeric(feat_df["season"], errors="coerce") >= 2025)].copy()
    train = train.dropna(subset=["target_home_reg", "target_away_reg", "target_official_total"]).copy()
    train = train.sort_values(by=["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)
    if len(train) < 200:
        raise RuntimeError(f"Insufficient real historical training rows ({len(train)}). Need at least 200.")

    X_home = features.get_side_feature_matrix(train, "home")[SIDE_TRAIN_COLS].copy()
    y_home = train["target_home_reg"].astype(float)
    X_away = features.get_side_feature_matrix(train, "away")[SIDE_TRAIN_COLS].copy()
    y_away = train["target_away_reg"].astype(float)
    X_tot = features.get_total_feature_matrix(train)[TOTAL_TRAIN_COLS].copy()
    y_tot = train["target_official_total"].astype(float)
    y_win = pd.to_numeric(train["home_winner"], errors="coerce").fillna(0).astype(int)

    n = len(train)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w_games = np.exp(-age / TRAIN_DECAY_SCALE_GAMES); w_games /= np.mean(w_games)

    print(f"[model] Training v{CAL_VERSION} Unpenalized-is_home Unified Ridge ({2 * n} team-games) + ML Logit + Physical OT Grid on {n} games...")
    oof_home, oof_away, oof_tot, oof_logit, cv_metrics = _walk_forward_unified_and_tot(X_home, y_home, X_away, y_away, X_tot, y_tot, y_win, w_games)
    audit = _fit_poisson_grid_calibration_and_audit(train, oof_home, oof_away, oof_logit)

    X_u_all, y_u_all, w_u_all = _interleave_home_away(X_home, y_home, X_away, y_away, w_games)
    goal_bundle, alpha_goal = _fit_unpenalized_home_goal_model(X_u_all, y_u_all, w_u_all)
    X_diff_all = (X_home - X_away)[ML_DIFF_COLS].astype(float)
    ml_pipe, best_c = _fit_weighted_logit_ts(X_diff_all, y_win, w_games)
    model_total, alpha_total = _fit_weighted_ridge_ts(X_tot, y_tot, w_games)

    Xh_in, Xa_in = X_home.copy(), X_away.copy()
    Xh_in["is_home"], Xa_in["is_home"] = 1.0, 0.0
    pred_h_in = np.clip(predict_goal_model(goal_bundle, Xh_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_a_in = np.clip(predict_goal_model(goal_bundle, Xa_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_t_in = np.clip(model_total.predict(X_tot), 3.5, 9.5)

    joblib.dump(goal_bundle, config.MODEL_HOME_PKL)
    joblib.dump(goal_bundle, config.MODEL_AWAY_PKL)
    joblib.dump(model_total, config.MODEL_TOTAL_PKL)
    joblib.dump(ml_pipe, MODEL_ML_PKL)

    # Convert unpenalized is_home coef to std=0.5 scale so weights remain 1:1 comparable
    raw_coefs = goal_bundle["ridge"].coef_.copy()
    raw_coefs[-1] = raw_coefs[-1] * (HOME_UNPEN_SCALE * 0.5)
    goal_cols = list(goal_bundle["cols_nh"]) + ["is_home"]
    goal_weights = _extract_feature_weights(raw_coefs, goal_cols)
    ml_weights = _extract_feature_weights(ml_pipe.named_steps["logit"].coef_[0], list(X_diff_all.columns))
    tot_weights = _extract_feature_weights(model_total.named_steps["ridge"].coef_, list(X_tot.columns))

    meta = {
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "n_games": int(n),
        "date_min": str(train["game_date_et"].min()),
        "date_max": str(train["game_date_et"].max()),
        "home_model": {"alpha": round(alpha_goal, 4), "target": "unified_reg_goals_unpen_home", "train_mean_target": round(float(y_home.mean()), 4), "train_mean_pred": round(float(pred_h_in.mean()), 4), **cv_metrics["home_cv"], "features": goal_cols, "weights": goal_weights},
        "away_model": {"alpha": round(alpha_goal, 4), "target": "unified_reg_goals_unpen_home", "train_mean_target": round(float(y_away.mean()), 4), "train_mean_pred": round(float(pred_a_in.mean()), 4), **cv_metrics["away_cv"], "features": goal_cols, "weights": goal_weights},
        "ml_model": {"c": round(best_c, 5), "target": "home_winner_logit", "train_win_rate": round(float(y_win.mean()), 4), "features": list(X_diff_all.columns), "weights": ml_weights},
        "total_model": {"alpha": round(alpha_total, 4), "target": "ot_grid_diagnostic_only", "train_mean_target": round(float(y_tot.mean()), 4), "train_mean_pred": round(float(pred_t_in.mean()), 4), **cv_metrics["tot_cv"], "features": list(X_tot.columns), "weights": tot_weights},
        **audit,
    }
    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    val, cal = audit["validation"], audit["calibration"]
    print(
        f"[model] v{CAL_VERSION} Side CV MAE={cv_metrics['side_cv_mae']} (a={alpha_goal:.1f}) | "
        f"OOS ML={val['ml_accuracy_pct']}% (LL={val['ml_log_loss']}, Brier={val['ml_brier']}, "
        f"HomeBias={val['home_bias_pp']:+.2f}pp, TotBias={val['total_bias_goals']:+.3f}g) | "
        f"OT-Grid scale={cal['tot_grid_scale']} tau={cal['tau_tie_pull']} eps={cal['eps_empty_net']}"
    )
    return meta


def load_models() -> Tuple[Any, Any, Pipeline, Pipeline]:
    if not (config.MODEL_HOME_PKL.exists() and config.MODEL_TOTAL_PKL.exists() and MODEL_ML_PKL.exists()):
        raise FileNotFoundError("Trained model artifacts not found in models/.")
    return joblib.load(config.MODEL_HOME_PKL), joblib.load(config.MODEL_AWAY_PKL), joblib.load(config.MODEL_TOTAL_PKL), joblib.load(MODEL_ML_PKL)


if __name__ == "__main__":
    if not config.GAMES_CSV.exists():
        raise SystemExit("Run ingest.py first to populate data/nhl_games.csv.")
    train_models(features.build_feature_table(pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})))
```


================================================================================
FILE: project.py
================================================================================

```python
from __future__ import annotations

import json
import math
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import poisson

import config
import espn_client
import exchanges
import features
import goalies
import injuries
import model

# Single source of truth imported from config.py (v20)
W_MKT_ML = config.W_MKT_ML
W_MKT_PL = config.W_MKT_PL
W_MKT_TOTAL = config.W_MKT_TOTAL
W_MKT_SIDE = W_MKT_ML

TRUE_EV_ML_MIN = config.TRUE_EV_ML_MIN
PROB_EDGE_ML_MIN = config.PROB_EDGE_ML_MIN
ML_MIN_WIN_PROB = config.ML_MIN_WIN_PROB

TRUE_EV_PL_MIN = config.TRUE_EV_PL_MIN
PROB_EDGE_PL_MIN = config.PROB_EDGE_PL_MIN

TRUE_EV_TOTAL_MIN = config.TRUE_EV_TOTAL_MIN
PROB_EDGE_TOTAL_MIN = config.PROB_EDGE_TOTAL_MIN

STRONG_TRUE_EV_MIN = config.STRONG_TRUE_EV_MIN
SWEET_SPOT_TRUE_EV_MIN = config.SWEET_SPOT_TRUE_EV_MIN
DIAMOND_TRUE_EV_MIN = config.DIAMOND_TRUE_EV_MIN
OUTLIER_EV_ALERT_MIN = config.OUTLIER_EV_ALERT_MIN

LEAN_TRUE_EV_MIN = config.LEAN_TRUE_EV_MIN
LEAN_PROB_EDGE_MIN = config.LEAN_PROB_EDGE_MIN
LEAN_ML_MIN_WIN_PROB = config.LEAN_ML_MIN_WIN_PROB


def load_calibration_params() -> Dict[str, float]:
    defaults = {
        "margin_slope": 1.0, "margin_intercept": 0.0,
        "tau_tie_pull": 0.0, "eps_empty_net": 0.0,
        "w_logit_ml": 0.35, "temp_a": 0.0, "temp_b": 1.0,
        "tot_grid_scale": 1.0, "tot_w_sum": 1.0, "tot_mean_shift": 0.0,
    }
    if not config.MODEL_META_JSON.exists():
        return defaults
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            cal = (json.load(f).get("calibration") or {})
        return {k: float(cal.get(k, v)) for k, v in defaults.items()}
    except Exception:
        return defaults


def american_to_implied_prob(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    return abs(parsed) / (abs(parsed) + 100.0) if parsed < 0 else 100.0 / (parsed + 100.0)


def american_to_profit_per_unit(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    return (100.0 / abs(parsed)) if parsed < 0 else (parsed / 100.0)


def devig_two_way(
    imp_a: Optional[float], imp_b: Optional[float]
) -> Tuple[Optional[float], Optional[float]]:
    if imp_a is None or imp_b is None or (imp_a + imp_b) <= 1e-6:
        return (None, None)
    s = imp_a + imp_b
    return (float(imp_a / s), float(imp_b / s))


def _bayes_market_shrink(p_model: float, p_mkt_novig: Optional[float], w_mkt: float) -> float:
    pm = float(np.clip(p_model, 0.005, 0.995))
    if p_mkt_novig is None or w_mkt <= 0.0:
        return float(np.clip(pm, 0.01, 0.99))
    pk = float(np.clip(p_mkt_novig, 0.005, 0.995))
    return float(np.clip(expit((1.0 - w_mkt) * logit(pm) + w_mkt * logit(pk)), 0.01, 0.99))


def compute_true_ev(
    p_win_decisive: Optional[float], odds: Optional[int], p_push: float = 0.0
) -> Optional[float]:
    if p_win_decisive is None:
        return None
    b = american_to_profit_per_unit(odds)
    if b is None:
        return None
    p_dec = float(np.clip(1.0 - p_push, 0.0, 1.0))
    p_w = float(np.clip(p_win_decisive, 0.0, 1.0))
    return float(p_dec * (p_w * b - (1.0 - p_w)))


def compute_min_playable_odds(
    p_win_decisive: Optional[float], min_ev: float, p_push: float = 0.0
) -> Optional[int]:
    if p_win_decisive is None or p_win_decisive <= 0.01 or p_win_decisive >= 0.99:
        return None
    p_dec = max(1.0 - float(p_push), 1e-6)
    p_w = float(p_win_decisive)
    b_min = ((float(min_ev) / p_dec) + (1.0 - p_w)) / p_w
    if b_min <= 0.01:
        return None
    if b_min >= 1.0:
        return int(math.ceil(b_min * 100.0))
    return int(math.ceil(-100.0 / b_min))


def compute_kelly_stake_from_b(
    p_win_decisive: Optional[float],
    b: Optional[float],
    kelly_fraction: float = config.KELLY_FRACTION,
    min_risk_units: float = config.KELLY_MIN_RISK_UNITS,
    max_risk_units: float = config.KELLY_MAX_RISK_UNITS,
    step_units: float = config.KELLY_STEP_UNITS,
) -> Tuple[float, float]:
    if p_win_decisive is None or b is None or b <= 0.0:
        return (0.0, 0.0)
    p_d = float(np.clip(p_win_decisive, 0.0, 1.0))
    f_full = (p_d * b - (1.0 - p_d)) / b
    if f_full <= 0.0:
        return (0.0, 0.0)
    raw_u = 100.0 * float(kelly_fraction) * f_full
    clamped = float(np.clip(raw_u, min_risk_units, max_risk_units))
    risk_u = float(np.clip(round(round(clamped / step_units) * step_units, 2), min_risk_units, max_risk_units))
    return (risk_u, round(risk_u * b, 2))


def compute_kelly_stake(
    p_win_decisive: Optional[float], odds: Optional[int], p_push: float = 0.0
) -> Tuple[float, float]:
    _ = p_push
    return compute_kelly_stake_from_b(p_win_decisive, american_to_profit_per_unit(odds))


def format_american(odds: Optional[int]) -> str:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return "N/A"
    return f"+{parsed}" if parsed > 0 else str(parsed)


def build_poisson_grid(
    lambda_home: float,
    lambda_away: float,
    max_goals: int = config.POISSON_MAX_GOALS,
    tau_tie: Optional[float] = None,
    eps_en: Optional[float] = None,
) -> Dict[str, Any]:
    if tau_tie is None or eps_en is None:
        cal = load_calibration_params()
        tau = cal["tau_tie_pull"] if tau_tie is None else float(tau_tie)
        eps = cal["eps_empty_net"] if eps_en is None else float(eps_en)
    else:
        tau, eps = float(tau_tie), float(eps_en)

    k = np.arange(0, max_goals + 1)
    p_h = poisson.pmf(k, lambda_home)
    p_a = poisson.pmf(k, lambda_away)
    grid = np.outer(p_h / p_h.sum(), p_a / p_a.sum())
    margin = k[:, None] - k[None, :]

    raw_h2p = float(grid[margin >= 2].sum())
    raw_a2p = float(grid[margin <= -2].sum())
    raw_h1 = float(grid[margin == 1].sum())
    raw_a1 = float(grid[margin == -1].sum())
    raw_tie = float(grid[margin == 0].sum())

    p_home_m15 = raw_h2p + eps * raw_h1
    p_away_m15 = raw_a2p + eps * raw_a1
    p_h1_cal = (1.0 - eps - tau) * raw_h1
    p_a1_cal = (1.0 - eps - tau) * raw_a1
    p_reg_tie = raw_tie + tau * (raw_h1 + raw_a1)
    p_reg_home, p_reg_away = p_home_m15 + p_h1_cal, p_away_m15 + p_a1_cal
    ot_home_share = float(np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_home - p_reg_away), 0.38, 0.62))
    home_win_prob = p_reg_home + ot_home_share * p_reg_tie

    return {
        "grid": grid, "p_reg_home": p_reg_home, "p_reg_away": p_reg_away, "p_reg_tie": p_reg_tie,
        "home_win_prob": home_win_prob, "away_win_prob": 1.0 - home_win_prob,
        "p_home_minus_1_5": p_home_m15, "p_away_plus_1_5": 1.0 - p_home_m15,
        "p_away_minus_1_5": p_away_m15, "p_home_plus_1_5": 1.0 - p_away_m15,
        "p_h1_cal": p_h1_cal, "p_a1_cal": p_a1_cal, "ot_home_share": ot_home_share,
        "tau": tau, "eps": eps,
    }


def _solve_coherent_lambdas(
    lam_home_init: float, lam_away_init: float, target_home_win_prob: float, tau: float, eps: float
) -> Tuple[float, float, Dict[str, Any]]:
    lam_sum = float(np.clip(lam_home_init + lam_away_init, 2.0 * config.MIN_EXPECTED_GOALS, 2.0 * config.MAX_EXPECTED_GOALS))
    max_diff = min(lam_sum - 2.0 * config.MIN_EXPECTED_GOALS, 2.0 * config.MAX_EXPECTED_GOALS - lam_sum)
    lo, hi = -max_diff, max_diff
    target = float(np.clip(target_home_win_prob, 0.02, 0.98))
    p_lo = build_poisson_grid(0.5 * (lam_sum + lo), 0.5 * (lam_sum - lo), tau_tie=tau, eps_en=eps)["home_win_prob"]
    p_hi = build_poisson_grid(0.5 * (lam_sum + hi), 0.5 * (lam_sum - hi), tau_tie=tau, eps_en=eps)["home_win_prob"]
    if target <= p_lo:
        best_diff = lo
    elif target >= p_hi:
        best_diff = hi
    else:
        a_d, b_d = lo, hi
        for _ in range(24):
            mid = 0.5 * (a_d + b_d)
            if build_poisson_grid(0.5 * (lam_sum + mid), 0.5 * (lam_sum - mid), tau_tie=tau, eps_en=eps)["home_win_prob"] < target:
                a_d = mid
            else:
                b_d = mid
        best_diff = 0.5 * (a_d + b_d)
    lh = float(np.clip(0.5 * (lam_sum + best_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
    la = float(np.clip(0.5 * (lam_sum - best_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
    return lh, la, build_poisson_grid(lh, la, tau_tie=tau, eps_en=eps)


def puck_line_prob_and_push_for_spread(
    grid_info: Dict[str, Any], spread: float, is_home: bool
) -> Tuple[float, float]:
    if abs(spread + 1.5) < 1e-6:
        return (grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"], 0.0)
    if abs(spread - 1.5) < 1e-6:
        return (grid_info["p_home_plus_1_5"] if is_home else grid_info["p_away_plus_1_5"], 0.0)
    if abs(spread + 1.0) < 1e-6:
        p_2p = grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"]
        p_r1 = grid_info["p_h1_cal"] if is_home else grid_info["p_a1_cal"]
        ot_w = grid_info["ot_home_share"] if is_home else (1.0 - grid_info["ot_home_share"])
        p_push = p_r1 + ot_w * grid_info["p_reg_tie"]
        dec = max(1.0 - p_push, 1e-9)
        return (float(np.clip(p_2p / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))
    if abs(spread - 1.0) < 1e-6:
        p_o2 = grid_info["p_away_minus_1_5"] if is_home else grid_info["p_home_minus_1_5"]
        p_o1 = grid_info["p_a1_cal"] if is_home else grid_info["p_h1_cal"]
        ot_o = (1.0 - grid_info["ot_home_share"]) if is_home else grid_info["ot_home_share"]
        p_push = p_o1 + ot_o * grid_info["p_reg_tie"]
        dec = max(1.0 - p_push, 1e-9)
        return (float(np.clip((1.0 - p_o2 - p_push) / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))
    grid = grid_info["grid"]
    k = np.arange(0, grid.shape[0])
    margin = (k[:, None] - k[None, :]) if is_home else (k[None, :] - k[:, None])
    if spread < 0:
        return (float(grid[margin >= math.floor(abs(spread)) + 1].sum()), 0.0)
    if spread < 1.0:
        return (grid_info["home_win_prob"] if is_home else grid_info["away_win_prob"], 0.0)
    return (1.0 - float(grid[margin <= -(math.floor(spread) + 1)].sum()), 0.0)


def puck_line_prob_for_spread(grid_info: Dict[str, Any], spread: float, is_home: bool) -> float:
    return puck_line_prob_and_push_for_spread(grid_info, spread, is_home)[0]


def discrete_total_probs_from_pmf(pmf: np.ndarray, book_total: float) -> Dict[str, float]:
    t = np.arange(len(pmf))
    p_over_raw = float(pmf[t > book_total + 1e-9].sum())
    p_under_raw = float(pmf[t < book_total - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_total) <= 1e-9].sum())
    dec = p_over_raw + p_under_raw
    p_ov = float(np.clip(p_over_raw / dec, 0.01, 0.99)) if dec > 1e-9 else 0.5
    return {"p_over_raw": p_over_raw, "p_under_raw": p_under_raw, "p_push": p_push, "over_prob": p_ov, "under_prob": 1.0 - p_ov}


def discrete_total_probs(lambda_total: float, book_total: float) -> Dict[str, float]:
    cal = load_calibration_params()
    half = float(lambda_total) * 0.5
    pmf = model.ot_adjusted_total_pmf(np.array([half]), np.array([half]), cal["tau_tie_pull"], cal["eps_empty_net"], scale=1.0)[0]
    return discrete_total_probs_from_pmf(pmf, book_total)


def _empty_ex_meta(prefix: str) -> Dict[str, Any]:
    return {
        f"{prefix}_venue": "", f"{prefix}_exec_mode": "", f"{prefix}_contract": "",
        f"{prefix}_price": None, f"{prefix}_max_price": None, f"{prefix}_fee_c": None,
        f"{prefix}_taker_ev": None, f"{prefix}_taker_price": None, f"{prefix}_taker_venue": "", f"{prefix}_taker_max_price": None,
        f"{prefix}_maker_ev": None, f"{prefix}_maker_price": None, f"{prefix}_maker_venue": "", f"{prefix}_maker_max_price": None,
        f"{prefix}_min_odds": None, f"{prefix}_outlier": 0,
    }


def _eval_exchange_quotes(
    win_prob: float, quotes: List[Dict[str, Any]], min_ev: float, min_edge: float,
) -> Optional[Dict[str, Any]]:
    tight = [q for q in quotes if float(q["spread"]) <= config.EXCHANGE_MAX_SPREAD_PRIOR and config.EXCHANGE_MIN_PRICE <= float(q["ask"]) <= config.EXCHANGE_MAX_PRICE]
    if not tight:
        return None
    best_taker: Optional[Dict[str, Any]] = None
    best_maker: Optional[Dict[str, Any]] = None
    for q in tight:
        t_ev, t_edge, t_cost = exchanges.calc_ev_for_price(win_prob, q["ask"], q["taker_coef"])
        t_rec = {
            "venue": q["venue"], "contract": q["contract"], "price": round(float(q["ask"]), 2),
            "ev": float(t_ev), "edge": float(t_edge), "cost": float(t_cost),
            "fee_c": round(exchanges.calc_fee_per_contract(q["ask"], q["taker_coef"]) * 100.0, 2),
            "max_price": exchanges.solve_max_buy_price(win_prob, q["taker_coef"], min_ev),
        }
        # Prefer YES contract on tied EV so instructions read cleanly on the chosen team
        if best_taker is None or t_ev > best_taker["ev"] + 1e-4 or (abs(t_ev - best_taker["ev"]) <= 1e-4 and q["contract"] == "YES" and best_taker["contract"] != "YES"):
            best_taker = t_rec

        mk_px = exchanges.maker_limit_price(q["bid"], q["ask"])
        m_ev, m_edge, m_cost = exchanges.calc_ev_for_price(win_prob, mk_px, q["maker_coef"])
        m_rec = {
            "venue": q["venue"], "contract": q["contract"], "price": round(float(mk_px), 2),
            "ev": float(m_ev), "edge": float(m_edge), "cost": float(m_cost),
            "fee_c": round(exchanges.calc_fee_per_contract(mk_px, q["maker_coef"]) * 100.0, 2),
            "max_price": exchanges.solve_max_buy_price(win_prob, q["maker_coef"], min_ev),
        }
        if best_maker is None or m_ev > best_maker["ev"] + 1e-4 or (abs(m_ev - best_maker["ev"]) <= 1e-4 and q["contract"] == "YES" and best_maker["contract"] != "YES"):
            best_maker = m_rec

    assert best_taker is not None and best_maker is not None
    t_pass = best_taker["ev"] >= min_ev and best_taker["edge"] >= min_edge
    m_pass = best_maker["ev"] >= min_ev and best_maker["edge"] >= min_edge
    if t_pass:
        active, mode = best_taker, "QUICK_OK"
    elif m_pass:
        active, mode = best_maker, "LIMIT_ONLY"
    else:
        active, mode = best_maker, ""
    return {"qualifies": bool(t_pass or m_pass), "mode": mode, "active": active, "taker": best_taker, "maker": best_maker}


def _pack_ex_meta(prefix: str, res: Dict[str, Any]) -> Dict[str, Any]:
    act, tk, mk = res["active"], res["taker"], res["maker"]
    return {
        f"{prefix}_venue": act["venue"], f"{prefix}_exec_mode": res["mode"], f"{prefix}_contract": act["contract"],
        f"{prefix}_price": act["price"], f"{prefix}_max_price": act["max_price"], f"{prefix}_fee_c": act["fee_c"],
        f"{prefix}_taker_ev": round(tk["ev"], 4), f"{prefix}_taker_price": tk["price"], f"{prefix}_taker_venue": tk["venue"], f"{prefix}_taker_max_price": tk["max_price"],
        f"{prefix}_maker_ev": round(mk["ev"], 4), f"{prefix}_maker_price": mk["price"], f"{prefix}_maker_venue": mk["venue"], f"{prefix}_maker_max_price": mk["max_price"],
        f"{prefix}_min_odds": exchanges.price_to_american(act["max_price"]) if act["max_price"] else None,
        f"{prefix}_outlier": int(res["qualifies"] and act["ev"] >= OUTLIER_EV_ALERT_MIN),
    }


def _game_exchange_bundle(
    ex_map: Optional[Dict[Tuple[str, str], Dict[str, Any]]], away: str, home: str
) -> Dict[str, Any]:
    if not ex_map:
        return {}
    return ex_map.get((away, home)) or ex_map.get((home, away)) or {}


def _evaluate_matchup_markets(
    row: pd.Series,
    lambda_home: float,
    lambda_away: float,
    lambda_total: float,
    tot_pmf: np.ndarray,
    grid_info: Dict[str, Any],
    ex_bundle: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    home, away = str(row["home_team"]), str(row["away_team"])
    bundle = ex_bundle or {}
    home_win_raw, away_win_raw = float(grid_info["home_win_prob"]), float(grid_info["away_win_prob"])

    home_ml_dk = espn_client.parse_american_odds(row.get("home_ml"))
    away_ml_dk = espn_client.parse_american_odds(row.get("away_ml"))
    home_ml_imp_dk, away_ml_imp_dk = american_to_implied_prob(home_ml_dk), american_to_implied_prob(away_ml_dk)
    dk_home_nv, _ = devig_two_way(home_ml_imp_dk, away_ml_imp_dk)

    # 1. MONEYLINE (W_MKT_ML = 0.55)
    ml_mids: List[float] = []
    ml_venues_seen: List[str] = []
    ml_quotes_by_team: Dict[str, List[Dict[str, Any]]] = {home: [], away: []}
    for venue in ("KAL", "PMUS"):
        vml = (bundle.get(venue) or {}).get("ml") or {}
        if home in vml:
            q = vml[home]
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                ml_mids.append(q["yes_mid"]); ml_venues_seen.append(venue)
            ml_quotes_by_team[home].append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            ml_quotes_by_team[away].append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
        if away in vml:
            q = vml[away]
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                ml_mids.append(round(1.0 - q["yes_mid"], 4)); ml_venues_seen.append(venue)
            ml_quotes_by_team[away].append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            ml_quotes_by_team[home].append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})

    home_ml_nv = float(np.mean(ml_mids)) if ml_mids else dk_home_nv
    mkt_source_ml = "+".join(dict.fromkeys(ml_venues_seen)) if ml_mids else ("DK" if dk_home_nv is not None else "")
    home_win_prob = _bayes_market_shrink(home_win_raw, home_ml_nv, W_MKT_ML)
    away_win_prob = 1.0 - home_win_prob

    ml_meta = _empty_ex_meta("ml")
    ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
    ml_prob, ml_imp, ml_ev, ml_lean, ml_lean_ev = max(home_win_prob, away_win_prob), None, None, "", None
    ex_ml_cands, ex_ml_leans, ex_ml_all = [], [], []
    for t_abbr, side_nm, p_w in ((home, "home", home_win_prob), (away, "away", away_win_prob)):
        res = _eval_exchange_quotes(p_w, ml_quotes_by_team[t_abbr], TRUE_EV_ML_MIN, PROB_EDGE_ML_MIN)
        if res is None:
            continue
        act = res["active"]
        ex_ml_all.append((act["ev"], p_w, act["cost"], res))
        if res["qualifies"] and p_w >= ML_MIN_WIN_PROB:
            ex_ml_cands.append((act["ev"], t_abbr, side_nm, p_w, res))
        elif act["ev"] >= LEAN_TRUE_EV_MIN and act["edge"] >= LEAN_PROB_EDGE_MIN and p_w >= LEAN_ML_MIN_WIN_PROB:
            ex_ml_leans.append((act["ev"], f"{t_abbr} ML ({int(round(act['price']*100))}¢ {act['venue']})"))

    if ex_ml_all:
        if ex_ml_cands:
            ex_ml_cands.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_team, ml_side, ml_prob, sel = ex_ml_cands[0]
            act = sel["active"]
            ml_odds, ml_imp = exchanges.price_to_american(act["price"]), round(act["cost"], 4)
            ml_pick = f"{ml_team} ML ({int(round(act['price']*100))}¢ {act['venue']})"
            ml_sweet = int(ml_ev >= SWEET_SPOT_TRUE_EV_MIN)
            ml_stake, _ = compute_kelly_stake_from_b(ml_prob, (1.0 - act["cost"]) / act["cost"])
            ml_meta = _pack_ex_meta("ml", sel)
        else:
            ex_ml_all.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_prob, ml_imp, sel = ex_ml_all[0]
            ml_meta = _pack_ex_meta("ml", sel)
            if ex_ml_leans:
                ex_ml_leans.sort(key=lambda x: x[0], reverse=True)
                ml_lean_ev, ml_lean = ex_ml_leans[0]
    else:
        dk_cands, dk_leans, dk_all = [], [], []
        for t_abbr, side_nm, odds_v, p_w, imp_p in ((home, "home", home_ml_dk, home_win_prob, home_ml_imp_dk), (away, "away", away_ml_dk, away_win_prob, away_ml_imp_dk)):
            ev_v = compute_true_ev(p_w, odds_v)
            if ev_v is None or odds_v is None or imp_p is None:
                continue
            dk_all.append((ev_v, p_w, imp_p))
            if ev_v >= TRUE_EV_ML_MIN and (p_w - imp_p) >= PROB_EDGE_ML_MIN and p_w >= ML_MIN_WIN_PROB:
                dk_cands.append((ev_v, t_abbr, side_nm, odds_v, p_w, imp_p))
            elif ev_v >= LEAN_TRUE_EV_MIN and (p_w - imp_p) >= LEAN_PROB_EDGE_MIN and p_w >= LEAN_ML_MIN_WIN_PROB:
                dk_leans.append((ev_v, f"{t_abbr} ML ({format_american(odds_v)})"))
        if dk_cands:
            dk_cands.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_team, ml_side, ml_odds, ml_prob, ml_imp = dk_cands[0]
            ml_pick = f"{ml_team} ML ({format_american(ml_odds)})"
            ml_sweet = int(ml_ev >= SWEET_SPOT_TRUE_EV_MIN)
            ml_stake, _ = compute_kelly_stake(ml_prob, ml_odds)
            ml_meta.update({"ml_venue": "DK", "ml_exec_mode": "BOOK", "ml_min_odds": compute_min_playable_odds(ml_prob, TRUE_EV_ML_MIN), "ml_outlier": int(ml_ev >= OUTLIER_EV_ALERT_MIN)})
        elif dk_all:
            dk_all.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_prob, ml_imp = dk_all[0]
            if dk_leans:
                dk_leans.sort(key=lambda x: x[0], reverse=True)
                ml_lean_ev, ml_lean = dk_leans[0]

    # 2. PUCK LINE ±1.5 (Primary orientation ONLY: favorite -1.5 / underdog +1.5; W_MKT_PL = 0.85)
    home_spread_dk = espn_client.safe_float(row.get("home_spread"))
    away_spread_dk = espn_client.safe_float(row.get("away_spread"))
    if home_spread_dk is not None and away_spread_dk is None:
        away_spread_dk = round(-home_spread_dk, 2)
    elif away_spread_dk is not None and home_spread_dk is None:
        home_spread_dk = round(-away_spread_dk, 2)
    home_sp_odds_dk = espn_client.parse_american_odds(row.get("home_spread_odds"))
    away_sp_odds_dk = espn_client.parse_american_odds(row.get("away_spread_odds"))
    home_pl_imp_dk, away_pl_imp_dk = american_to_implied_prob(home_sp_odds_dk), american_to_implied_prob(away_sp_odds_dk)
    dk_home_pl_nv, _ = devig_two_way(home_pl_imp_dk, away_pl_imp_dk)

    if home_ml_nv is not None:
        primary_fav = home if home_ml_nv >= 0.50 else away
    elif home_spread_dk is not None:
        primary_fav = home if home_spread_dk < 0 else away
    else:
        primary_fav = home if home_win_raw >= 0.50 else away

    pl_quotes: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    pl_mids_primary: List[float] = []
    pl_venues_seen: List[str] = []
    for venue in ("KAL", "PMUS"):
        for (fav_t, ln), q in ((bundle.get(venue) or {}).get("spreads") or {}).items():
            if abs(abs(ln) - 1.5) > 1e-4 or fav_t != primary_fav:
                continue
            opp_t = away if fav_t == home else home
            pl_quotes.setdefault((fav_t, -1.5), []).append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            pl_quotes.setdefault((opp_t, 1.5), []).append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                pl_venues_seen.append(venue)
                pl_mids_primary.append(q["yes_mid"] if fav_t == home else round(1.0 - q["yes_mid"], 4))

    eff_home_sp = -1.5 if primary_fav == home else 1.5
    if pl_mids_primary:
        home_pl_nv, mkt_source_pl = float(np.mean(pl_mids_primary)), "+".join(dict.fromkeys(pl_venues_seen))
    else:
        eff_home_sp = home_spread_dk if home_spread_dk is not None else eff_home_sp
        home_pl_nv, mkt_source_pl = dk_home_pl_nv, ("DK" if dk_home_pl_nv is not None else "")

    eff_away_sp = round(-eff_home_sp, 2)
    home_pl_raw, home_pl_push = puck_line_prob_and_push_for_spread(grid_info, eff_home_sp, is_home=True)
    _, away_pl_push = puck_line_prob_and_push_for_spread(grid_info, eff_away_sp, is_home=False)
    home_pl_prob = _bayes_market_shrink(home_pl_raw, home_pl_nv, W_MKT_PL)
    away_pl_prob = 1.0 - home_pl_prob

    pl_meta = _empty_ex_meta("pl")
    pl_pick, pl_team, pl_side, pl_line, pl_odds, pl_sweet, pl_stake = "PASS", "", "", eff_home_sp, None, 0, 0.0
    pl_prob, pl_imp, pl_ev, pl_lean, pl_lean_ev = None, None, None, "", None
    ex_pl_cands, ex_pl_leans, ex_pl_all = [], [], []
    for (t_abbr, sp_ln), qlist in pl_quotes.items():
        is_h = t_abbr == home
        p_raw_s, _ = puck_line_prob_and_push_for_spread(grid_info, sp_ln, is_home=is_h)
        t_mids = [q["bid"] + 0.5 * q["spread"] for q in qlist if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR]
        p_shr = _bayes_market_shrink(p_raw_s, float(np.mean(t_mids)) if t_mids else None, W_MKT_PL)
        res = _eval_exchange_quotes(p_shr, qlist, TRUE_EV_PL_MIN, PROB_EDGE_PL_MIN)
        if res is None:
            continue
        act = res["active"]
        sign_s = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
        ex_pl_all.append((act["ev"], sp_ln, p_shr, act["cost"], res))
        if res["qualifies"]:
            ex_pl_cands.append((act["ev"], t_abbr, "home" if is_h else "away", sp_ln, p_shr, res))
        elif act["ev"] >= LEAN_TRUE_EV_MIN and act["edge"] >= LEAN_PROB_EDGE_MIN:
            ex_pl_leans.append((act["ev"], f"{t_abbr} {sign_s} ({int(round(act['price']*100))}¢ {act['venue']})"))

    if ex_pl_all:
        if ex_pl_cands:
            ex_pl_cands.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_team, pl_side, pl_line, pl_prob, sel = ex_pl_cands[0]
            act = sel["active"]
            pl_odds, pl_imp = exchanges.price_to_american(act["price"]), round(act["cost"], 4)
            sign_s = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
            pl_pick = f"{pl_team} {sign_s} ({int(round(act['price']*100))}¢ {act['venue']})"
            pl_sweet = int(pl_ev >= SWEET_SPOT_TRUE_EV_MIN)
            pl_stake, _ = compute_kelly_stake_from_b(pl_prob, (1.0 - act["cost"]) / act["cost"])
            pl_meta = _pack_ex_meta("pl", sel)
        else:
            ex_pl_all.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_line, pl_prob, pl_imp, sel = ex_pl_all[0]
            pl_meta = _pack_ex_meta("pl", sel)
            if ex_pl_leans:
                ex_pl_leans.sort(key=lambda x: x[0], reverse=True)
                pl_lean_ev, pl_lean = ex_pl_leans[0]
    else:
        dk_cands, dk_leans, dk_all = [], [], []
        for t_abbr, side_nm, sp_ln, odds_v, p_w, imp_p, push_p in (
            (home, "home", home_spread_dk, home_sp_odds_dk, home_pl_prob, home_pl_imp_dk, home_pl_push),
            (away, "away", away_spread_dk, away_sp_odds_dk, away_pl_prob, away_pl_imp_dk, away_pl_push),
        ):
            ev_v = compute_true_ev(p_w, odds_v, p_push=push_p)
            if ev_v is None or sp_ln is None or odds_v is None or imp_p is None:
                continue
            sign_s = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
            dk_all.append((ev_v, sp_ln, p_w, imp_p))
            if ev_v >= TRUE_EV_PL_MIN and (p_w - imp_p) >= PROB_EDGE_PL_MIN:
                dk_cands.append((ev_v, t_abbr, side_nm, sp_ln, odds_v, p_w, imp_p, push_p))
            elif ev_v >= LEAN_TRUE_EV_MIN and (p_w - imp_p) >= LEAN_PROB_EDGE_MIN:
                dk_leans.append((ev_v, f"{t_abbr} {sign_s} ({format_american(odds_v)})"))
        if dk_cands:
            dk_cands.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp, push_sel = dk_cands[0]
            sign_s = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
            pl_pick = f"{pl_team} {sign_s} ({format_american(pl_odds)})"
            pl_sweet = int(pl_ev >= SWEET_SPOT_TRUE_EV_MIN)
            pl_stake, _ = compute_kelly_stake(pl_prob, pl_odds, p_push=push_sel)
            pl_meta.update({"pl_venue": "DK", "pl_exec_mode": "BOOK", "pl_min_odds": compute_min_playable_odds(pl_prob, TRUE_EV_PL_MIN, push_sel), "pl_outlier": int(pl_ev >= OUTLIER_EV_ALERT_MIN)})
        elif dk_all:
            dk_all.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_line, pl_prob, pl_imp = dk_all[0]
            if dk_leans:
                dk_leans.sort(key=lambda x: x[0], reverse=True)
                pl_lean_ev, pl_lean = dk_leans[0]

    # Single-Best-Side Rule
    if ml_pick != "PASS" and pl_pick != "PASS" and ml_team == pl_team:
        if (pl_ev or 0.0) >= (ml_ev or 0.0):
            ml_lean, ml_lean_ev = ml_pick, ml_ev
            ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake, ml_meta = "PASS", "", "", None, 0, 0.0, _empty_ex_meta("ml")
        else:
            pl_lean, pl_lean_ev = pl_pick, pl_ev
            pl_pick, pl_team, pl_side, pl_odds, pl_sweet, pl_stake, pl_meta = "PASS", "", "", None, 0, 0.0, _empty_ex_meta("pl")

    # 3. GAME TOTALS — Physical OT-Adjusted Score-Grid PMF (W_MKT_TOTAL = 0.90)
    tot_line_dk = espn_client.safe_float(row.get("total_line"))
    over_odds_dk = espn_client.parse_american_odds(row.get("over_odds"))
    under_odds_dk = espn_client.parse_american_odds(row.get("under_odds"))
    over_imp_dk, under_imp_dk = american_to_implied_prob(over_odds_dk), american_to_implied_prob(under_odds_dk)
    dk_over_nv, _ = devig_two_way(over_imp_dk, under_imp_dk)

    tot_quotes: Dict[Tuple[str, float], List[Dict[str, Any]]] = {}
    tot_mids_by_line: Dict[float, List[float]] = {}
    tot_venues_by_line: Dict[float, List[str]] = {}
    for venue in ("KAL", "PMUS"):
        for ln, q in ((bundle.get(venue) or {}).get("totals") or {}).items():
            if ln not in (5.5, 6.5):
                continue
            tot_quotes.setdefault(("OVER", ln), []).append({"venue": venue, "contract": "YES", "bid": q["yes_bid"], "ask": q["yes_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            tot_quotes.setdefault(("UNDER", ln), []).append({"venue": venue, "contract": "NO", "bid": q["no_bid"], "ask": q["no_ask"], "spread": q["spread"], "taker_coef": q["taker_coef"], "maker_coef": q["maker_coef"]})
            if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR:
                tot_mids_by_line.setdefault(ln, []).append(q["yes_mid"])
                tot_venues_by_line.setdefault(ln, []).append(venue)

    if tot_mids_by_line:
        eval_line = float(tot_line_dk) if tot_line_dk in tot_mids_by_line else min(tot_mids_by_line.keys(), key=lambda x: abs(float(np.mean(tot_mids_by_line[x])) - 0.50))
        over_nv = float(np.mean(tot_mids_by_line[eval_line]))
        mkt_source_tot = "+".join(dict.fromkeys(tot_venues_by_line[eval_line]))
    else:
        eval_line = float(tot_line_dk) if tot_line_dk is not None else 6.0
        over_nv = dk_over_nv
        mkt_source_tot = "DK" if dk_over_nv is not None else ""

    tp_base = discrete_total_probs_from_pmf(tot_pmf, eval_line)
    over_raw, push_prob = tp_base["over_prob"], tp_base["p_push"]
    over_prob = _bayes_market_shrink(over_raw, over_nv, W_MKT_TOTAL) if over_nv is not None else over_raw
    under_prob = 1.0 - over_prob

    tot_meta = _empty_ex_meta("total")
    tot_pick, tot_side, tot_ln, tot_odds, tot_sweet, tot_stake = "PASS", "", eval_line, None, 0, 0.0
    tot_prob, tot_imp, tot_ev, tot_lean, tot_lean_ev = None, None, None, "", None
    ex_t_cands, ex_t_leans, ex_t_all = [], [], []
    for (side_nm, ln), qlist in tot_quotes.items():
        tp = discrete_total_probs_from_pmf(tot_pmf, ln)
        p_raw_s = tp["over_prob"] if side_nm == "OVER" else tp["under_prob"]
        t_mids = [q["bid"] + 0.5 * q["spread"] for q in qlist if q["spread"] <= config.EXCHANGE_MAX_SPREAD_PRIOR]
        p_shr = _bayes_market_shrink(p_raw_s, float(np.mean(t_mids)) if t_mids else None, W_MKT_TOTAL)
        res = _eval_exchange_quotes(p_shr, qlist, TRUE_EV_TOTAL_MIN, PROB_EDGE_TOTAL_MIN)
        if res is None:
            continue
        act = res["active"]
        ex_t_all.append((act["ev"], ln, p_shr, act["cost"], res))
        if res["qualifies"]:
            ex_t_cands.append((act["ev"], side_nm, ln, p_shr, res))
        elif act["ev"] >= LEAN_TRUE_EV_MIN and act["edge"] >= LEAN_PROB_EDGE_MIN:
            ex_t_leans.append((act["ev"], f"{side_nm} {ln:g} ({int(round(act['price']*100))}¢ {act['venue']})"))

    if ex_t_all:
        if ex_t_cands:
            ex_t_cands.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_side, tot_ln, tot_prob, sel = ex_t_cands[0]
            act = sel["active"]
            tot_odds, tot_imp = exchanges.price_to_american(act["price"]), round(act["cost"], 4)
            tot_pick = f"{tot_side} {tot_ln:g} ({int(round(act['price']*100))}¢ {act['venue']})"
            tot_sweet = int(tot_ev >= SWEET_SPOT_TRUE_EV_MIN)
            tot_stake, _ = compute_kelly_stake_from_b(tot_prob, (1.0 - act["cost"]) / act["cost"])
            tot_meta = _pack_ex_meta("total", sel)
        else:
            ex_t_all.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_ln, tot_prob, tot_imp, sel = ex_t_all[0]
            tot_meta = _pack_ex_meta("total", sel)
            if ex_t_leans:
                ex_t_leans.sort(key=lambda x: x[0], reverse=True)
                tot_lean_ev, tot_lean = ex_t_leans[0]
    else:
        dk_cands, dk_leans, dk_all = [], [], []
        for side_nm, odds_v, p_w, imp_p in (("OVER", over_odds_dk, over_prob, over_imp_dk), ("UNDER", under_odds_dk, under_prob, under_imp_dk)):
            ev_v = compute_true_ev(p_w, odds_v, p_push=push_prob) if tot_line_dk is not None else None
            if ev_v is None or tot_line_dk is None or odds_v is None or imp_p is None:
                continue
            dk_all.append((ev_v, p_w, imp_p))
            if ev_v >= TRUE_EV_TOTAL_MIN and (p_w - imp_p) >= PROB_EDGE_TOTAL_MIN:
                dk_cands.append((ev_v, side_nm, tot_line_dk, odds_v, p_w, imp_p))
            elif ev_v >= LEAN_TRUE_EV_MIN and (p_w - imp_p) >= LEAN_PROB_EDGE_MIN:
                dk_leans.append((ev_v, f"{side_nm} {tot_line_dk:g} ({format_american(odds_v)})"))
        if dk_cands:
            dk_cands.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_side, tot_ln, tot_odds, tot_prob, tot_imp = dk_cands[0]
            tot_pick = f"{tot_side} {tot_ln:g} ({format_american(tot_odds)})"
            tot_sweet = int(tot_ev >= SWEET_SPOT_TRUE_EV_MIN)
            tot_stake, _ = compute_kelly_stake(tot_prob, tot_odds, p_push=push_prob)
            tot_meta.update({"total_venue": "DK", "total_exec_mode": "BOOK", "total_min_odds": compute_min_playable_odds(tot_prob, TRUE_EV_TOTAL_MIN, push_prob), "total_outlier": int(tot_ev >= OUTLIER_EV_ALERT_MIN)})
        elif dk_all:
            dk_all.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_prob, tot_imp = dk_all[0]
            if dk_leans:
                dk_leans.sort(key=lambda x: x[0], reverse=True)
                tot_lean_ev, tot_lean = dk_leans[0]

    return {
        "regime": config.REGIME_VERSION,
        "lambda_home": round(lambda_home, 3), "lambda_away": round(lambda_away, 3), "lambda_total": round(lambda_total, 3),
        "reg_tie_prob": round(grid_info["p_reg_tie"], 4),
        "raw_home_win_prob": round(home_win_raw, 4), "raw_away_win_prob": round(away_win_raw, 4),
        "raw_home_pl_prob": round(home_pl_raw, 4), "raw_away_pl_prob": round(1.0 - home_pl_raw, 4),
        "raw_over_prob": round(over_raw, 4), "raw_under_prob": round(1.0 - over_raw, 4),
        "mkt_home_nv": round(home_ml_nv, 4) if home_ml_nv is not None else None,
        "mkt_home_pl_nv": round(home_pl_nv, 4) if home_pl_nv is not None else None,
        "mkt_over_nv": round(over_nv, 4) if over_nv is not None else None,
        "mkt_source_ml": mkt_source_ml, "mkt_source_pl": mkt_source_pl, "mkt_source_tot": mkt_source_tot,
        "home_win_prob": round(home_win_prob, 4), "away_win_prob": round(away_win_prob, 4),
        "home_pl_prob": round(home_pl_prob, 4), "away_pl_prob": round(away_pl_prob, 4),
        "p_home_minus_1_5": round(grid_info["p_home_minus_1_5"], 4), "p_away_minus_1_5": round(grid_info["p_away_minus_1_5"], 4),
        "over_prob": round(over_prob, 4), "under_prob": round(under_prob, 4), "total_push_prob": round(push_prob, 4),
        "home_ml": home_ml_dk, "away_ml": away_ml_dk, "home_spread": home_spread_dk, "away_spread": away_spread_dk,
        "home_spread_odds": home_sp_odds_dk, "away_spread_odds": away_sp_odds_dk,
        "total_line": tot_ln, "over_odds": over_odds_dk, "under_odds": under_odds_dk,
        "ml_pick": ml_pick, "ml_team": ml_team, "ml_side": ml_side, "ml_odds": ml_odds,
        "ml_prob": round(ml_prob, 4) if ml_prob is not None else None, "ml_imp_prob": round(ml_imp, 4) if ml_imp is not None else None,
        "ml_ev": round(ml_ev, 4) if ml_ev is not None else None, "ml_sweet": ml_sweet, "ml_stake": ml_stake,
        "ml_lean": ml_lean, "ml_lean_ev": round(ml_lean_ev, 4) if ml_lean_ev is not None else None,
        "pl_pick": pl_pick, "pl_team": pl_team, "pl_side": pl_side, "pl_line": pl_line, "pl_odds": pl_odds,
        "pl_prob": round(pl_prob, 4) if pl_prob is not None else None, "pl_imp_prob": round(pl_imp, 4) if pl_imp is not None else None,
        "pl_ev": round(pl_ev, 4) if pl_ev is not None else None, "pl_sweet": pl_sweet, "pl_stake": pl_stake,
        "pl_lean": pl_lean, "pl_lean_ev": round(pl_lean_ev, 4) if pl_lean_ev is not None else None,
        "total_pick": tot_pick, "total_side": tot_side, "total_odds": tot_odds,
        "total_prob": round(tot_prob, 4) if tot_prob is not None else None, "total_imp_prob": round(tot_imp, 4) if tot_imp is not None else None,
        "total_ev": round(tot_ev, 4) if tot_ev is not None else None, "total_sweet": tot_sweet, "total_stake": tot_stake,
        "total_lean": tot_lean, "total_lean_ev": round(tot_lean_ev, 4) if tot_lean_ev is not None else None,
        **ml_meta, **pl_meta, **tot_meta,
    }


def _apply_heat_caps(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    out = df.copy()
    stake_cols = ("ml_stake", "pl_stake", "total_stake")
    step, floor_u = float(config.KELLY_STEP_UNITS), float(config.KELLY_MIN_RISK_UNITS)
    game_cap, day_cap = float(config.MAX_GAME_EXPOSURE_UNITS), float(config.MAX_DAILY_EXPOSURE_UNITS)
    pre_mask = out["game_state"].astype(str).str.lower() == "pre"
    if not pre_mask.any():
        return out
    for idx in out.index[pre_mask]:
        vals = [float(espn_client.safe_float(out.at[idx, c]) or 0.0) for c in stake_cols]
        g_sum = sum(vals)
        if g_sum > game_cap + 1e-6:
            sc = game_cap / g_sum
            for c, v in zip(stake_cols, vals):
                out.at[idx, c] = round(max(floor_u, round((v * sc) / step) * step), 2) if v > 0 else 0.0
    total_open = sum(float(pd.to_numeric(out.loc[pre_mask, c], errors="coerce").fillna(0.0).sum()) for c in stake_cols)
    if total_open > day_cap + 1e-6 and total_open > 0.0:
        sc = day_cap / total_open
        for c in stake_cols:
            vals = pd.to_numeric(out.loc[pre_mask, c], errors="coerce").fillna(0.0)
            out.loc[pre_mask, c] = vals.apply(lambda v: round(max(floor_u, round((v * sc) / step) * step), 2) if v > 0 else 0.0)
    return out


def project_slate(
    feat_df: pd.DataFrame, target_date_et: str,
    use_dailyfaceoff: bool = True,
    exchange_quotes: Optional[Dict[Tuple[str, str], Dict[str, Any]]] = None,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    slate = feat_df[feat_df["game_date_et"].astype(str) == str(target_date_et)].copy()
    if slate.empty:
        return pd.DataFrame(), {}
    slate = slate.sort_values(by=["commence_time_utc", "game_id"]).reset_index(drop=True)

    goal_bundle, _, _, model_ml = model.load_models()
    cal = load_calibration_params()
    b2b_def_eff = model.extract_b2b_def_effect(goal_bundle, fallback=goalies.AVG_B2B_BACKUP_PENALTY)

    X_home = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
    X_away = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
    Xh_u, Xa_u = X_home.copy(), X_away.copy()
    Xh_u["is_home"], Xa_u["is_home"] = 1.0, 0.0
    raw_lam_h = model.predict_goal_model(goal_bundle, Xh_u)
    raw_lam_a = model.predict_goal_model(goal_bundle, Xa_u)
    p_logit_ml = model_ml.predict_proba((X_home - X_away)[model.ML_DIFF_COLS].astype(float))[:, 1]

    b2b_teams = {str(r[f"{s}_team"]): bool(float(r.get(f"{s}_is_b2b", 0.0)) >= 0.5) for _, r in slate.iterrows() for s in ("home", "away")}
    inj_report = injuries.compute_team_injury_report(target_date_et, b2b_teams=b2b_teams)
    goalie_map = goalies.resolve_slate_goalies(slate, target_date_et, inj_report, use_dailyfaceoff=use_dailyfaceoff, model_b2b_def_effect=b2b_def_eff)

    w_log, t_a, t_b, tau, eps = cal["w_logit_ml"], cal["temp_a"], cal["temp_b"], cal["tau_tie_pull"], cal["eps_empty_net"]
    tot_scale = float(cal.get("tot_grid_scale", 1.0))
    t_arr = np.arange(26)
    proj_rows: List[Dict[str, Any]] = []

    for idx, row in slate.iterrows():
        home, away = str(row["home_team"]), str(row["away_team"])
        h_inj, a_inj = inj_report.get(home, {}), inj_report.get(away, {})
        h_g, a_g = goalie_map.get(home, {}), goalie_map.get(away, {})
        h_off, h_def = float(h_inj.get("off_loss", 0.0)), float(h_inj.get("def_loss", 0.0))
        a_off, a_def = float(a_inj.get("off_loss", 0.0)), float(a_inj.get("def_loss", 0.0))
        h_ga, a_ga = float(h_g.get("goalie_ga_adj", 0.0)), float(a_g.get("goalie_ga_adj", 0.0))
        h_ga_r, a_ga_r = float(h_g.get("goalie_ga_adj_raw", h_ga)), float(a_g.get("goalie_ga_adj_raw", a_ga))

        rh_b, ra_b = float(raw_lam_h[idx]), float(raw_lam_a[idx])
        lam_sum = rh_b + ra_b
        cd = cal["margin_intercept"] + cal["margin_slope"] * (rh_b - ra_b)
        cal_h_b = float(np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        cal_a_b = float(np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        lam_h_i = float(np.clip(cal_h_b - h_off + a_def + a_ga, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        lam_a_i = float(np.clip(cal_a_b - a_off + h_def + h_ga, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))

        base_g = build_poisson_grid(cal_h_b, cal_a_b, tau_tie=tau, eps_en=eps)
        adj_g = build_poisson_grid(lam_h_i, lam_a_i, tau_tie=tau, eps_en=eps)
        raw_blend = float(np.clip(w_log * float(p_logit_ml[idx]) + (1.0 - w_log) * base_g["home_win_prob"], 0.01, 0.99))
        temp_p = float(np.clip(expit(t_a + t_b * logit(raw_blend)), 0.02, 0.98))
        blended_ml = float(np.clip(expit(logit(temp_p) + float(logit(np.clip(adj_g["home_win_prob"], 0.02, 0.98)) - logit(np.clip(base_g["home_win_prob"], 0.02, 0.98)))), 0.02, 0.98))

        lam_h, lam_a, coh_g = _solve_coherent_lambdas(lam_h_i, lam_a_i, blended_ml, tau=tau, eps=eps)
        raw_tot_pmf = model.ot_adjusted_total_pmf(np.array([rh_b]), np.array([ra_b]), tau, eps, scale=tot_scale)[0]
        raw_lam_tot = float(np.sum(raw_tot_pmf * t_arr))
        tot_pmf = model.ot_adjusted_total_pmf(np.array([lam_h]), np.array([lam_a]), tau, eps, scale=tot_scale)[0]
        lam_t = float(np.sum(tot_pmf * t_arr))

        mkt = _evaluate_matchup_markets(row, lam_h, lam_a, lam_t, tot_pmf, coh_g, ex_bundle=_game_exchange_bundle(exchange_quotes, away, home))

        a_st, h_st = str(a_g.get("goalie_status") or "Projected"), str(h_g.get("goalie_status") or "Projected")
        # Strictly Confirmed (✅) only — never flag Probable/Likely (🟡) as Ready
        a_ready, h_ready = int(a_st == "Confirmed"), int(h_st == "Confirmed")

        proj_rows.append({
            "game_id": str(row["game_id"]), "game_date_et": str(row["game_date_et"]),
            "commence_time_utc": str(row.get("commence_time_utc") or ""),
            "commence_time_ct": str(row.get("commence_time_ct") or "TBD CT"),
            "game_state": str(row.get("game_state") or "pre"), "status_desc": str(row.get("status_desc") or ""),
            "home_score": espn_client.safe_int(row.get("home_score")), "away_score": espn_client.safe_int(row.get("away_score")),
            "is_so": espn_client.safe_int(row.get("is_so")) or 0, "is_ot_so": espn_client.safe_int(row.get("is_ot_so")) or 0,
            "away_team": away, "home_team": home, "odds_provider": str(row.get("odds_provider") or ""),
            "away_goalie": str(a_g.get("goalie_short") or "TBD"), "away_goalie_status": a_st,
            "away_goalie_icon": str(a_g.get("status_icon") or "🔄"), "away_goalie_ready": a_ready,
            "away_goalie_sv": float(a_g.get("goalie_sv_pct", 0.902)), "away_goalie_gsax": float(a_g.get("goalie_gsax_60", 0.0)),
            "away_goalie_adj": a_ga, "away_goalie_adj_raw": a_ga_r,
            "home_goalie": str(h_g.get("goalie_short") or "TBD"), "home_goalie_status": h_st,
            "home_goalie_icon": str(h_g.get("status_icon") or "🔄"), "home_goalie_ready": h_ready,
            "home_goalie_sv": float(h_g.get("goalie_sv_pct", 0.902)), "home_goalie_gsax": float(h_g.get("goalie_gsax_60", 0.0)),
            "home_goalie_adj": h_ga, "home_goalie_adj_raw": h_ga_r,
            "goalies_ready": int(a_ready == 1 and h_ready == 1),
            "raw_lambda_home": round(rh_b, 3), "raw_lambda_away": round(ra_b, 3), "raw_lambda_total": round(raw_lam_tot, 3),
            "home_inj_off": round(h_off, 3), "home_inj_def": round(h_def, 3),
            "away_inj_off": round(a_off, 3), "away_inj_def": round(a_def, 3),
            "home_is_b2b": int(float(row.get("home_is_b2b", 0.0)) >= 0.5),
            "away_is_b2b": int(float(row.get("away_is_b2b", 0.0)) >= 0.5),
            "home_sv_pct_10g": round(float(row.get("home_sv_pct_10g", 0.900)), 4),
            "away_sv_pct_10g": round(float(row.get("away_sv_pct_10g", 0.900)), 4),
            "home_xg_pct_5v5": round(float(row.get("home_xg_pct_5v5", 0.500)), 4),
            "away_xg_pct_5v5": round(float(row.get("away_xg_pct_5v5", 0.500)), 4),
            "home_shot_share": round(float(row.get("home_shot_share_side", 0.500)), 4),
            "away_shot_share": round(float(row.get("away_shot_share_side", 0.500)), 4),
            **mkt,
        })

    return _apply_heat_caps(pd.DataFrame(proj_rows)), inj_report
```


================================================================================
FILE: forward_log.py
================================================================================

```python
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit

import config
import espn_client

FORWARD_LOG_COLUMNS = [
    "game_id", "regime", "game_date_et", "commence_time_utc", "commence_time_ct",
    "logged_utc", "logged_game_state", "away_team", "home_team", "odds_provider",
    "lambda_home", "lambda_away", "lambda_total",
    "raw_home_win_prob", "raw_away_win_prob", "raw_home_pl_prob", "raw_away_pl_prob",
    "raw_over_prob", "raw_under_prob",
    "mkt_home_nv", "mkt_home_pl_nv", "mkt_over_nv",
    "mkt_source_ml", "mkt_source_pl", "mkt_source_tot",
    "home_win_prob", "away_win_prob", "home_pl_prob", "away_pl_prob", "over_prob", "under_prob",
    "home_ml", "away_ml", "home_spread", "away_spread", "home_spread_odds", "away_spread_odds",
    "total_line", "over_odds", "under_odds",
    "ml_pick", "ml_team", "ml_side", "ml_odds", "ml_prob", "ml_imp_prob", "ml_ev", "ml_sweet", "ml_stake",
    "ml_venue", "ml_exec_mode", "ml_contract", "ml_price", "ml_max_price", "ml_fee_c",
    "ml_taker_ev", "ml_maker_ev", "ml_min_odds", "ml_outlier",
    "pl_pick", "pl_team", "pl_side", "pl_line", "pl_odds", "pl_prob", "pl_imp_prob", "pl_ev", "pl_sweet", "pl_stake",
    "pl_venue", "pl_exec_mode", "pl_contract", "pl_price", "pl_max_price", "pl_fee_c",
    "pl_taker_ev", "pl_maker_ev", "pl_min_odds", "pl_outlier",
    "total_pick", "total_side", "total_odds", "total_prob", "total_imp_prob", "total_ev", "total_sweet", "total_stake",
    "total_venue", "total_exec_mode", "total_contract", "total_price", "total_max_price", "total_fee_c",
    "total_taker_ev", "total_maker_ev", "total_min_odds", "total_outlier",
    "ml_entry_utc", "ml_entry_side", "ml_entry_venue", "ml_entry_price", "ml_entry_odds", "ml_entry_nv", "ml_entry_mid", "ml_entry_stake",
    "pl_entry_utc", "pl_entry_side", "pl_entry_line", "pl_entry_venue", "pl_entry_price", "pl_entry_odds", "pl_entry_nv", "pl_entry_mid", "pl_entry_stake",
    "total_entry_utc", "total_entry_side", "total_entry_line", "total_entry_venue", "total_entry_price", "total_entry_odds", "total_entry_nv", "total_entry_mid", "total_entry_stake",
    "ml_clv_prob", "pl_clv_prob", "total_clv_prob",
    "ml_clv_mid", "pl_clv_mid", "total_clv_mid",
    "final_state", "home_score", "away_score", "home_reg_goals", "away_reg_goals", "is_ot_so",
    "ml_result", "ml_risk", "ml_pnl",
    "pl_result", "pl_risk", "pl_pnl",
    "total_result", "total_risk", "total_pnl",
]

SNAPSHOT_COLUMNS = [
    "snapshot_utc", "game_id", "game_date_et", "away_team", "home_team", "odds_provider",
    "away_goalie", "away_goalie_status", "home_goalie", "home_goalie_status",
    "home_ml", "away_ml", "home_spread", "home_spread_odds", "away_spread_odds",
    "total_line", "over_odds", "under_odds", "mkt_source_ml",
    "raw_home_win_prob", "home_win_prob", "mkt_home_nv",
    "raw_over_prob", "over_prob", "mkt_over_nv",
    "ml_pick", "ml_venue", "ml_exec_mode", "ml_price", "ml_stake", "ml_ev",
    "pl_pick", "pl_venue", "pl_exec_mode", "pl_price", "pl_stake", "pl_ev",
    "total_pick", "total_venue", "total_exec_mode", "total_price", "total_stake", "total_ev",
]

_SNAPSHOT_DIFF_KEYS = (
    "home_ml", "away_ml", "home_spread", "total_line", "mkt_home_nv", "mkt_over_nv",
    "away_goalie", "home_goalie", "ml_pick", "ml_price", "pl_pick", "pl_price", "total_pick", "total_price",
)
_ML_ENTRY_COLS = (
    "ml_entry_utc", "ml_entry_side", "ml_entry_venue", "ml_entry_price",
    "ml_entry_odds", "ml_entry_nv", "ml_entry_mid", "ml_entry_stake",
)
_PL_ENTRY_COLS = (
    "pl_entry_utc", "pl_entry_side", "pl_entry_line", "pl_entry_venue", "pl_entry_price",
    "pl_entry_odds", "pl_entry_nv", "pl_entry_mid", "pl_entry_stake",
)
_TOT_ENTRY_COLS = (
    "total_entry_utc", "total_entry_side", "total_entry_line", "total_entry_venue", "total_entry_price",
    "total_entry_odds", "total_entry_nv", "total_entry_mid", "total_entry_stake",
)


def _imp_prob(odds: Any) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    return abs(parsed) / (abs(parsed) + 100.0) if parsed < 0 else 100.0 / (parsed + 100.0)


def _novig_pair(odds_a: Any, odds_b: Any) -> Tuple[Optional[float], Optional[float]]:
    ia, ib = _imp_prob(odds_a), _imp_prob(odds_b)
    if ia is None or ib is None or (ia + ib) <= 1e-6:
        return (None, None)
    s = ia + ib
    return (round(ia / s, 4), round(ib / s, 4))


def _load_forward_log() -> pd.DataFrame:
    if not config.FORWARD_LOG_CSV.exists():
        return pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    try:
        df = pd.read_csv(config.FORWARD_LOG_CSV, dtype={"game_id": str})
        for col in FORWARD_LOG_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        df = df[FORWARD_LOG_COLUMNS].copy()
        df = df[df["logged_game_state"].astype(str).str.lower() == "pre"].copy()
        df["regime"] = df["regime"].apply(lambda v: espn_client.clean_str(v) or "legacy")
        return df
    except Exception:
        return pd.DataFrame(columns=FORWARD_LOG_COLUMNS)


def _unit_risk_and_pnl(
    result: str, odds: Optional[int], stake: Optional[float] = None,
    venue: str = "", eff_cost: Optional[float] = None,
) -> Tuple[float, float]:
    """Exact net-of-fee P&L for exchange fills (KAL/PMUS), American odds for DK/legacy."""
    if result not in ("W", "L", "P"):
        return (0.0, 0.0)
    st_val = espn_client.safe_float(stake)
    c_val = espn_client.safe_float(eff_cost)
    if str(venue or "").upper() in ("KAL", "PMUS") and c_val is not None and 0.01 < c_val < 0.99:
        b = (1.0 - c_val) / c_val
        risk = st_val if (st_val is not None and st_val > 0.0) else 1.0
        win_profit = risk * b
    else:
        parsed_odds = espn_client.parse_american_odds(odds) or -110
        b = (100.0 / abs(parsed_odds)) if parsed_odds < 0 else (parsed_odds / 100.0)
        if st_val is not None and st_val > 0.0:
            risk, win_profit = st_val, st_val * b
        elif parsed_odds < 0:
            risk, win_profit = abs(parsed_odds) / 100.0, 1.0
        else:
            risk, win_profit = 1.0, parsed_odds / 100.0

    if result == "W":
        return (round(risk, 4), round(win_profit, 4))
    if result == "L":
        return (round(risk, 4), round(-risk, 4))
    return (round(risk, 4), 0.0)


def _has_entry(rec: Dict[str, Any], side_col: str) -> bool:
    return bool(espn_client.clean_str(rec.get(side_col)))


def _flip_side(side: str) -> str:
    s = espn_client.clean_str(side).lower()
    return "away" if s == "home" else ("home" if s == "away" else s)


def _side_nv_from_row(rec: Dict[str, Any], market: str, side: str) -> Optional[float]:
    if market == "ml":
        h_nv = espn_client.safe_float(rec.get("mkt_home_nv"))
        if h_nv is None:
            h_nv, _ = _novig_pair(rec.get("home_ml"), rec.get("away_ml"))
        if h_nv is None:
            return None
        return round(h_nv if side == "home" else (1.0 - h_nv), 4)
    if market == "pl":
        h_nv = espn_client.safe_float(rec.get("mkt_home_pl_nv"))
        if h_nv is None:
            h_nv, _ = _novig_pair(rec.get("home_spread_odds"), rec.get("away_spread_odds"))
        if h_nv is None:
            return None
        return round(h_nv if side == "home" else (1.0 - h_nv), 4)
    if market == "total":
        o_nv = espn_client.safe_float(rec.get("mkt_over_nv"))
        if o_nv is None:
            o_nv, _ = _novig_pair(rec.get("over_odds"), rec.get("under_odds"))
        if o_nv is None:
            return None
        return round(o_nv if side == "OVER" else (1.0 - o_nv), 4)
    return None


def _update_entry_freeze(
    rec: Dict[str, Any], prev: Optional[Dict[str, Any]], now_utc: str, swapped: bool
) -> None:
    if prev:
        for col in _ML_ENTRY_COLS + _PL_ENTRY_COLS + _TOT_ENTRY_COLS:
            val = prev.get(col)
            if espn_client.clean_str(val):
                rec[col] = val
        if swapped:
            if _has_entry(rec, "ml_entry_side"):
                rec["ml_entry_side"] = _flip_side(rec["ml_entry_side"])
            if _has_entry(rec, "pl_entry_side"):
                rec["pl_entry_side"] = _flip_side(rec["pl_entry_side"])

    if not _has_entry(rec, "ml_entry_side") and (espn_client.clean_str(rec.get("ml_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("ml_side")).lower()
        e_mid = _side_nv_from_row(rec, "ml", side)
        e_px = espn_client.safe_float(rec.get("ml_price"))
        e_nv = e_px if (e_px is not None and 0.01 <= e_px <= 0.99) else e_mid
        rec["ml_entry_utc"], rec["ml_entry_side"] = now_utc, side
        rec["ml_entry_venue"] = espn_client.clean_str(rec.get("ml_venue")) or "DK"
        rec["ml_entry_price"] = e_px
        rec["ml_entry_odds"] = espn_client.parse_american_odds(rec.get("ml_odds"))
        rec["ml_entry_nv"] = e_nv
        rec["ml_entry_mid"] = e_mid
        rec["ml_entry_stake"] = espn_client.safe_float(rec.get("ml_stake"))

    if not _has_entry(rec, "pl_entry_side") and (espn_client.clean_str(rec.get("pl_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("pl_side")).lower()
        e_mid = _side_nv_from_row(rec, "pl", side)
        e_px = espn_client.safe_float(rec.get("pl_price"))
        e_nv = e_px if (e_px is not None and 0.01 <= e_px <= 0.99) else e_mid
        rec["pl_entry_utc"], rec["pl_entry_side"] = now_utc, side
        rec["pl_entry_line"] = espn_client.safe_float(rec.get("pl_line"))
        rec["pl_entry_venue"] = espn_client.clean_str(rec.get("pl_venue")) or "DK"
        rec["pl_entry_price"] = e_px
        rec["pl_entry_odds"] = espn_client.parse_american_odds(rec.get("pl_odds"))
        rec["pl_entry_nv"] = e_nv
        rec["pl_entry_mid"] = e_mid
        rec["pl_entry_stake"] = espn_client.safe_float(rec.get("pl_stake"))

    if not _has_entry(rec, "total_entry_side") and (espn_client.clean_str(rec.get("total_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("total_side")).upper()
        e_mid = _side_nv_from_row(rec, "total", side)
        e_px = espn_client.safe_float(rec.get("total_price"))
        e_nv = e_px if (e_px is not None and 0.01 <= e_px <= 0.99) else e_mid
        rec["total_entry_utc"], rec["total_entry_side"] = now_utc, side
        rec["total_entry_line"] = espn_client.safe_float(rec.get("total_line"))
        rec["total_entry_venue"] = espn_client.clean_str(rec.get("total_venue")) or "DK"
        rec["total_entry_price"] = e_px
        rec["total_entry_odds"] = espn_client.parse_american_odds(rec.get("total_odds"))
        rec["total_entry_nv"] = e_nv
        rec["total_entry_mid"] = e_mid
        rec["total_entry_stake"] = espn_client.safe_float(rec.get("total_stake"))


def _compute_row_clv(row: Dict[str, Any]) -> None:
    if _has_entry(row, "ml_entry_side"):
        side = espn_client.clean_str(row.get("ml_entry_side")).lower()
        c_nv = _side_nv_from_row(row, "ml", side)
        e_nv = espn_client.safe_float(row.get("ml_entry_nv"))
        e_mid = espn_client.safe_float(row.get("ml_entry_mid"))
        if e_nv is not None and c_nv is not None:
            row["ml_clv_prob"] = round(c_nv - e_nv, 4)
        if e_mid is not None and c_nv is not None:
            row["ml_clv_mid"] = round(c_nv - e_mid, 4)

    if _has_entry(row, "pl_entry_side"):
        side = espn_client.clean_str(row.get("pl_entry_side")).lower()
        e_ln = espn_client.safe_float(row.get("pl_entry_line"))
        c_ln = espn_client.safe_float(row.get("pl_line"))
        if e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            c_nv = _side_nv_from_row(row, "pl", side)
            e_nv = espn_client.safe_float(row.get("pl_entry_nv"))
            e_mid = espn_client.safe_float(row.get("pl_entry_mid"))
            if e_nv is not None and c_nv is not None:
                row["pl_clv_prob"] = round(c_nv - e_nv, 4)
            if e_mid is not None and c_nv is not None:
                row["pl_clv_mid"] = round(c_nv - e_mid, 4)

    if _has_entry(row, "total_entry_side"):
        side = espn_client.clean_str(row.get("total_entry_side")).upper()
        e_ln = espn_client.safe_float(row.get("total_entry_line"))
        c_ln = espn_client.safe_float(row.get("total_line"))
        if e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            c_nv = _side_nv_from_row(row, "total", side)
            e_nv = espn_client.safe_float(row.get("total_entry_nv"))
            e_mid = espn_client.safe_float(row.get("total_entry_mid"))
            if e_nv is not None and c_nv is not None:
                row["total_clv_prob"] = round(c_nv - e_nv, 4)
            if e_mid is not None and c_nv is not None:
                row["total_clv_mid"] = round(c_nv - e_mid, 4)


def _append_odds_snapshots(proj_df: pd.DataFrame, now_utc: str) -> None:
    if proj_df is None or proj_df.empty:
        return
    pre = proj_df[proj_df["game_state"].astype(str).str.lower() == "pre"].copy()
    if pre.empty:
        return
    if config.ODDS_SNAPSHOTS_CSV.exists():
        try:
            snaps = pd.read_csv(config.ODDS_SNAPSHOTS_CSV, dtype={"game_id": str})
        except Exception:
            snaps = pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    else:
        snaps = pd.DataFrame(columns=SNAPSHOT_COLUMNS)
    for col in SNAPSHOT_COLUMNS:
        if col not in snaps.columns:
            snaps[col] = pd.NA

    last_by_gid: Dict[str, Dict[str, Any]] = {}
    if not snaps.empty:
        for _, r in snaps.sort_values("snapshot_utc").iterrows():
            gid = espn_client.clean_str(r.get("game_id"))
            if gid:
                last_by_gid[gid] = r.to_dict()

    new_rows: List[Dict[str, Any]] = []
    for _, p in pre.iterrows():
        gid = espn_client.clean_str(p.get("game_id"))
        if not gid:
            continue
        rec = {col: p[col] if col in p.index else pd.NA for col in SNAPSHOT_COLUMNS}
        rec["snapshot_utc"] = now_utc
        prev = last_by_gid.get(gid)
        if prev is None or any(espn_client.clean_str(rec.get(k)) != espn_client.clean_str(prev.get(k)) for k in _SNAPSHOT_DIFF_KEYS):
            new_rows.append(rec)
    if new_rows:
        add_df = pd.DataFrame(new_rows)[SNAPSHOT_COLUMNS]
        combined = pd.concat([snaps[SNAPSHOT_COLUMNS], add_df], ignore_index=True) if not snaps.empty else add_df
        combined.to_csv(config.ODDS_SNAPSHOTS_CSV, index=False)


def _grade_row(row: Dict[str, Any], game_row: Dict[str, Any]) -> Dict[str, Any]:
    state = espn_client.clean_str(game_row.get("game_state") or "pre").lower()
    row["final_state"] = state
    if state != "post":
        return row
    h_score = espn_client.safe_int(game_row.get("home_score"))
    a_score = espn_client.safe_int(game_row.get("away_score"))
    if h_score is None or a_score is None:
        return row
    h_reg, a_reg = espn_client.safe_int(game_row.get("home_reg_goals")), espn_client.safe_int(game_row.get("away_reg_goals"))

    swapped = bool(
        espn_client.clean_str(row.get("home_team")) and espn_client.clean_str(row.get("away_team"))
        and espn_client.clean_str(row.get("home_team")) == espn_client.clean_str(game_row.get("away_team"))
        and espn_client.clean_str(row.get("away_team")) == espn_client.clean_str(game_row.get("home_team"))
    )
    if swapped:
        h_score, a_score = a_score, h_score
        h_reg, a_reg = a_reg, h_reg

    row["home_score"], row["away_score"] = h_score, a_score
    row["home_reg_goals"], row["away_reg_goals"] = h_reg, a_reg
    row["is_ot_so"] = espn_client.safe_int(game_row.get("is_ot_so")) or 0
    _compute_row_clv(row)

    # 1. Moneyline
    if (espn_client.clean_str(row.get("ml_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(row.get("ml_side")).lower()
        res = "W" if ((side == "home" and h_score > a_score) or (side == "away" and a_score > h_score)) else ("L" if side in ("home", "away") else "")
        if res:
            risk, pnl = _unit_risk_and_pnl(res, row.get("ml_odds"), row.get("ml_stake"), espn_client.clean_str(row.get("ml_venue")), row.get("ml_imp_prob"))
            row["ml_result"], row["ml_risk"], row["ml_pnl"] = res, risk, pnl
    else:
        row["ml_result"], row["ml_risk"], row["ml_pnl"] = "PASS", 0.0, 0.0

    # 2. Puck Line
    if (espn_client.clean_str(row.get("pl_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(row.get("pl_side")).lower()
        ln = espn_client.safe_float(row.get("pl_line"))
        if ln is not None and side in ("home", "away"):
            adj = ((h_score - a_score) if side == "home" else (a_score - h_score)) + ln
            res = "W" if adj > 1e-6 else ("L" if adj < -1e-6 else "P")
            risk, pnl = _unit_risk_and_pnl(res, row.get("pl_odds"), row.get("pl_stake"), espn_client.clean_str(row.get("pl_venue")), row.get("pl_imp_prob"))
            row["pl_result"], row["pl_risk"], row["pl_pnl"] = res, risk, pnl
    else:
        row["pl_result"], row["pl_risk"], row["pl_pnl"] = "PASS", 0.0, 0.0

    # 3. Total
    if (espn_client.clean_str(row.get("total_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(row.get("total_side")).upper()
        ln = espn_client.safe_float(row.get("total_line"))
        if ln is not None and side in ("OVER", "UNDER"):
            tot = float(h_score + a_score)
            res = ("W" if tot > ln + 1e-6 else ("L" if tot < ln - 1e-6 else "P")) if side == "OVER" else ("W" if tot < ln - 1e-6 else ("L" if tot > ln + 1e-6 else "P"))
            risk, pnl = _unit_risk_and_pnl(res, row.get("total_odds"), row.get("total_stake"), espn_client.clean_str(row.get("total_venue")), row.get("total_imp_prob"))
            row["total_result"], row["total_risk"], row["total_pnl"] = res, risk, pnl
    else:
        row["total_result"], row["total_risk"], row["total_pnl"] = "PASS", 0.0, 0.0
    return row


def update_forward_log(proj_df: pd.DataFrame, games_df: pd.DataFrame) -> pd.DataFrame:
    config.ensure_directories()
    existing = _load_forward_log()
    now_utc = datetime.now(timezone.utc).isoformat()
    log_map = {espn_client.clean_str(r["game_id"]): r.to_dict() for _, r in existing.iterrows() if espn_client.clean_str(r["game_id"])}

    if proj_df is not None and not proj_df.empty:
        _append_odds_snapshots(proj_df, now_utc)
        for _, p in proj_df.iterrows():
            gid = espn_client.clean_str(p["game_id"])
            if not gid or (espn_client.clean_str(p.get("game_state") or "pre").lower()) != "pre":
                continue
            prev = log_map.get(gid)
            rec = {col: (p[col] if col in p.index else pd.NA) for col in FORWARD_LOG_COLUMNS}
            rec["regime"] = espn_client.clean_str(rec.get("regime")) or config.REGIME_VERSION
            rec["logged_utc"], rec["logged_game_state"], rec["final_state"] = now_utc, "pre", "pre"
            swapped = bool(
                prev and espn_client.clean_str(prev.get("home_team")) == espn_client.clean_str(rec.get("away_team"))
                and espn_client.clean_str(prev.get("away_team")) == espn_client.clean_str(rec.get("home_team"))
            )
            _update_entry_freeze(rec, prev, now_utc, swapped)
            _compute_row_clv(rec)
            log_map[gid] = rec

    games_index = {espn_client.clean_str(g["game_id"]): g.to_dict() for _, g in games_df.iterrows() if espn_client.clean_str(g["game_id"])} if (games_df is not None and not games_df.empty) else {}
    for gid, rec in list(log_map.items()):
        if gid in games_index:
            log_map[gid] = _grade_row(rec, games_index[gid])

    if not log_map:
        out_df = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
        out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
        return out_df

    out_df = pd.DataFrame(list(log_map.values()))
    for col in FORWARD_LOG_COLUMNS:
        if col not in out_df.columns:
            out_df[col] = pd.NA
    out_df = out_df[FORWARD_LOG_COLUMNS].sort_values(by=["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)
    out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
    return out_df


def _summarize_market(df: pd.DataFrame, res_col: str, risk_col: str, pnl_col: str) -> Dict[str, Any]:
    if df.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    sub = df[df[res_col].isin(["W", "L", "P"])].copy()
    if sub.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    w, l, p = int((sub[res_col] == "W").sum()), int((sub[res_col] == "L").sum()), int((sub[res_col] == "P").sum())
    dec = w + l
    pnl = float(pd.to_numeric(sub[pnl_col], errors="coerce").fillna(0.0).sum())
    risk = float(pd.to_numeric(sub[risk_col], errors="coerce").fillna(0.0).sum())
    return {"w": w, "l": l, "p": p, "win_pct": round((100.0 * w / dec) if dec > 0 else 0.0, 1), "pnl": round(pnl, 2), "risk": round(risk, 2), "roi": round((100.0 * pnl / risk) if risk > 0 else 0.0, 1)}


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 0.005, 0.995)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _solve_best_w(y_list: List[int], p_raw_list: List[float], p_mkt_list: List[float], cur_w: float) -> Dict[str, Any]:
    n = len(y_list)
    if n == 0:
        return {"n": 0, "best_w": None, "best_ll": None, "raw_ll": None, "mkt_ll": None, "cur_ll": None}
    y = np.array(y_list, dtype=float)
    z_r = logit(np.clip(np.array(p_raw_list, dtype=float), 0.005, 0.995))
    z_m = logit(np.clip(np.array(p_mkt_list, dtype=float), 0.005, 0.995))
    best_w, best_ll = cur_w, 999.0
    for w in np.linspace(0.0, 1.0, 21):
        ll = _bce(y, expit((1.0 - w) * z_r + w * z_m))
        if ll < best_ll:
            best_ll, best_w = ll, float(w)
    return {
        "n": n,
        "best_w": round(best_w, 2),
        "best_ll": round(best_ll, 4),
        "raw_ll": round(_bce(y, expit(z_r)), 4),
        "mkt_ll": round(_bce(y, expit(z_m)), 4),
        "cur_ll": round(_bce(y, expit((1.0 - cur_w) * z_r + cur_w * z_m)), 4),
    }


def _pack_clv_stats(vals: List[float]) -> Tuple[int, Optional[float], Optional[float]]:
    if not vals:
        return (0, None, None)
    arr = np.array(vals, dtype=float)
    return (int(len(arr)), round(float(arr.mean() * 100.0), 2), round(float((arr > 0.0).mean() * 100.0), 1))


def _compute_audit_core(log_df: pd.DataFrame, regime: Optional[str] = None) -> Dict[str, Any]:
    out: Dict[str, Any] = {
        "ml_n": 0, "ml_market_ll": None, "ml_posted_ll": None, "ml_raw_ll": None, "ml_raw_n": 0,
        "tot_n": 0, "tot_market_ll": None, "tot_posted_ll": None, "tot_raw_ll": None, "tot_raw_n": 0,
        "clv_n": 0, "avg_clv_pp": None, "beat_close_pct": None,
        "mid_clv_n": 0, "avg_mid_clv_pp": None, "beat_mid_close_pct": None,
        "bet_clv_n": 0, "avg_bet_clv_pp": None, "beat_bet_close_pct": None,
        "bet_mid_clv_n": 0, "avg_bet_mid_clv_pp": None, "beat_bet_mid_close_pct": None,
        "opt_ml": {"n": 0, "best_w": None, "best_ll": None, "raw_ll": None, "mkt_ll": None, "cur_ll": None},
        "opt_tot": {"n": 0, "best_w": None, "best_ll": None, "raw_ll": None, "mkt_ll": None, "cur_ll": None},
    }
    if log_df is None or log_df.empty:
        return out
    graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")].copy()
    if regime is not None and "regime" in graded.columns:
        graded = graded[graded["regime"].astype(str) == str(regime)].copy()
    if graded.empty:
        return out

    y_ml, pm_ml, pp_ml, y_ml_r, pr_ml, pm_ml_r = [], [], [], [], [], []
    y_t, pm_t, pp_t, y_t_r, pr_t, pm_t_r = [], [], [], [], [], []
    clvs: List[float] = []
    mid_clvs: List[float] = []
    bet_clvs: List[float] = []
    bet_mid_clvs: List[float] = []

    for _, r in graded.iterrows():
        hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
        if hs is not None and as_ is not None and hs != as_:
            hw = 1 if hs > as_ else 0
            h_nv = espn_client.safe_float(r.get("mkt_home_nv"))
            if h_nv is None:
                h_nv, _ = _novig_pair(r.get("home_ml"), r.get("away_ml"))
            hp, hr = espn_client.safe_float(r.get("home_win_prob")), espn_client.safe_float(r.get("raw_home_win_prob"))
            if h_nv is not None and hp is not None:
                y_ml.append(hw); pm_ml.append(h_nv); pp_ml.append(hp)
            if h_nv is not None and hr is not None:
                y_ml_r.append(hw); pr_ml.append(hr); pm_ml_r.append(h_nv)

        tot_ln = espn_client.safe_float(r.get("total_line"))
        if hs is not None and as_ is not None and tot_ln is not None and abs((hs + as_) - tot_ln) > 1e-6:
            ov = 1 if (hs + as_) > tot_ln else 0
            o_nv = espn_client.safe_float(r.get("mkt_over_nv"))
            if o_nv is None:
                o_nv, _ = _novig_pair(r.get("over_odds"), r.get("under_odds"))
            op, orr = espn_client.safe_float(r.get("over_prob")), espn_client.safe_float(r.get("raw_over_prob"))
            if o_nv is not None and op is not None:
                y_t.append(ov); pm_t.append(o_nv); pp_t.append(op)
            if o_nv is not None and orr is not None:
                y_t_r.append(ov); pr_t.append(orr); pm_t_r.append(o_nv)

        for cc, cm, res_c, e_side_c, f_side_c in (
            ("ml_clv_prob", "ml_clv_mid", "ml_result", "ml_entry_side", "ml_side"),
            ("pl_clv_prob", "pl_clv_mid", "pl_result", "pl_entry_side", "pl_side"),
            ("total_clv_prob", "total_clv_mid", "total_result", "total_entry_side", "total_side"),
        ):
            cv = espn_client.safe_float(r.get(cc))
            mv = espn_client.safe_float(r.get(cm))
            rs = espn_client.clean_str(r.get(res_c))
            same_side = (
                bool(espn_client.clean_str(r.get(e_side_c)))
                and espn_client.clean_str(r.get(e_side_c)).lower() == espn_client.clean_str(r.get(f_side_c)).lower()
            )
            if cv is not None:
                clvs.append(cv)
                if rs in ("W", "L", "P") and same_side:
                    bet_clvs.append(cv)
            if mv is not None:
                mid_clvs.append(mv)
                if rs in ("W", "L", "P") and same_side:
                    bet_mid_clvs.append(mv)

    out["ml_n"] = len(y_ml)
    out["ml_market_ll"] = round(_bce(np.array(y_ml), np.array(pm_ml)), 4) if y_ml else None
    out["ml_posted_ll"] = round(_bce(np.array(y_ml), np.array(pp_ml)), 4) if y_ml else None
    out["ml_raw_n"] = len(y_ml_r)
    out["ml_raw_ll"] = round(_bce(np.array(y_ml_r), np.array(pr_ml)), 4) if y_ml_r else None
    out["opt_ml"] = _solve_best_w(y_ml_r, pr_ml, pm_ml_r, config.W_MKT_SIDE)

    out["tot_n"] = len(y_t)
    out["tot_market_ll"] = round(_bce(np.array(y_t), np.array(pm_t)), 4) if y_t else None
    out["tot_posted_ll"] = round(_bce(np.array(y_t), np.array(pp_t)), 4) if y_t else None
    out["tot_raw_n"] = len(y_t_r)
    out["tot_raw_ll"] = round(_bce(np.array(y_t_r), np.array(pr_t)), 4) if y_t_r else None
    out["opt_tot"] = _solve_best_w(y_t_r, pr_t, pm_t_r, config.W_MKT_TOTAL)

    out["clv_n"], out["avg_clv_pp"], out["beat_close_pct"] = _pack_clv_stats(clvs)
    out["mid_clv_n"], out["avg_mid_clv_pp"], out["beat_mid_close_pct"] = _pack_clv_stats(mid_clvs)
    out["bet_clv_n"], out["avg_bet_clv_pp"], out["beat_bet_close_pct"] = _pack_clv_stats(bet_clvs)
    out["bet_mid_clv_n"], out["avg_bet_mid_clv_pp"], out["beat_bet_mid_close_pct"] = _pack_clv_stats(bet_mid_clvs)
    return out


def compute_closing_line_audit(log_df: pd.DataFrame, regime: Optional[str] = None) -> Dict[str, Any]:
    out = _compute_audit_core(log_df, regime=regime)
    if regime is None:
        out["cur_regime"] = _compute_audit_core(log_df, regime=config.REGIME_VERSION)
    return out


def compute_daily_pnl_series(log_df: pd.DataFrame, regime: Optional[str] = None) -> List[Dict[str, Any]]:
    if log_df is None or log_df.empty:
        return []
    graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")].copy()
    if regime is not None and "regime" in graded.columns:
        graded = graded[graded["regime"].astype(str) == str(regime)].copy()
    if graded.empty:
        return []
    graded["row_pnl"] = (
        pd.to_numeric(graded["ml_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["pl_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["total_pnl"], errors="coerce").fillna(0.0)
    )
    by_day = graded.groupby("game_date_et", as_index=False)["row_pnl"].sum().sort_values("game_date_et")
    cum = 0.0
    series = []
    for _, r in by_day.iterrows():
        cum += float(r["row_pnl"])
        series.append({"date_et": str(r["game_date_et"]), "daily_pnl": round(float(r["row_pnl"]), 2), "cum_pnl": round(cum, 2)})
    return series


def compute_performance_summary(log_df: pd.DataFrame, regime: Optional[str] = None) -> Dict[str, Any]:
    if log_df is None or log_df.empty:
        graded = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    else:
        graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")].copy()
        if regime is not None and "regime" in graded.columns:
            graded = graded[graded["regime"].astype(str) == str(regime)].copy()

    ml = _summarize_market(graded, "ml_result", "ml_risk", "ml_pnl")
    pl = _summarize_market(graded, "pl_result", "pl_risk", "pl_pnl")
    tot = _summarize_market(graded, "total_result", "total_risk", "total_pnl")

    sw_w = sw_l = sw_p = 0
    sw_pnl = sw_risk = 0.0
    for res_c, risk_c, pnl_c, sw_c in (("ml_result", "ml_risk", "ml_pnl", "ml_sweet"), ("pl_result", "pl_risk", "pl_pnl", "pl_sweet"), ("total_result", "total_risk", "total_pnl", "total_sweet")):
        if graded.empty:
            continue
        sub = graded[(pd.to_numeric(graded[sw_c], errors="coerce").fillna(0) == 1) & graded[res_c].isin(["W", "L", "P"])]
        if not sub.empty:
            sw_w += int((sub[res_c] == "W").sum()); sw_l += int((sub[res_c] == "L").sum()); sw_p += int((sub[res_c] == "P").sum())
            sw_pnl += float(pd.to_numeric(sub[pnl_c], errors="coerce").fillna(0.0).sum())
            sw_risk += float(pd.to_numeric(sub[risk_c], errors="coerce").fillna(0.0).sum())

    sw_dec = sw_w + sw_l
    sweet = {"w": sw_w, "l": sw_l, "p": sw_p, "win_pct": round((100.0 * sw_w / sw_dec) if sw_dec > 0 else 0.0, 1), "pnl": round(sw_pnl, 2), "risk": round(sw_risk, 2), "roi": round((100.0 * sw_pnl / sw_risk) if sw_risk > 0 else 0.0, 1)}
    aw, al, ap = ml["w"] + pl["w"] + tot["w"], ml["l"] + pl["l"] + tot["l"], ml["p"] + pl["p"] + tot["p"]
    apnl, arisk = round(ml["pnl"] + pl["pnl"] + tot["pnl"], 2), round(ml["risk"] + pl["risk"] + tot["risk"], 2)
    combined = {"w": aw, "l": al, "p": ap, "win_pct": round((100.0 * aw / (aw + al)) if (aw + al) > 0 else 0.0, 1), "pnl": apnl, "risk": arisk, "roi": round((100.0 * apnl / arisk) if arisk > 0 else 0.0, 1)}

    side_mae = total_mae = None
    if not graded.empty:
        lh, la = pd.to_numeric(graded["lambda_home"], errors="coerce"), pd.to_numeric(graded["lambda_away"], errors="coerce")
        rh, ra = pd.to_numeric(graded["home_reg_goals"], errors="coerce"), pd.to_numeric(graded["away_reg_goals"], errors="coerce")
        vs = lh.notna() & la.notna() & rh.notna() & ra.notna()
        if vs.any():
            side_mae = round(float(np.concatenate([np.abs(lh[vs] - rh[vs]), np.abs(la[vs] - ra[vs])]).mean()), 3)
        lt = pd.to_numeric(graded["lambda_total"], errors="coerce")
        hs, as_ = pd.to_numeric(graded["home_score"], errors="coerce"), pd.to_numeric(graded["away_score"], errors="coerce")
        vt = lt.notna() & hs.notna() & as_.notna()
        if vt.any():
            total_mae = round(float(np.abs(lt[vt] - (hs[vt] + as_[vt])).mean()), 3)

    return {"n_graded_games": int(len(graded)), "ml": ml, "pl": pl, "total": tot, "sweet": sweet, "combined": combined, "live_side_mae": side_mae, "live_total_mae": total_mae}
```


================================================================================
FILE: signals.py
================================================================================

```python
from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd

import config
import espn_client
import forward_log
import project

CT_ZONE = ZoneInfo(config.TZ_CT)
INJURY_DISPLAY_MIN = 0.04


def _load_model_meta() -> Dict[str, Any]:
    if not config.MODEL_META_JSON.exists():
        return {}
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def _badge(label: str, message: str, color: str) -> str:
    l_enc = quote(str(label).replace("-", "--").replace("_", "__"))
    m_enc = quote(str(message).replace("-", "--").replace("_", "__"))
    return f"![{label}](https://img.shields.io/badge/{l_enc}-{m_enc}-{color}?style=flat-square)"


def _cs(val: Any) -> str:
    return espn_client.clean_str(val)


def _goalie_last(short_name: Any) -> str:
    s = _cs(short_name)
    return s.split()[-1] if s else "TBD"


def _fmt_pnl(pnl: float) -> str:
    if abs(pnl) < 0.005:
        return "0.00u"
    return f"+{pnl:.2f}u" if pnl > 0 else f"{pnl:.2f}u"


def _fmt_roi(roi: float) -> str:
    if abs(roi) < 0.05:
        return "0.0%"
    return f"+{roi:.1f}%" if roi > 0 else f"{roi:.1f}%"


def _fmt_ev(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return ""
    pct = v * 100.0
    return f"+{pct:.1f}% EV" if pct >= 0 else f"{pct:.1f}% EV"


def _fmt_pct_signed(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return "—"
    return f"{v * 100.0:+.1f}%"


def _fmt_c(px: Any) -> str:
    v = espn_client.safe_float(px)
    return f"{int(round(v * 100))}¢" if v is not None else "—"


def _short_tip(tip: Any) -> str:
    s = _cs(tip)
    return s.replace(" CT", "").replace(" PM", "p").replace(" AM", "a") if s else "TBD"


def _short_live_status(desc: Any) -> str:
    s = _cs(desc) or "LIVE"
    s = s.replace("End of ", "End ").replace(" - ", " ").replace("Period", "P")
    return f"Live {s}"


def _compact_signal_label(raw_pick: str) -> str:
    s = _cs(raw_pick)
    if not s or s == "PASS":
        return "Pass"
    s = re.sub(r"\s+(?:KAL|PMUS|DK)", "", s)
    s = s.replace("(", "").replace(")", "")
    s = s.replace("UNDER ", "U").replace("OVER ", "O").replace(" ML ", " ")
    return " ".join(s.split())


def _resolve_contract_label(r: pd.Series, prefix: str) -> str:
    venue = _cs(r.get(f"{prefix}_venue")).upper() or "DK"
    contract = _cs(r.get(f"{prefix}_contract")).upper() or "YES"
    away = _cs(r.get("away_team"))
    home = _cs(r.get("home_team"))
    if venue == "DK":
        return _cs(r.get(f"{prefix}_pick"))
    if prefix == "ml":
        team = _cs(r.get("ml_team"))
        other = away if team == home else home
        return f"YES {team}" if contract == "YES" else f"NO {other}"
    if prefix == "pl":
        team = _cs(r.get("pl_team"))
        ln = espn_client.safe_float(r.get("pl_line")) or 0.0
        other = away if team == home else home
        return f"YES {team} {ln:+g}" if contract == "YES" else f"NO {other} {-ln:+g}"
    ln = espn_client.safe_float(r.get("total_line")) or 0.0
    return f"{contract} O{ln:g}"


def _ticket_risk_win_and_qty(r: pd.Series, prefix: str) -> Tuple[float, float, int]:
    venue = _cs(r.get(f"{prefix}_venue")).upper()
    st_val = espn_client.safe_float(r.get(f"{prefix}_stake"))
    eff_c = espn_client.safe_float(r.get(f"{prefix}_imp_prob"))
    px = espn_client.safe_float(r.get(f"{prefix}_price"))
    odds = espn_client.parse_american_odds(r.get(f"{prefix}_odds"))
    bankroll_u = config.DISPLAY_BANKROLL_USD / 100.0

    if venue in ("KAL", "PMUS") and eff_c is not None and 0.01 < eff_c < 0.99:
        risk_u = st_val if (st_val is not None and st_val > 0.0) else 1.0
        win_u = risk_u * ((1.0 - eff_c) / eff_c)
        qty = int(round((risk_u * bankroll_u) / eff_c)) if (px is None or px <= 0) else int(round((risk_u * bankroll_u) / px))
        return (round(risk_u, 2), round(win_u, 2), max(qty, 1))

    if st_val is not None and st_val > 0.0 and odds is not None:
        b = (100.0 / abs(odds)) if odds < 0 else (odds / 100.0)
        return (round(st_val, 2), round(st_val * b, 2), 0)
    if odds is None:
        return (1.10, 1.00, 0)
    return (round(abs(odds) / 100.0, 2), 1.00, 0) if odds < 0 else (1.00, round(odds / 100.0, 2), 0)


def _matchup_news_cue(away: str, home: str, inj_report: Dict[str, Dict[str, Any]]) -> str:
    notes: List[str] = []
    for tm in (away, home):
        rep = (inj_report or {}).get(tm) or {}
        off_l = float(rep.get("off_loss", 0.0))
        def_l = float(rep.get("def_loss", 0.0))
        dtds = rep.get("dtd_items") or []
        if off_l >= 0.10 or def_l >= 0.08:
            parts = ([f"-{off_l:.2f}O"] if off_l > 0 else []) + ([f"-{def_l:.2f}D"] if def_l > 0 else [])
            notes.append(f"{tm} {'/'.join(parts)}")
        if dtds:
            names = ", ".join(_goalie_last(d.get("player_name")) for d in dtds[:2])
            notes.append(f"DTD {names}")
    return " · ".join(notes)


def _build_log_lookup(log_df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    if log_df is None or log_df.empty:
        return {}
    return {_cs(r.get("game_id")): r.to_dict() for _, r in log_df.iterrows() if _cs(r.get("game_id"))}


def _count_slate_signals(proj_df: pd.DataFrame) -> Dict[str, int]:
    if proj_df is None or proj_df.empty:
        return {"games": 0, "pre": 0, "live": 0, "final": 0, "open_plays": 0, "open_sweet": 0, "open_leans": 0, "b2b": 0}
    states = proj_df["game_state"].astype(str).str.lower()
    pre = proj_df[states == "pre"]
    open_plays = open_sweet = open_leans = 0
    if not pre.empty:
        open_plays = int((pre["ml_pick"].astype(str) != "PASS").sum() + (pre["pl_pick"].astype(str) != "PASS").sum() + (pre["total_pick"].astype(str) != "PASS").sum())
        open_sweet = int(sum((pd.to_numeric(pre[c], errors="coerce").fillna(0) == 1).sum() for c in ("ml_sweet", "pl_sweet", "total_sweet")))
        open_leans = int(sum(pre[c].apply(lambda x: bool(_cs(x))).sum() for c in ("ml_lean", "pl_lean", "total_lean") if c in pre.columns))
    b2b = int((pd.to_numeric(proj_df["home_is_b2b"], errors="coerce").fillna(0) == 1).sum() + (pd.to_numeric(proj_df["away_is_b2b"], errors="coerce").fillna(0) == 1).sum())
    return {"games": len(proj_df), "pre": int(len(pre)), "live": int((states == "in").sum()), "final": int((states == "post").sum()), "open_plays": open_plays, "open_sweet": open_sweet, "open_leans": open_leans, "b2b": b2b}


def _compute_outright_winners(log_df: pd.DataFrame) -> Tuple[int, int, float]:
    if log_df is None or log_df.empty:
        return (0, 0, 0.0)
    graded = log_df[(log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")]
    w = l = 0
    for _, r in graded.iterrows():
        hs = espn_client.safe_int(r.get("home_score"))
        as_ = espn_client.safe_int(r.get("away_score"))
        hp = espn_client.safe_float(r.get("home_win_prob"))
        if hs is None or as_ is None or hp is None or hs == as_:
            continue
        if (hp >= 0.50) == (hs > as_):
            w += 1
        else:
            l += 1
    return (w, l, round((100.0 * w / (w + l)) if (w + l) > 0 else 0.0, 1))


def _active_action_cards(
    proj_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
    tomorrow_df: Optional[pd.DataFrame] = None,
    tomorrow_inj: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[List[str], float]:
    has_pre = proj_df is not None and not proj_df.empty and (proj_df["game_state"].astype(str).str.lower() == "pre").any()
    if has_pre:
        pool = proj_df[proj_df["game_state"].astype(str).str.lower() == "pre"]
        inj_use = inj_report
        prefix_note = ""
    elif tomorrow_df is not None and not tomorrow_df.empty:
        pool = tomorrow_df
        inj_use = tomorrow_inj or {}
        prefix_note = "*Early preview (tomorrow's slate):*"
    else:
        return (["No open +EV plays remaining."], 0.0)

    cards: List[Tuple[float, float, str]] = []
    for _, r in pool.iterrows():
        away, home = _cs(r.get("away_team")), _cs(r.get("home_team"))
        tip = _short_tip(r.get("commence_time_ct"))
        g_ready = int(espn_client.safe_int(r.get("goalies_ready")) or 0)
        g_ic = "✅" if g_ready == 1 else "🟡"
        g_txt = f"{g_ic} {_goalie_last(r.get('away_goalie'))} / {_goalie_last(r.get('home_goalie'))}"
        news_cue = _matchup_news_cue(away, home, inj_use)

        for prefix, lbl_fn in (
            ("pl", lambda rr: _cs(rr.get("pl_pick")).split(" (")[0]),
            ("total", lambda rr: f"{away}/{home} {_cs(rr.get('total_pick')).split(' (')[0]}"),
            ("ml", lambda rr: _cs(rr.get("ml_pick")).split(" (")[0]),
        ):
            pick = _cs(r.get(f"{prefix}_pick")) or "PASS"
            if pick == "PASS":
                continue
            ev = float(r.get(f"{prefix}_ev") or 0.0)
            outlier = int(espn_client.safe_int(r.get(f"{prefix}_outlier")) or 0)
            venue = _cs(r.get(f"{prefix}_venue")).upper() or "DK"
            mode = _cs(r.get(f"{prefix}_exec_mode")).upper()
            mode_s = "Quick OK" if mode == "QUICK_OK" else ("Limit Only" if mode == "LIMIT_ONLY" else "DK")
            px_c = _fmt_c(r.get(f"{prefix}_price"))
            max_c = _fmt_c(r.get(f"{prefix}_max_price"))
            fee_c = espn_client.safe_float(r.get(f"{prefix}_fee_c")) or 0.0
            fee_s = "$0 fee" if fee_c < 0.05 else f"{fee_c:.1f}¢ fee"
            risk_u, win_u, _ = _ticket_risk_win_and_qty(r, prefix)
            btn = _resolve_contract_label(r, prefix)
            warn = " · ⚠️ CHECK NEWS" if outlier == 1 else ""
            if venue in ("KAL", "PMUS"):
                l1 = f"> **`{lbl_fn(r)}`** · {venue} **`{btn}` @ `{px_c}`** *(Max `{max_c}` · {fee_s})*"
            else:
                min_o = project.format_american(espn_client.parse_american_odds(r.get(f"{prefix}_min_odds")))
                l1 = f"> **`{lbl_fn(r)}`** · DK *(Min `{min_o}`)*"
            l2 = f"> **`{_fmt_ev(ev)}`**{warn} · `{risk_u:.2f}u → +{win_u:.2f}u` · {mode_s} · {tip} · {g_txt}"
            card_txt = f"{l1}\n{l2}"
            if news_cue:
                card_txt = f"{card_txt}\n> *News: {news_cue}*"
            cards.append((ev, risk_u, card_txt))

    if not cards:
        return ([f"No open plays cleared `{config.REGIME_VERSION}` fee-adjusted gates — remaining slate is **Pass**."], 0.0)

    cards.sort(key=lambda x: x[0], reverse=True)
    tot_r = sum(c[1] for c in cards)
    out = [prefix_note, ""] if prefix_note else []
    for i, (_, _, txt) in enumerate(cards):
        if i > 0:
            out.append("")
        out.append(txt)
    return (out, tot_r)


def _scorecard_section(perf_cur: Dict[str, Any], perf_all: Dict[str, Any], cl_audit: Dict[str, Any]) -> List[str]:
    comb = perf_cur["combined"]
    n_g = perf_cur["n_graded_games"]
    t_g = config.READINESS_TARGET_GAMES

    cur_a = cl_audit.get("cur_regime") or {}
    c_ml_n = int(cur_a.get("ml_n") or 0)
    c_ml_ll = cur_a.get("ml_posted_ll")
    c_mkt_ll = cur_a.get("ml_market_ll")
    c_raw_ll = cur_a.get("ml_raw_ll")

    if c_ml_ll is not None and c_mkt_ll is not None:
        raw_p = f" *(raw `{c_raw_ll}`)*" if c_raw_ll is not None else ""
        ll_val = f"`{c_ml_ll}`{raw_p}"
        ll_bench = f"Mkt `{c_mkt_ll}` *(n={c_ml_n})*"
    else:
        ll_val = "Pending"
        ll_bench = f"Target n≥{t_g}"

    mid_n = int(cl_audit.get("mid_clv_n") or 0)
    avg_mid = cl_audit.get("avg_mid_clv_pp")
    beat_mid = cl_audit.get("beat_mid_close_pct")
    clv_n = int(cl_audit.get("clv_n") or 0)
    avg_clv = cl_audit.get("avg_clv_pp")
    t_clv = config.READINESS_TARGET_CLV_BETS

    if mid_n > 0 and avg_mid is not None and beat_mid is not None:
        clv_val = f"**`{avg_mid:+.2f}pp`** *({beat_mid:.0f}%)*"
        clv_bench = f"Mid `{mid_n}/{t_clv}` · Px `{avg_clv:+.2f}pp`" if avg_clv is not None else f"Mid `{mid_n}/{t_clv}`"
    elif clv_n > 0 and avg_clv is not None:
        clv_val = "Mid arming"
        clv_bench = f"Px **`{avg_clv:+.2f}pp`** (`{clv_n}/{t_clv}`)"
    else:
        clv_val = "Arming"
        clv_bench = f"`0/{t_clv}`"

    ml_s, pl_s, tot_s, sw_s = perf_cur["ml"], perf_cur["pl"], perf_cur["total"], perf_cur["sweet"]
    all_c = perf_all["combined"]
    return [
        "### Scorecard",
        "| Metric | Live `" + config.REGIME_VERSION + "` | Gate / Bench |",
        "| :--- | :--- | :--- |",
        f"| **Record** | **{comb['w']}W–{comb['l']}L** (`{_fmt_pnl(comb['pnl'])}` · `{_fmt_roi(comb['roi'])}`) | `{n_g} / {t_g}` games |",
        f"| **ML LL** | {ll_val} | {ll_bench} |",
        f"| **CLV** | {clv_val} | {clv_bench} |",
        "",
        f"*All-time: `{all_c['w']}W–{all_c['l']}L` (`{_fmt_pnl(all_c['pnl'])}`) · `{config.REGIME_VERSION}`: ML `{ml_s['w']}-{ml_s['l']}` · PL `{pl_s['w']}-{pl_s['l']}` · Tot `{tot_s['w']}-{tot_s['l']}` · Sweet `{sw_s['w']}-{sw_s['l']}`*",
    ]


def _best_row_signal(r: pd.Series) -> Tuple[int, float, str]:
    """Return (has_active_play, sort_ev, compact_display_text)."""
    plays: List[Tuple[float, str]] = []
    leans: List[Tuple[float, str]] = []
    for pfx in ("ml", "pl", "total"):
        pk = _cs(r.get(f"{pfx}_pick")) or "PASS"
        if pk != "PASS":
            ev = float(r.get(f"{pfx}_ev") or 0.0)
            ol = int(espn_client.safe_int(r.get(f"{pfx}_outlier")) or 0)
            warn = " ⚠️" if ol == 1 else ""
            plays.append((ev, f"**`{_compact_signal_label(pk)} ({ev * 100:+.1f}%)`**{warn}"))
        else:
            ln = _cs(r.get(f"{pfx}_lean"))
            if ln:
                lev = float(r.get(f"{pfx}_lean_ev") or 0.0)
                leans.append((lev, f"{_compact_signal_label(ln)} ({lev * 100:+.1f}%)"))
    if plays:
        plays.sort(key=lambda x: x[0], reverse=True)
        return (1, plays[0][0], plays[0][1])
    if leans:
        leans.sort(key=lambda x: x[0], reverse=True)
        return (0, leans[0][0], leans[0][1])
    return (0, -1.0, "Pass")


def _locked_compact(logged_row: Optional[Dict[str, Any]], state: str) -> str:
    if logged_row is None:
        return "Locked"
    parts = []
    for pc, rc in (("ml_pick", "ml_result"), ("pl_pick", "pl_result"), ("total_pick", "total_result")):
        pk = _cs(logged_row.get(pc)) or "PASS"
        if pk == "PASS":
            continue
        lbl = _compact_signal_label(pk)
        if state == "post":
            rs = _cs(logged_row.get(rc))
            ic = "✅" if rs == "W" else ("❌" if rs == "L" else "➖")
            parts.append(f"{ic} {lbl}")
        else:
            parts.append(f"🔒 {lbl}")
    return " · ".join(parts) if parts else "Pass"


def _compact_slate_rows(proj_df: pd.DataFrame, log_lookup: Optional[Dict[str, Dict[str, Any]]] = None) -> List[str]:
    log_map = log_lookup or {}
    sortable: List[Tuple[int, float, str, str]] = []
    for _, r in proj_df.iterrows():
        gid = _cs(r.get("game_id"))
        away, home = _cs(r.get("away_team")), _cs(r.get("home_team"))
        state = str(r.get("game_state") or "pre").lower()
        t_key = _cs(r.get("commence_time_utc")) or gid
        if state == "pre":
            has_p, ev_v, sig_s = _best_row_signal(r)
            g_ic = "✅" if int(espn_client.safe_int(r.get("goalies_ready")) or 0) == 1 else "🟡"
            mid = f"{_short_tip(r.get('commence_time_ct'))} {g_ic}"
            rank = 0 if has_p == 1 else 1
            sort_v = -ev_v if has_p == 1 else 0.0
            row_s = f"| **{away} @ {home}** | {mid} | {sig_s} |"
        elif state == "in":
            rank, sort_v = 2, 0.0
            mid = _short_live_status(r.get("status_desc"))
            row_s = f"| {away} @ {home} | {mid} | {_locked_compact(log_map.get(gid), state)} |"
        else:
            rank, sort_v = 3, 0.0
            ot_s = " SO" if (espn_client.safe_int(r.get("is_so")) or 0) == 1 else (" OT" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else "")
            mid = f"{espn_client.safe_int(r.get('away_score'))}–{espn_client.safe_int(r.get('home_score'))}{ot_s}"
            row_s = f"| {away} @ {home} | {mid} | {_locked_compact(log_map.get(gid), state)} |"
        sortable.append((rank, sort_v, t_key, row_s))
    sortable.sort(key=lambda x: (x[0], x[1], x[2]))
    return [x[3] for x in sortable]


def _yesterday_summary_and_drawer(log_df: pd.DataFrame, today_et: str) -> Tuple[str, List[str]]:
    if log_df is None or log_df.empty:
        return ("**Yesterday:** No graded slate yet.", [])
    prev = log_df[(log_df["game_date_et"].astype(str) < str(today_et)) & (log_df["logged_game_state"].astype(str).str.lower() == "pre") & (log_df["final_state"] == "post")]
    if prev.empty:
        return ("**Yesterday:** No graded slate yet.", [])
    last_d = str(prev["game_date_et"].max())
    slate = prev[prev["game_date_et"].astype(str) == last_d]
    d_short = last_d[5:]

    pnl_tot = 0.0
    bw = bl = bp = 0
    recap_chips: List[str] = []
    drawer_rows: List[str] = []
    for _, r in slate.iterrows():
        hs = espn_client.safe_int(r.get("home_score")) or 0
        as_ = espn_client.safe_int(r.get("away_score")) or 0
        ot = " OT" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
        b_parts: List[str] = []
        for pc, rc in (("pl_pick", "pl_result"), ("total_pick", "total_result"), ("ml_pick", "ml_result")):
            pk = _cs(r.get(pc)) or "PASS"
            rs = _cs(r.get(rc))
            if pk != "PASS" and rs in ("W", "L", "P"):
                ic = "✅" if rs == "W" else ("❌" if rs == "L" else "➖")
                b_parts.append(f"{ic} {_compact_signal_label(pk)}")
                short_ent = _compact_signal_label(pk).split(" ")[0]
                recap_chips.append(f"{ic} {short_ent}")
                if rs == "W":
                    bw += 1
                elif rs == "L":
                    bl += 1
                else:
                    bp += 1
        pnl_tot += sum(espn_client.safe_float(r.get(c)) or 0.0 for c in ("ml_pnl", "pl_pnl", "total_pnl"))
        bets_s = " · ".join(b_parts) if b_parts else "—"
        drawer_rows.append(f"| **{r['away_team']}@{r['home_team']}** | {as_}–{hs}{ot} *({hs + as_})* | {bets_s} |")

    push_s = f"–{bp}P" if bp else ""
    chips_s = f" — {' · '.join(recap_chips)}" if recap_chips else ""
    summary = f"**Yesterday ({d_short}):** **`{bw}W–{bl}L{push_s}`** (`{pnl_tot:+.2f}u`){chips_s}"
    drawer = [
        "<details>",
        f"<summary><b>Yesterday's Scores ({last_d})</b></summary>",
        "",
        "| Matchup | Final (Tot) | Bets |",
        "| :--- | :---: | :--- |",
        *drawer_rows,
        "",
        "</details>",
    ]
    return (summary, drawer)


def _full_slate_drawer(proj_df: pd.DataFrame, log_lookup: Dict[str, Dict[str, Any]]) -> List[str]:
    rows: List[str] = []
    for _, r in proj_df.iterrows():
        gid = _cs(r.get("game_id"))
        state = str(r.get("game_state") or "pre").lower()
        away, home = _cs(r.get("away_team")), _cs(r.get("home_team"))
        ag = _cs(r.get("away_goalie_icon")) + _goalie_last(r.get("away_goalie"))
        hg = _cs(r.get("home_goalie_icon")) + _goalie_last(r.get("home_goalie"))
        b2b = " · ".join(x for x in (f"{away} B2B" if int(r.get("away_is_b2b", 0)) == 1 else "", f"{home} B2B" if int(r.get("home_is_b2b", 0)) == 1 else "") if x)
        b2b_s = f" ({b2b})" if b2b else ""
        hp = float(r.get("home_win_prob") or 0.5)
        ap = float(r.get("away_win_prob") or 0.5)
        pt, pp = (home, round(hp * 100)) if hp >= 0.5 else (away, round(ap * 100))
        rh = espn_client.safe_float(r.get("raw_home_win_prob"))
        raw_s = f" (raw {rh * 100:.1f}% H)" if rh is not None else ""
        src = _cs(r.get("mkt_source_ml")) or "DK"
        bt = espn_client.safe_float(r.get("total_line"))
        vs_bt = f" vs {bt:g}" if bt is not None else ""
        a_ml = project.format_american(espn_client.parse_american_odds(r.get("away_ml")))
        h_ml = project.format_american(espn_client.parse_american_odds(r.get("home_ml")))

        if state in ("in", "post"):
            sig_cell = _locked_compact(log_lookup.get(gid), state)
        else:
            parts = []
            for pfx in ("pl", "total", "ml"):
                pk = _cs(r.get(f"{pfx}_pick")) or "PASS"
                ln = _cs(r.get(f"{pfx}_lean"))
                if pk != "PASS":
                    ev = float(r.get(f"{pfx}_ev") or 0.0)
                    st = espn_client.safe_float(r.get(f"{pfx}_stake")) or 0.0
                    tk_v = _cs(r.get(f"{pfx}_taker_venue"))
                    tk_px = _fmt_c(r.get(f"{pfx}_taker_price"))
                    tk_ev = _fmt_pct_signed(r.get(f"{pfx}_taker_ev"))
                    skip_s = f" [skip {tk_v} {tk_px}: {tk_ev}]" if (_cs(r.get(f"{pfx}_exec_mode")).upper() == "LIMIT_ONLY" and tk_v) else ""
                    parts.append(f"**{pk}** `{st:.2f}u` `{_fmt_ev(ev)}`{skip_s}")
                elif ln:
                    parts.append(f"*{ln}* `{_fmt_pct_signed(r.get(f'{pfx}_lean_ev'))}`")
            sig_cell = "<br>".join(parts) if parts else "Pass"
        rows.append(
            f"| **{away}@{home}**{b2b_s}<br>{ag} / {hg}<br>`DK {a_ml}/{h_ml}` | **{pt} {pp}%** *({src})*{raw_s}<br>Tot `{float(r['lambda_total']):.1f}`{vs_bt} | {sig_cell} |"
        )
    return [
        "<details>",
        "<summary><b>Full Slate, Goalies & All Leans</b></summary>",
        "",
        "| Matchup / Goalies | Model (Prior) | Plays, Leans & Taker Skip |",
        "| :--- | :---: | :--- |",
        *rows,
        "",
        "</details>",
    ]


def _format_team_injuries(team: str, rep: Dict[str, Any]) -> Optional[str]:
    items = [x for x in (rep or {}).get("display_items", []) if float(x.get("total_impact", 0.0)) >= INJURY_DISPLAY_MIN]
    dtds = (rep or {}).get("dtd_items", [])
    off_l = float((rep or {}).get("off_loss", 0.0))
    def_l = float((rep or {}).get("def_loss", 0.0))
    if not items and not dtds and off_l <= 0 and def_l <= 0:
        return None
    parts = []
    for x in items:
        g_tag = " G" if str(x.get("position") or "").upper() == "G" else ""
        gp_tag = f" ({x['games_missed']}GP)" if isinstance(x.get("games_missed"), int) and x["games_missed"] < 100 else ""
        parts.append(f"{x['player_name']} (-{x['total_impact']:.2f}{g_tag}){gp_tag}")
    dtd_p = []
    for d in dtds:
        gp_tag = f" ({d['games_missed']}GP)" if isinstance(d.get("games_missed"), int) and d["games_missed"] < 100 else ""
        dtd_p.append(f"{d['player_name']}{gp_tag}")
    cap = ([f"-{off_l:.2f} Off"] if off_l > 0 else []) + ([f"-{def_l:.2f} Def"] if def_l > 0 else [])
    segs = ([", ".join(parts)] if parts else []) + ([f"DTD: {', '.join(dtd_p)}"] if dtd_p else [])
    cap_s = f" **[{', '.join(cap)}]**" if cap else ""
    body_s = f": {' · '.join(segs)}" if segs else ""
    return f"**{team}**{cap_s}{body_s}"


def _cl_row(lbl: str, m_n: int, m_ll: Any, p_ll: Any, r_ll: Any, r_n: int, opt: Dict[str, Any]) -> str:
    m_s = m_ll if m_ll is not None else "—"
    p_s = p_ll if p_ll is not None else "—"
    r_s = r_ll if r_ll is not None else "—"
    opt_s = f"`{opt['best_w']}` (`{opt['best_ll']}`)" if opt.get("n", 0) > 0 else "—"
    cur_s = f"`{opt['cur_ll']}`" if opt.get("n", 0) > 0 else "—"
    return f"| {lbl} | {m_n} | `{m_s}` | `{p_s}` | `{r_s}` ({r_n}) | {opt_s} | {cur_s} |"


def _calibration_dossier_drawer(
    meta: Dict[str, Any], proj_df: pd.DataFrame, log_df: pd.DataFrame,
    cl_audit: Dict[str, Any], today_et: str,
) -> List[str]:
    """Self-contained Calibration & Model Audit Dossier (paste README.md alone to audit everything)."""
    cal = meta.get("calibration") or {}
    hm = meta.get("home_model") or {}
    am = meta.get("away_model") or {}
    mlm = meta.get("ml_model") or {}
    tm = meta.get("total_model") or {}
    val = meta.get("validation") or {}
    lines = ["<details>", "<summary><b>Quant Audit Dossier (Self-Contained)</b></summary>", ""]

    pins = []
    checks = [
        ("margin_intercept", cal.get("margin_intercept"), -0.06, 0.06),
        ("margin_slope", cal.get("margin_slope"), 0.95, 1.35),
        ("temp_a", cal.get("temp_a"), -0.06, 0.06),
        ("temp_b", cal.get("temp_b"), 0.80, 1.15),
        ("tot_grid_scale", cal.get("tot_grid_scale"), 0.92, 1.12),
    ]
    for nm, v, lo, hi in checks:
        fv = espn_client.safe_float(v)
        if fv is not None and (abs(fv - lo) <= 1e-4 or abs(fv - hi) <= 1e-4):
            pins.append(f"{nm}={fv}")

    pins_s = ", ".join(pins) if pins else "None"
    trained_s = str(meta.get("trained_utc", "N/A"))[:19]
    lines.extend([
        "### 1. Model & Calibration Parameters (`model_meta.json` Snapshot)",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| Regime / Cal / Trained UTC | `{config.REGIME_VERSION}` · `v{cal.get('cal_version', '?')}` · `{trained_s}Z` |",
        f"| Train Window & Games | `{meta.get('date_min', '?')}` → `{meta.get('date_max', '?')}` ({meta.get('n_games', 0):,} games) |",
        f"| Per-Market Shrinkage | `W_ML={config.W_MKT_ML:.2f}` · `W_PL={config.W_MKT_PL:.2f}` · `W_TOT={config.W_MKT_TOTAL:.2f}` |",
        f"| Exchange Fees | KAL `{config.KALSHI_TAKER_COEF}/{config.KALSHI_ML_MAKER_COEF}` · PMUS `{config.PMUS_TAKER_COEF}/{config.PMUS_MAKER_COEF}` |",
        f"| Risk Controls | `{config.KELLY_FRACTION:.2f}× Kelly [{config.KELLY_MIN_RISK_UNITS:.2f}–{config.KELLY_MAX_RISK_UNITS:.2f}u]` · Game `{config.MAX_GAME_EXPOSURE_UNITS:.2f}u` · Day `{config.MAX_DAILY_EXPOSURE_UNITS:.2f}u` |",
        f"| Goal Ridge (Unpen `is_home`) | α=`{hm.get('alpha', '?')}` · H `{hm.get('train_mean_target', '?')}/{hm.get('train_mean_pred', '?')}` · A `{am.get('train_mean_target', '?')}/{am.get('train_mean_pred', '?')}` · CV MAE `{hm.get('cv_mae', '?')}/{am.get('cv_mae', '?')}` |",
        f"| ML Logit | C=`{mlm.get('c', '?')}` (win `{mlm.get('train_win_rate', '?')}`) · Diag Tot Ridge α=`{tm.get('alpha', '?')}` CV MAE `{tm.get('cv_mae', '?')}` |",
        f"| Grid & ML Calibration | `w_logit={cal.get('w_logit_ml', '?')}` · `margin=({cal.get('margin_intercept', '?')},{cal.get('margin_slope', '?')})` · `temp=({cal.get('temp_a', '?')},{cal.get('temp_b', '?')})` · `tau={cal.get('tau_tie_pull', '?')}` · `eps={cal.get('eps_empty_net', '?')}` |",
        f"| Totals Physical OT Grid | `tot_grid_scale={cal.get('tot_grid_scale', '?')}` · implied shift `{cal.get('tot_mean_shift', '?')}g` |",
        f"| Margin & Bias Checks | OT/SO `{cal.get('cal_ot_so_pct', '?')}% vs {cal.get('obs_ot_so_pct', '?')}%` · 2+ `{cal.get('cal_2plus_margin_pct', '?')}% vs {cal.get('obs_2plus_margin_pct', '?')}%` · Home `{val.get('home_bias_pp', 0.0):+.2f}pp` · Tot `{val.get('total_bias_goals', 0.0):+.3f}g` |",
        f"| Pinned Bounds | `{pins_s}` |",
        "",
    ])

    def _fmt_w(wdict: Dict[str, Any], top_n: int = 10) -> str:
        items = list((wdict or {}).items())[:top_n]
        return ", ".join(f"`{k}:{v:+.4f}`" for k, v in items) if items else "—"

    cur_a = cl_audit.get("cur_regime") or {}
    lines.extend([
        "### 2. Top Feature Weights",
        f"- **Goal Ridge:** {_fmt_w(hm.get('weights') or {}, 12)}",
        f"- **ML Logit:** {_fmt_w(mlm.get('weights') or {}, 10)}",
        "",
        "### 3. Closing-Line Benchmark, CLV & Live Optimal `W_MKT` Solver",
        "",
        "| Market (Cohort) | n | Mkt No-Vig LL | Posted LL | Raw LL (n) | Optimal `w*` (LL) | Current `w` LL |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        _cl_row(f"ML ({config.REGIME_VERSION})", cur_a.get("ml_n", 0), cur_a.get("ml_market_ll"), cur_a.get("ml_posted_ll"), cur_a.get("ml_raw_ll"), cur_a.get("ml_raw_n", 0), cur_a.get("opt_ml") or {}),
        _cl_row(f"Totals ({config.REGIME_VERSION})", cur_a.get("tot_n", 0), cur_a.get("tot_market_ll"), cur_a.get("tot_posted_ll"), cur_a.get("tot_raw_ll"), cur_a.get("tot_raw_n", 0), cur_a.get("opt_tot") or {}),
        _cl_row("ML (All-Time)", cl_audit["ml_n"], cl_audit["ml_market_ll"], cl_audit["ml_posted_ll"], cl_audit["ml_raw_ll"], cl_audit["ml_raw_n"], cl_audit["opt_ml"]),
        _cl_row("Totals (All-Time)", cl_audit["tot_n"], cl_audit["tot_market_ll"], cl_audit["tot_posted_ll"], cl_audit["tot_raw_ll"], cl_audit["tot_raw_n"], cl_audit["opt_tot"]),
        "",
    ])

    all_epx = f"`{cl_audit['clv_n']}` tickets · Avg **`{cl_audit['avg_clv_pp']:+.2f}pp`** · Beat **`{cl_audit['beat_close_pct']:.1f}%`** *(incl. steamed-off & limit spread)*" if cl_audit.get("clv_n", 0) > 0 else "Awaiting next active slate."
    all_mid = f"`{cl_audit['mid_clv_n']}` tickets · Avg **`{cl_audit['avg_mid_clv_pp']:+.2f}pp`** · Beat **`{cl_audit['beat_mid_close_pct']:.1f}%`** *(zero spread credit)*" if cl_audit.get("mid_clv_n", 0) > 0 else "Arming on new entries (no fake backfill)."
    bet_epx = f"EntryPx `{cl_audit['bet_clv_n']}`: `{cl_audit['avg_bet_clv_pp']:+.2f}pp` ({cl_audit['beat_bet_close_pct']:.1f}% beat)" if cl_audit.get("bet_clv_n", 0) > 0 else "EntryPx `0`"
    bet_mid = f"True Mid `{cl_audit['bet_mid_clv_n']}`: `{cl_audit['avg_bet_mid_clv_pp']:+.2f}pp` ({cl_audit['beat_bet_mid_close_pct']:.1f}% beat)" if cl_audit.get("bet_mid_clv_n", 0) > 0 else "True Mid `0` *(arming)*"

    lines.extend([
        f"- **All Posted Entry-Px→Close-Mid:** {all_epx}",
        f"- **All Posted True Mid→Close-Mid:** {all_mid}",
        f"- **Graded-Bet Only (excl. steamed-off):** {bet_epx} · {bet_mid}",
    ])

    if log_df is not None and not log_df.empty:
        tot_r = int(len(log_df))
        pend = int((log_df["final_state"].astype(str).str.lower() == "pre").sum())
        grad = int((log_df["final_state"].astype(str).str.lower() == "post").sum())
        stale = int(((log_df["game_date_et"].astype(str) < str(today_et)) & (log_df["final_state"].astype(str).str.lower() != "post")).sum())
        cur_n = int((log_df["regime"].astype(str) == config.REGIME_VERSION).sum()) if "regime" in log_df.columns else 0
    else:
        tot_r = pend = grad = stale = cur_n = 0

    ex_mix = "—"
    if proj_df is not None and not proj_df.empty and "mkt_source_ml" in proj_df.columns:
        vc = proj_df["mkt_source_ml"].fillna("DK").astype(str).value_counts().to_dict()
        ex_mix = ", ".join(f"{k}:{v}" for k, v in vc.items())
    lines.extend(["", f"**Forward Log Integrity:** `{tot_r}` rows (`{cur_n}` {config.REGIME_VERSION} · `{pend}` pending · `{grad}` graded · `{stale}` stale) · **Today Prior Mix:** `{ex_mix}`", ""])

    if log_df is not None and not log_df.empty:
        cur_g = log_df[(log_df["regime"].astype(str) == config.REGIME_VERSION) & (log_df["final_state"] == "post")].sort_values("game_date_et", ascending=False)
        t_rows = []
        for _, r in cur_g.iterrows():
            for pfx, res_c, risk_c, pnl_c, clv_c, mid_c in (
                ("pl", "pl_result", "pl_risk", "pl_pnl", "pl_clv_prob", "pl_clv_mid"),
                ("total", "total_result", "total_risk", "total_pnl", "total_clv_prob", "total_clv_mid"),
                ("ml", "ml_result", "ml_risk", "ml_pnl", "ml_clv_prob", "ml_clv_mid"),
            ):
                rs = _cs(r.get(res_c))
                if rs in ("W", "L", "P"):
                    cv = espn_client.safe_float(r.get(clv_c))
                    mv = espn_client.safe_float(r.get(mid_c))
                    clv_cell = f"{cv * 100:+.1f}pp" if cv is not None else "—"
                    if mv is not None:
                        clv_cell = f"{clv_cell} ({mv * 100:+.1f}m)"
                    d_short = str(r["game_date_et"])[5:]
                    pk_s = _cs(r.get(f"{pfx}_pick"))
                    rk_v = float(r.get(risk_c) or 0)
                    pn_v = float(r.get(pnl_c) or 0)
                    t_rows.append(f"| {d_short} | {r['away_team']}@{r['home_team']} | {pk_s} | {rs} | `{rk_v:.2f}u` / `{pn_v:+.2f}u` | `{clv_cell}` |")
        if t_rows:
            lines.extend([f"### 4. Recent Graded `{config.REGIME_VERSION}` Tickets (Last 12)", "", "| Date | Game | Pick | Res | Risk / P&L | CLV *(m=Mid)* |", "| :---: | :---: | :--- | :---: | :---: | :---: |", *t_rows[:12], ""])

    if proj_df is not None and not proj_df.empty:
        lines.extend(["### 5. Per-Game Feature, Goalie & Injury Attribution", "", "| Matchup | Prior | 5v5 xG% (A/H) | Goalies (SV%, GSAx, Adj) | Inj O/D | Raw λ → Final λ |", "| :--- | :---: | :---: | :--- | :---: | :---: |"])
        for _, r in proj_df.iterrows():
            a_nm = _goalie_last(r.get("away_goalie"))
            h_nm = _goalie_last(r.get("home_goalie"))
            gc = (
                f"{a_nm} ({float(r.get('away_goalie_sv', 0.902)):.3f},{float(r.get('away_goalie_gsax', 0)):+.2f},{float(r.get('away_goalie_adj', 0)):+.2f}) vs "
                f"{h_nm} ({float(r.get('home_goalie_sv', 0.902)):.3f},{float(r.get('home_goalie_gsax', 0)):+.2f},{float(r.get('home_goalie_adj', 0)):+.2f})"
            )
            ic = f"`-{float(r.get('away_inj_off', 0)):.2f}/-{float(r.get('away_inj_def', 0)):.2f}` vs `-{float(r.get('home_inj_off', 0)):.2f}/-{float(r.get('home_inj_def', 0)):.2f}`"
            rla = float(r.get("raw_lambda_away", r["lambda_away"]))
            rlh = float(r.get("raw_lambda_home", r["lambda_home"]))
            rlt = float(r.get("raw_lambda_total", r["lambda_total"]))
            fla = float(r["lambda_away"])
            flh = float(r["lambda_home"])
            flt = float(r["lambda_total"])
            lc = f"`{rla:.1f}-{rlh:.1f}`({rlt:.1f})→`{fla:.1f}-{flh:.1f}`({flt:.1f})"
            pr_s = _cs(r.get("mkt_source_ml")) or "DK"
            xg_s = f"{float(r.get('away_xg_pct_5v5', 0.5)) * 100:.1f}/{float(r.get('home_xg_pct_5v5', 0.5)) * 100:.1f}%"
            lines.append(f"| **{r['away_team']}@{r['home_team']}** | {pr_s} | {xg_s} | {gc} | {ic} | {lc} |")
        lines.append("")

    return lines + ["</details>"]


def _validation_drawer(meta: Dict[str, Any], log_df: pd.DataFrame) -> List[str]:
    val = meta.get("validation") or {}
    cal = meta.get("calibration") or {}
    lines = ["<details>", "<summary><b>Validation & P&L Charts</b></summary>", ""]
    if val:
        lines.extend([
            "| OOS Holdout Metric | Result |",
            "| :--- | :--- |",
            f"| Sample | {val.get('oof_games', 0):,} Games ({meta.get('date_min', '')} → {meta.get('date_max', '')}) |",
            f"| ML Acc / Brier / LogLoss | **{val.get('ml_accuracy_pct', 0.0)}%** · Brier `{val.get('ml_brier', 0.0)}` · LL `{val.get('ml_log_loss', 0.0)}` |",
            f"| PL -1.5 Brier (H/A) | `{val.get('pl_home_m15_brier', 0.0)}` / `{val.get('pl_away_m15_brier', 0.0)}` |",
            f"| O/U 5.5 Acc / Bias | **{val.get('ou55_accuracy_pct', 0.0)}%** · Home `{val.get('home_bias_pp', 0.0):+.2f}pp` · Tot `{val.get('total_bias_goals', 0.0):+.3f}g` |",
            f"| Goalie-Pull Fit | OT/SO `{cal.get('cal_ot_so_pct', 0.0)}%` vs `{cal.get('obs_ot_so_pct', 0.0)}%` · 2+ `{cal.get('cal_2plus_margin_pct', 0.0)}%` vs `{cal.get('obs_2plus_margin_pct', 0.0)}%` |",
            "",
        ])
        if val.get("ml_buckets"):
            lines.extend(["| Home Win Bucket | n | Model% | Actual% |", "| :--- | :---: | :---: | :---: |"])
            for b in val["ml_buckets"]:
                lines.append(f"| {b['bucket']} | {b['n']} | {b['pred_win_pct']}% | {b['actual_win_pct']}% |")
            lines.append("")
        if val.get("ou_calibration"):
            lines.extend(["| Book Line | Model Over% | Actual Over% | Acc% |", "| :--- | :---: | :---: | :---: |"])
            for o in val["ou_calibration"]:
                lines.append(f"| {o['line']} | {o['pred_over_pct']}% | {o['actual_over_pct']}% | {o['acc_pct']}% |")
            lines.append("")

    cur_s = forward_log.compute_daily_pnl_series(log_df, regime=config.REGIME_VERSION)
    if len(cur_s) >= 2:
        cur_x = ", ".join('"' + p["date_et"][5:] + '"' for p in cur_s[-20:])
        cur_y = ", ".join(f"{p['cum_pnl']:.2f}" for p in cur_s[-20:])
        lines.extend([
            "```mermaid",
            "xychart-beta",
            f'    title "{config.REGIME_VERSION} Live Cohort Cumulative Units"',
            f"    x-axis [{cur_x}]",
            '    y-axis "Units"',
            f"    line [{cur_y}]",
            "```",
            "",
        ])

    all_s = forward_log.compute_daily_pnl_series(log_df)
    if len(all_s) >= 2:
        all_x = ", ".join('"' + p["date_et"][5:] + '"' for p in all_s[-20:])
        all_y = ", ".join(f"{p['cum_pnl']:.2f}" for p in all_s[-20:])
        lines.extend([
            "```mermaid",
            "xychart-beta",
            '    title "All-Time Pre-Tip Cumulative Units (incl. Legacy)"',
            f"    x-axis [{all_x}]",
            '    y-axis "Units"',
            f"    line [{all_y}]",
            "```",
            "",
        ])
    return lines + ["</details>"]


def render_dashboard(
    proj_df: pd.DataFrame, log_df: pd.DataFrame, inj_report: Dict[str, Dict[str, Any]], today_et: str,
    tomorrow_df: Optional[pd.DataFrame] = None, tomorrow_et: Optional[str] = None,
    tomorrow_inj: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    config.ensure_directories()
    time_str = datetime.now(CT_ZONE).strftime("%b %d · %I:%M %p CT").replace(" 0", " ")
    meta = _load_model_meta()
    perf_cur = forward_log.compute_performance_summary(log_df, regime=config.REGIME_VERSION)
    perf_all = forward_log.compute_performance_summary(log_df)
    cl_audit = forward_log.compute_closing_line_audit(log_df)
    pulse = _count_slate_signals(proj_df)
    log_lookup = _build_log_lookup(log_df)
    ow_w, ow_l, ow_pct = _compute_outright_winners(log_df)

    cur_net = perf_cur["combined"]["pnl"]
    cur_col = "brightgreen" if cur_net > 0.01 else ("red" if cur_net < -0.01 else "475569")
    badges = " ".join([
        _badge("Engine", config.REGIME_VERSION, "0284c7"),
        _badge(f"{config.REGIME_VERSION} P&L", f"{cur_net:+.2f}u" if abs(cur_net) >= 0.005 else "0.00u", cur_col),
        _badge("Slate", today_et[5:], "334155"),
    ])

    card_lines, heat_u = _active_action_cards(proj_df, inj_report, tomorrow_df=tomorrow_df, tomorrow_inj=tomorrow_inj)
    sp = [f"{pulse['pre']} Open"]
    if pulse["live"]:
        sp.append(f"{pulse['live']} Live")
    if pulse["final"]:
        sp.append(f"{pulse['final']} Final")
    pulse_s = "Off-Day · 0 Games" if pulse["games"] == 0 else f"{' · '.join(sp)} · **{pulse['open_plays']} Plays** · Heat **`{heat_u:.2f}u / {config.MAX_DAILY_EXPOSURE_UNITS:.1f}u`**"

    lines: List[str] = [
        "# NHL Quant Desk",
        "",
        badges,
        "",
        f"`{time_str}` · {pulse_s}",
        "",
        "### Action Card",
        *card_lines,
        "",
        *_scorecard_section(perf_cur, perf_all, cl_audit),
        "",
    ]

    if pulse["games"] > 0:
        lines.extend([
            "### Slate",
            "| Matchup | Tip / G | Best Signal |",
            "| :--- | :---: | :--- |",
            *_compact_slate_rows(proj_df, log_lookup=log_lookup),
            "",
        ])

    y_summary, y_drawer = _yesterday_summary_and_drawer(log_df, today_et)
    lines.extend([y_summary, "", "---", ""])

    if pulse["games"] > 0:
        lines.extend(_full_slate_drawer(proj_df, log_lookup))
        lines.append("")

    if y_drawer:
        lines.extend(y_drawer)
        lines.append("")

    if pulse["games"] > 0:
        inj_lines = ["<details>", "<summary><b>Injuries & DTD Watch</b></summary>", "", "| Matchup | Impact |", "| :--- | :--- |"]
        for _, r in proj_df.iterrows():
            a_t, h_t = str(r["away_team"]), str(r["home_team"])
            imp = [x for x in (_format_team_injuries(a_t, inj_report.get(a_t) or {}), _format_team_injuries(h_t, inj_report.get(h_t) or {})) if x]
            inj_lines.append(f"| **{a_t}@{h_t}** | {'<br>'.join(imp) if imp else 'None'} |")
        lines.extend(inj_lines + ["", "</details>", ""])

    if tomorrow_df is not None and not tomorrow_df.empty:
        lines.extend([
            "<details>",
            f"<summary><b>Tomorrow · {len(tomorrow_df)} Games ({tomorrow_et or ''})</b></summary>",
            "",
            "| Matchup | Tip / G | Best Signal |",
            "| :--- | :---: | :--- |",
            *_compact_slate_rows(tomorrow_df),
            "",
            "</details>",
            "",
        ])

    lines.extend(_validation_drawer(meta, log_df))
    lines.append("")
    lines.extend(_calibration_dossier_drawer(meta, proj_df, log_df, cl_audit, today_et))
    lines.extend(["", f"*Outright All-Time: {ow_w}W–{ow_l}L ({ow_pct:.1f}%) · Shrink: ML {int(config.W_MKT_ML*100)}% / PL {int(config.W_MKT_PL*100)}% / Tot {int(config.W_MKT_TOTAL*100)}%*", ""])

    markdown = "\n".join(lines)
    config.SIGNALS_MD.write_text(markdown, encoding="utf-8")
    config.README_MD.write_text(markdown, encoding="utf-8")
    print(f"[signals] Synced {config.REGIME_VERSION} Trading Terminal dashboard to {config.SIGNALS_MD} and {config.README_MD}.")
    return markdown
```


================================================================================
FILE: backtest_audit.py
================================================================================

```python
from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

import config
import espn_client
import exchanges
import features
import model
import project

OUT_PATH = config.REPORTS_DIR / "CALIBRATION_AUDIT.md"
W_GRID = np.linspace(0.0, 1.0, 21)


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 0.005, 0.995)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _optimal_w_mkt(y: np.ndarray, p_raw: np.ndarray, p_mkt: np.ndarray) -> Tuple[float, float, float, float]:
    zr = logit(np.clip(p_raw, 0.005, 0.995))
    zm = logit(np.clip(p_mkt, 0.005, 0.995))
    bw, bl = 0.5, 999.0
    for w in W_GRID:
        ll = _bce(y, expit((1.0 - w) * zr + w * zm))
        if ll < bl:
            bl, bw = ll, float(w)
    return (round(bw, 2), round(bl, 4), round(_bce(y, expit(zr)), 4), round(_bce(y, expit(zm)), 4))


def _calib_a_b(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    if len(y) < 30 or len(np.unique(y)) < 2:
        return (0.0, 1.0)
    clf = LogisticRegression(C=1e5, max_iter=500)
    clf.fit(logit(np.clip(p, 0.005, 0.995)).reshape(-1, 1), y.astype(int))
    return (round(float(clf.intercept_[0]), 3), round(float(clf.coef_[0][0]), 3))


def _load_games_with_odds_cache() -> pd.DataFrame:
    games = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    if not config.ODDS_CACHE_CSV.exists():
        return games
    try:
        oc = pd.read_csv(config.ODDS_CACHE_CSV, dtype={"game_id": str})
    except Exception:
        return games
    if oc.empty:
        return games
    oc_map = {espn_client.clean_str(r["game_id"]): r.to_dict() for _, r in oc.iterrows() if espn_client.clean_str(r["game_id"])}
    out = games.copy()
    for idx, r in out.iterrows():
        c = oc_map.get(espn_client.clean_str(r.get("game_id")))
        if not c:
            continue
        if (
            espn_client.clean_str(c.get("home_team")) == espn_client.clean_str(r.get("away_team"))
            and espn_client.clean_str(c.get("away_team")) == espn_client.clean_str(r.get("home_team"))
        ):
            c = espn_client._flip_odds_sides(c)
        for k in ("home_ml", "away_ml", "home_spread", "away_spread", "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds"):
            if espn_client.safe_float(out.at[idx, k]) is None and espn_client.safe_float(c.get(k)) is not None:
                out.at[idx, k] = c.get(k)
    return out


def _fit_unpenalized_home_ridge(X_u: pd.DataFrame, y_u: pd.Series, w_u: np.ndarray) -> Tuple[StandardScaler, Ridge, List[str]]:
    cols_nh = [c for c in X_u.columns if c != "is_home"]
    sc = StandardScaler()
    Xn = sc.fit_transform(X_u[cols_nh])
    ih = (X_u["is_home"].to_numpy(dtype=float) - 0.5) * 10.0
    Xa = np.column_stack([Xn, ih])
    ya = y_u.to_numpy(dtype=float)
    tscv = TimeSeriesSplit(n_splits=4)
    n_full = max(float(w_u.sum()), 1.0)
    best_a, best_e = float(model.ALPHA_GRID[len(model.ALPHA_GRID) // 2]), 1e9
    for a in model.ALPHA_GRID:
        errs, ws = [], []
        for tr, va in tscv.split(Xa):
            reg = Ridge(alpha=float(a) * (max(float(w_u[tr].sum()), 1.0) / n_full))
            reg.fit(Xa[tr], ya[tr], sample_weight=w_u[tr])
            errs.append(float(np.average((ya[va] - reg.predict(Xa[va])) ** 2, weights=w_u[va])))
            ws.append(float(w_u[va].sum()))
        ae = float(np.average(errs, weights=ws))
        if ae < best_e:
            best_e, best_a = ae, float(a)
    reg = Ridge(alpha=best_a)
    reg.fit(Xa, ya, sample_weight=w_u)
    return sc, reg, cols_nh


def _run_oof_preds(df: pd.DataFrame, unpen_home: bool = True, n_splits: int = 5) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    X_h = features.get_side_feature_matrix(df, "home")[model.SIDE_TRAIN_COLS].copy()
    X_a = features.get_side_feature_matrix(df, "away")[model.SIDE_TRAIN_COLS].copy()
    X_d = (X_h - X_a)[model.ML_DIFF_COLS].astype(float)
    y_h = df["target_home_reg"].astype(float)
    y_a = df["target_away_reg"].astype(float)
    y_w = pd.to_numeric(df["home_winner"], errors="coerce").fillna(0).astype(int)

    n = len(df)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w_all = np.exp(-age / model.TRAIN_DECAY_SCALE_GAMES); w_all /= np.mean(w_all)
    oof_h = np.full(n, np.nan); oof_a = np.full(n, np.nan); oof_l = np.full(n, np.nan)
    tscv = TimeSeriesSplit(n_splits=n_splits)

    for tr, te in tscv.split(X_h):
        wt = w_all[tr] / np.mean(w_all[tr])
        X_u, y_u, w_u = model._interleave_home_away(X_h.iloc[tr], y_h.iloc[tr], X_a.iloc[tr], y_a.iloc[tr], wt)
        Xh_te, Xa_te = X_h.iloc[te].copy(), X_a.iloc[te].copy()
        Xh_te["is_home"], Xa_te["is_home"] = 1.0, 0.0
        if unpen_home:
            sc, reg, cn = _fit_unpenalized_home_ridge(X_u, y_u, w_u)
            oof_h[te] = reg.predict(np.column_stack([sc.transform(Xh_te[cn]), np.full(len(te), 5.0)]))
            oof_a[te] = reg.predict(np.column_stack([sc.transform(Xa_te[cn]), np.full(len(te), -5.0)]))
        else:
            gp, _ = model._fit_weighted_ridge_ts(X_u, y_u, w_u)
            oof_h[te] = gp.predict(Xh_te); oof_a[te] = gp.predict(Xa_te)
        mp, _ = model._fit_weighted_logit_ts(X_d.iloc[tr], y_w.iloc[tr], wt)
        oof_l[te] = mp.predict_proba(X_d.iloc[te])[:, 1]
    return oof_h, oof_a, oof_l


def _ot_adjusted_total_pmf(lh: np.ndarray, la: np.ndarray, tau: float, eps: float, scale: float = 1.0, mode: str = "physical") -> np.ndarray:
    """
    Build official final-total PMF (T=0..25) directly from the 11x11 regulation Poisson grid:
      - Physical: tied reg (k,k) -> OT (+1 goal: 2k+1); 1-goal -> stays (1-eps-tau: i+j),
        empty-net (eps: i+j+1), goalie-pull tie + OT (tau: i+j+2).
      - Parity: tied reg -> +1; 1-goal -> stays (1-eps: i+j), empty-net (eps: i+j+1).
    """
    k = np.arange(0, 11)
    lh_s = np.clip(lh * scale, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    la_s = np.clip(la * scale, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    ph = poisson.pmf(k[None, :], lh_s[:, None]); ph /= ph.sum(axis=1, keepdims=True)
    pa = poisson.pmf(k[None, :], la_s[:, None]); pa /= pa.sum(axis=1, keepdims=True)
    g = ph[:, :, None] * pa[:, None, :]

    pmf = np.zeros((len(lh), 26), dtype=float)
    for i in range(11):
        for j in range(11):
            pij = g[:, i, j]
            s = i + j
            diff = abs(i - j)
            if diff == 0:
                pmf[:, s + 1] += pij
            elif diff == 1:
                if mode == "physical":
                    pmf[:, s] += (1.0 - eps - tau) * pij
                    pmf[:, s + 1] += eps * pij
                    pmf[:, s + 2] += tau * pij
                else:
                    pmf[:, s] += (1.0 - eps) * pij
                    pmf[:, s + 1] += eps * pij
            else:
                pmf[:, s] += pij
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return pmf


def _probs_from_pmf(pmf: np.ndarray, ln: float) -> np.ndarray:
    t = np.arange(pmf.shape[1])
    po = pmf[:, t > ln + 1e-9].sum(axis=1)
    pu = pmf[:, t < ln - 1e-9].sum(axis=1)
    return np.clip(po / np.maximum(po + pu, 1e-9), 0.005, 0.995)


def _fit_side_cal(
    rh: np.ndarray, ra: np.ndarray, pl: np.ndarray,
    yw: np.ndarray, yot: np.ndarray, hs: np.ndarray, as_: np.ndarray,
    cal_decay: float = 750.0, split_eps: bool = False,
) -> Dict[str, float]:
    n = len(rh)
    age = np.arange(n - 1, -1, -1, dtype=float)
    rw = np.exp(-age / cal_decay); rw /= np.mean(rw)
    lam_sum, raw_diff = rh + ra, rh - ra
    obs_tie = float(np.average(yot, weights=rw))
    obs_h2 = float(np.average(((hs - as_) >= 2).astype(float), weights=rw))
    obs_a2 = float(np.average(((as_ - hs) >= 2).astype(float), weights=rw))
    obs_2p = obs_h2 + obs_a2

    k = np.arange(0, 11)
    margin = k[:, None] - k[None, :]

    def _comp(b0: float, b1: float):
        cd = b0 + b1 * raw_diff
        lh = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        ph = poisson.pmf(k[None, :], lh[:, None]); pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
        g = ph[:, :, None] * pa[:, None, :]
        return g[:, margin >= 2].sum(axis=1), g[:, margin <= -2].sum(axis=1), g[:, margin == 1].sum(axis=1), g[:, margin == -1].sum(axis=1), g[:, margin == 0].sum(axis=1)

    tau, eh, ea, b0, b1 = 0.0, 0.0, 0.0, 0.0, 1.15
    for _ in range(2):
        def obj(par: np.ndarray, ct: float = tau, ceh: float = eh, cea: float = ea) -> float:
            r2h, r2a, r1h, r1a, rt0 = _comp(float(par[0]), float(par[1]))
            ch2, ca2 = r2h + ceh * r1h, r2a + cea * r1a
            ch1, ca1 = (1.0 - ceh - ct) * r1h, (1.0 - cea - ct) * r1a
            ctie = rt0 + ct * (r1h + r1a)
            hr, ar = ch2 + ch1, ca2 + ca1
            ots = np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62)
            return float(log_loss(yw, np.clip(hr + ots * ctie, 0.01, 0.99), sample_weight=rw))

        opt = minimize(obj, x0=np.array([b0, b1]), bounds=[(-0.06, 0.06), (0.95, 1.35)], method="L-BFGS-B")
        if opt.success:
            b0, b1 = float(opt.x[0]), float(opt.x[1])
        r2h, r2a, r1h, r1a, rt0 = _comp(b0, b1)
        m1 = float(np.average(r1h + r1a, weights=rw))
        tau = float(np.clip((obs_tie - float(np.average(rt0, weights=rw))) / max(m1, 0.05), 0.0, 0.28))
        if split_eps:
            eh = float(np.clip((obs_h2 - float(np.average(r2h, weights=rw))) / max(float(np.average(r1h, weights=rw)), 0.03), 0.0, 0.38))
            ea = float(np.clip((obs_a2 - float(np.average(r2a, weights=rw))) / max(float(np.average(r1a, weights=rw)), 0.03), 0.0, 0.38))
            eh = min(eh, max(0.0, 0.58 - tau)); ea = min(ea, max(0.0, 0.58 - tau))
        else:
            ev = float(np.clip((obs_2p - float(np.average(r2h + r2a, weights=rw))) / max(m1, 0.05), 0.0, 0.34))
            if tau + ev > 0.58:
                sc = 0.58 / (tau + ev); tau *= sc; ev *= sc
            eh = ea = ev

    r2h, r2a, r1h, r1a, rt0 = _comp(b0, b1)
    ch2, ca2 = r2h + eh * r1h, r2a + ea * r1a
    ch1, ca1 = (1.0 - eh - tau) * r1h, (1.0 - ea - tau) * r1a
    ctie = rt0 + tau * (r1h + r1a)
    hr, ar = ch2 + ch1, ca2 + ca1
    pg = np.clip(hr + np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62) * ctie, 0.01, 0.99)
    plc = np.clip(pl, 0.01, 0.99)

    bopt = minimize(
        lambda p: float(log_loss(yw, np.clip(expit(float(p[1]) + float(p[2]) * logit(np.clip(float(p[0]) * plc + (1.0 - float(p[0])) * pg, 0.01, 0.99))), 0.01, 0.99), sample_weight=rw)),
        x0=np.array([0.4, 0.0, 1.0]), bounds=[(0.0, 0.65), (-0.06, 0.06), (0.80, 1.15)], method="L-BFGS-B",
    )
    wl, ta, tb = (float(bopt.x[0]), float(bopt.x[1]), float(bopt.x[2])) if bopt.success else (0.4, 0.0, 1.0)
    return {"b0": b0, "b1": b1, "tau": tau, "eh": eh, "ea": ea, "w_logit": wl, "ta": ta, "tb": tb}


def _apply_side_cal(rh: np.ndarray, ra: np.ndarray, pl: np.ndarray, cal: Dict[str, float]) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    lam_sum = rh + ra
    cd = cal["b0"] + cal["b1"] * (rh - ra)
    lh = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    la = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    k = np.arange(0, 11); margin = k[:, None] - k[None, :]
    ph = poisson.pmf(k[None, :], lh[:, None]); pa = poisson.pmf(k[None, :], la[:, None])
    ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
    g = ph[:, :, None] * pa[:, None, :]
    r2h, r2a = g[:, margin >= 2].sum(axis=1), g[:, margin <= -2].sum(axis=1)
    r1h, r1a, rt0 = g[:, margin == 1].sum(axis=1), g[:, margin == -1].sum(axis=1), g[:, margin == 0].sum(axis=1)
    ch2, ca2 = r2h + cal["eh"] * r1h, r2a + cal["ea"] * r1a
    ch1, ca1 = (1.0 - cal["eh"] - cal["tau"]) * r1h, (1.0 - cal["ea"] - cal["tau"]) * r1a
    ctie = rt0 + cal["tau"] * (r1h + r1a)
    hr, ar = ch2 + ch1, ca2 + ca1
    pg = np.clip(hr + np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62) * ctie, 0.01, 0.99)
    pb = np.clip(cal["w_logit"] * np.clip(pl, 0.01, 0.99) + (1.0 - cal["w_logit"]) * pg, 0.01, 0.99)
    pml = np.clip(expit(cal["ta"] + cal["tb"] * logit(pb)), 0.01, 0.99)
    return pml, np.clip(ch2, 0.01, 0.99), np.clip(ca2, 0.01, 0.99), lh, la


def _sim_ml_slice(sub: pd.DataFrame, p_ml: np.ndarray, w_mkt: float, fee_mode: str = "dk", price_band: Optional[str] = None) -> Dict[str, Any]:
    w = l = 0
    pnl = risk = 0.0
    rets: List[float] = []
    for i, (_, r) in enumerate(sub.iterrows()):
        hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
        if hs is None or as_ is None or hs == as_:
            continue
        hm, am = espn_client.parse_american_odds(r.get("home_ml")), espn_client.parse_american_odds(r.get("away_ml"))
        hnv, anv = project.devig_two_way(project.american_to_implied_prob(hm), project.american_to_implied_prob(am))
        if hnv is None or anv is None:
            continue
        ph = float(expit((1.0 - w_mkt) * logit(p_ml[i]) + w_mkt * logit(hnv)))
        best = None
        for side, pm, pnv, od in (("home", ph, hnv, hm), ("away", 1.0 - ph, anv, am)):
            if od is None or pm < 0.42:
                continue
            if fee_mode == "dk":
                ev = project.compute_true_ev(pm, od)
                imp = project.american_to_implied_prob(od)
                b = project.american_to_profit_per_unit(od)
                if ev is None or imp is None or b is None:
                    continue
                edge = pm - imp
            else:
                coef = 0.0 if fee_mode == "maker0" else (0.0175 if fee_mode == "kal_mk" else (0.07 if fee_mode == "kal_tk" else 0.11))
                ev, edge, cost = exchanges.calc_ev_for_price(pm, min(max(pnv, 0.02), 0.98), coef)
                b = (1.0 - cost) / cost
            if ev >= 0.03 and edge >= 0.015:
                if best is None or ev > best[0]:
                    best = (ev, side, od, b)
        if not best:
            continue
        _, side, od, b = best
        if price_band == "dog" and od < 100:
            continue
        if price_band == "coin" and not (-130 <= od <= -100):
            continue
        if price_band == "sfav" and not (-175 <= od <= -131):
            continue
        if price_band == "bfav" and od > -176:
            continue
        win = (hs > as_) if side == "home" else (as_ > hs)
        dp = b if win else -1.0
        w += int(win); l += int(not win); pnl += dp; risk += 1.0; rets.append(dp)
    se = float(np.std(rets, ddof=1) * np.sqrt(len(rets))) if len(rets) >= 5 else 0.0
    z = (pnl / se) if se > 1e-6 else 0.0
    return {"n": w + l, "w": w, "l": l, "pnl": round(pnl, 2), "roi": round(100.0 * pnl / risk, 1) if risk else 0.0, "z": round(z, 2)}


def _sim_market_generic(sub: pd.DataFrame, p_home_m15: np.ndarray, p_away_m15: np.ndarray, p55: np.ndarray, p65: np.ndarray, w_pl: float, w_tot: float) -> Dict[str, Any]:
    pw = pl = tw = tl = 0; ppnl = tpnl = 0.0
    for i, (_, r) in enumerate(sub.iterrows()):
        hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
        if hs is None or as_ is None or hs == as_:
            continue
        hsp = espn_client.safe_float(r.get("home_spread"))
        hso, aso = espn_client.parse_american_odds(r.get("home_spread_odds")), espn_client.parse_american_odds(r.get("away_spread_odds"))
        if hsp is not None and abs(abs(hsp) - 1.5) < 1e-4:
            hpnv, apnv = project.devig_two_way(project.american_to_implied_prob(hso), project.american_to_implied_prob(aso))
            if hpnv is not None and apnv is not None:
                p_hr = float(p_home_m15[i] if hsp < 0 else (1.0 - p_away_m15[i]))
                ph = float(expit((1.0 - w_pl) * logit(np.clip(p_hr, 0.005, 0.995)) + w_pl * logit(hpnv)))
                best = None
                for s, ln, pm, od in (("home", hsp, ph, hso), ("away", -hsp, 1.0 - ph, aso)):
                    ev, imp, b = project.compute_true_ev(pm, od), project.american_to_implied_prob(od), project.american_to_profit_per_unit(od)
                    if ev is not None and imp is not None and b is not None and ev >= 0.03 and (pm - imp) >= 0.015:
                        if best is None or ev > best[0]: best = (ev, s, ln, b)
                if best:
                    _, s, ln, b = best
                    win = (((hs - as_) if s == "home" else (as_ - hs)) + ln) > 0
                    pw += int(win); pl += int(not win); ppnl += (b if win else -1.0)
        tl_v = espn_client.safe_float(r.get("total_line"))
        oo, uo = espn_client.parse_american_odds(r.get("over_odds")), espn_client.parse_american_odds(r.get("under_odds"))
        if tl_v is not None and tl_v in (5.5, 6.5):
            onv, unv = project.devig_two_way(project.american_to_implied_prob(oo), project.american_to_implied_prob(uo))
            if onv is not None and unv is not None:
                po = float(expit((1.0 - w_tot) * logit(p55[i] if tl_v == 5.5 else p65[i]) + w_tot * logit(onv)))
                best = None
                for s, pm, od in (("OVER", po, oo), ("UNDER", 1.0 - po, uo)):
                    ev, imp, b = project.compute_true_ev(pm, od), project.american_to_implied_prob(od), project.american_to_profit_per_unit(od)
                    if ev is not None and imp is not None and b is not None and ev >= 0.03 and (pm - imp) >= 0.015:
                        if best is None or ev > best[0]: best = (ev, s, b)
                if best:
                    _, s, b = best
                    win = ((hs + as_) > tl_v) if s == "OVER" else ((hs + as_) < tl_v)
                    tw += int(win); tl += int(not win); tpnl += (b if win else -1.0)
    return {"pl": (pw, pl, round(ppnl, 2)), "tot": (tw, tl, round(tpnl, 2))}


def main() -> None:
    config.ensure_directories()
    games = _load_games_with_odds_cache()
    mp_df = features._load_moneypuck_games()
    feat_df = features.build_feature_table(games, mp_df=mp_df)
    post = feat_df[feat_df["game_state"] == "post"].dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total", "home_score", "away_score"]
    ).sort_values(["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)

    # 1. Modern OOF (season >= 2025) with Unpenalized is_home vs Baseline
    t25 = post[pd.to_numeric(post["season"], errors="coerce") >= 2025].reset_index(drop=True)
    rh_b, ra_b, pl_b = _run_oof_preds(t25, unpen_home=False, n_splits=5)
    rh_u, ra_u, pl_u = _run_oof_preds(t25, unpen_home=True, n_splits=5)
    ok = (~np.isnan(rh_u)) & (~np.isnan(ra_u)) & (~np.isnan(pl_u))
    sub = t25.loc[ok].reset_index(drop=True)
    rh_b, ra_b, pl_b = rh_b[ok], ra_b[ok], pl_b[ok]
    rh_u, ra_u, pl_u = rh_u[ok], ra_u[ok], pl_u[ok]
    sp = max(len(sub) // 2, 100)
    te_df = sub.iloc[sp:].reset_index(drop=True)
    yw_all = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    yo_all = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hs_all = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    as_all = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    yw_te, hs_te, as_te = yw_all[sp:], hs_all[sp:], as_all[sp:]
    tot_te = hs_te + as_te
    m60 = tot_te != 6.0

    lines = [
        "# 🧪 NHL Round-2 Calibration & `v20` Validation Audit (Read-Only)",
        "",
        f"**Generated UTC:** `{datetime.now(timezone.utc).isoformat()[:19]}Z` | **Modern Holdout:** `{len(te_df):,}` games (`{te_df['game_date_et'].min()} → {te_df['game_date_et'].max()}`)",
        "",
        "## 1. Rolling Recalibration Test (Refit Every 150 Games Strictly on Past Data)",
        "",
        "| Variant | ML LL | ML Brier | Cal (a, b) | H-Bias | PL H/A Brier |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    best_roll_p = None
    for lbl, r_h, r_a, p_l, dec, s_ep in (
        ("Static v19 (penalized, 750)", rh_b, ra_b, pl_b, 750.0, False),
        ("Rolling v19 (penalized, 750)", rh_b, ra_b, pl_b, 750.0, False),
        ("Rolling unpen_home (750)", rh_u, ra_u, pl_u, 750.0, False),
        ("Rolling unpen_home (450)", rh_u, ra_u, pl_u, 450.0, False),
        ("Rolling unpen_home (350)", rh_u, ra_u, pl_u, 350.0, False),
        ("Rolling unpen_home (250)", rh_u, ra_u, pl_u, 250.0, False),
        ("Rolling unpen_home (350, split_eps)", rh_u, ra_u, pl_u, 350.0, True),
    ):
        n_te = len(te_df)
        pml = np.zeros(n_te); ph2 = np.zeros(n_te); pa2 = np.zeros(n_te)
        lh_out = np.zeros(n_te); la_out = np.zeros(n_te); tau_last = eps_last = 0.0
        if lbl.startswith("Static"):
            cc = _fit_side_cal(r_h[:sp], r_a[:sp], p_l[:sp], yw_all[:sp], yo_all[:sp], hs_all[:sp], as_all[:sp], cal_decay=dec, split_eps=s_ep)
            pml, ph2, pa2, lh_out, la_out = _apply_side_cal(r_h[sp:], r_a[sp:], p_l[sp:], cc)
            tau_last, eps_last = cc["tau"], 0.5 * (cc["eh"] + cc["ea"])
        else:
            for start in range(sp, len(sub), 150):
                end = min(start + 150, len(sub))
                cc = _fit_side_cal(r_h[:start], r_a[:start], p_l[:start], yw_all[:start], yo_all[:start], hs_all[:start], as_all[:start], cal_decay=dec, split_eps=s_ep)
                a1, a2, a3, a4, a5 = _apply_side_cal(r_h[start:end], r_a[start:end], p_l[start:end], cc)
                pml[start-sp:end-sp], ph2[start-sp:end-sp], pa2[start-sp:end-sp] = a1, a2, a3
                lh_out[start-sp:end-sp], la_out[start-sp:end-sp] = a4, a5
                tau_last, eps_last = cc["tau"], 0.5 * (cc["eh"] + cc["ea"])
        ca, cb = _calib_a_b(yw_te, pml)
        hb = (pml.mean() - yw_te.mean()) * 100.0
        lines.append(f"| {lbl} | `{_bce(yw_te, pml):.4f}` | `{brier_score_loss(yw_te, pml):.4f}` | `({ca},{cb})` | {hb:+.2f}pp | `{brier_score_loss(((hs_te-as_te)>=2).astype(int), ph2):.4f}/{brier_score_loss(((as_te-hs_te)>=2).astype(int), pa2):.4f}` |")
        if lbl == "Rolling unpen_home (350)":
            best_roll_p = (pml, ph2, pa2, lh_out, la_out, tau_last, eps_last)

    assert best_roll_p is not None
    pml_v20, ph2_v20, pa2_v20, lh_v20, la_v20, tau_v20, eps_v20 = best_roll_p

    # 2. Exact OT-Adjusted Score-Grid Totals vs Plain Poisson vs NegBin
    lines.extend(["", "## 2. Totals Distribution Battle (Same Unseen Holdout, Zero Leakage)", ""])
    tot_tr = hs_all[:sp] + as_all[:sp]
    rw_t = np.exp(-np.arange(sp - 1, -1, -1, dtype=float) / 450.0); rw_t /= np.mean(rw_t)
    reg_sum_tr = rh_u[:sp] + ra_u[:sp]
    obs_ratio = float(np.clip(np.average(tot_tr, weights=rw_t) / np.average(reg_sum_tr, weights=rw_t), 0.95, 1.15))

    def _eval_tot_pmf(pmf_te: np.ndarray, lbl: str) -> Tuple[str, np.ndarray, np.ndarray]:
        p55 = _probs_from_pmf(pmf_te, 5.5)
        p60 = _probs_from_pmf(pmf_te, 6.0)
        p65 = _probs_from_pmf(pmf_te, 6.5)
        ll55 = _bce((tot_te > 5.5).astype(float), p55)
        ll60 = _bce((tot_te[m60] > 6.0).astype(float), p60[m60])
        ll65 = _bce((tot_te > 6.5).astype(float), p65)
        exp_m = (pmf_te * np.arange(pmf_te.shape[1])[None, :]).sum(axis=1)
        row = f"| **{lbl}** | `{(ll55+ll60+ll65)/3:.4f}` | `{ll55:.4f}` | `{ll60:.4f}` | `{ll65:.4f}` | `{exp_m.mean()-tot_te.mean():+.3f}g` | {p55.mean()*100:.1f}% vs {(tot_te>5.5).mean()*100:.1f}% | {p65.mean()*100:.1f}% vs {(tot_te>6.5).mean()*100:.1f}% |"
        return row, p55, p65

    # Compare NegBin, Plain Poisson, Parity Grid, Physical Goalie-Pull Grid
    t_arr = np.arange(26)
    shift_tr = float(np.average(tot_tr - reg_sum_tr, weights=rw_t))
    mu_te = np.clip(rh_u[sp:] + ra_u[sp:] + shift_tr, 3.5, 9.5)
    pmf_nb = nbinom.pmf(t_arr[None, :], mu_te[:, None] / 0.275, 1.0 / 1.275); pmf_nb /= pmf_nb.sum(axis=1, keepdims=True)
    pmf_po = poisson.pmf(t_arr[None, :], mu_te[:, None]); pmf_po /= pmf_po.sum(axis=1, keepdims=True)
    # Match exact weighted mean total for Parity & Physical grids
    pmf_par_raw = _ot_adjusted_total_pmf(rh_u[:sp], ra_u[:sp], tau_v20, eps_v20, scale=1.0, mode="parity")
    par_scale = float(np.clip(np.average(tot_tr, weights=rw_t) / np.average((pmf_par_raw * t_arr[None, :]).sum(axis=1), weights=rw_t), 0.90, 1.15))
    pmf_par = _ot_adjusted_total_pmf(rh_u[sp:], ra_u[sp:], tau_v20, eps_v20, scale=par_scale, mode="parity")

    pmf_phy_raw = _ot_adjusted_total_pmf(rh_u[:sp], ra_u[:sp], tau_v20, eps_v20, scale=1.0, mode="physical")
    phy_scale = float(np.clip(np.average(tot_tr, weights=rw_t) / np.average((pmf_phy_raw * t_arr[None, :]).sum(axis=1), weights=rw_t), 0.90, 1.15))
    pmf_phy = _ot_adjusted_total_pmf(rh_u[sp:], ra_u[sp:], tau_v20, eps_v20, scale=phy_scale, mode="physical")

    # Also test Physical OT Grid with rolling mean scale (every 150 games)
    pmf_phy_r = np.zeros((len(te_df), 26))
    for start in range(sp, len(sub), 150):
        end = min(start + 150, len(sub))
        rwt = np.exp(-np.arange(start - 1, -1, -1, dtype=float) / 450.0); rwt /= np.mean(rwt)
        raw_p = _ot_adjusted_total_pmf(rh_u[:start], ra_u[:start], tau_v20, eps_v20, scale=1.0, mode="physical")
        sc_p = float(np.clip(np.average(hs_all[:start] + as_all[:start], weights=rwt) / np.average((raw_p * t_arr[None, :]).sum(axis=1), weights=rwt), 0.90, 1.15))
        pmf_phy_r[start-sp:end-sp] = _ot_adjusted_total_pmf(rh_u[start:end], ra_u[start:end], tau_v20, eps_v20, scale=sc_p, mode="physical")

    r_nb, _, _ = _eval_tot_pmf(pmf_nb, "NegBin (disp=1.275)")
    r_po, _, _ = _eval_tot_pmf(pmf_po, "Plain Poisson (disp=1.0)")
    r_pa, _, _ = _eval_tot_pmf(pmf_par, "Parity Grid (static scale)")
    r_ph, _, _ = _eval_tot_pmf(pmf_phy, "Physical OT Grid (static)")
    r_pr, p55_v20, p65_v20 = _eval_tot_pmf(pmf_phy_r, "Physical OT Grid (rolling)")

    lines.extend([
        "| Distribution | Avg LL | 5.5 LL | 6.0 LL | 6.5 LL | Bias | O5.5 Pred vs Act | O6.5 Pred vs Act |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        r_nb, r_po, r_pa, r_ph, r_pr,
        "",
        "**Exact PMF Check (`T=0..11+`, Actual vs. NegBin vs. Physical OT Grid):**",
        "| Goals | Actual% | NegBin% | Phys OT Grid% | OT Diff |",
        "| :---: | :---: | :---: | :---: | :---: |",
    ])
    for g_val in range(0, 12):
        if g_val < 11:
            act_p = float((tot_te == g_val).mean()) * 100.0
            nb_p = float(pmf_nb[:, g_val].mean()) * 100.0
            ot_p = float(pmf_phy_r[:, g_val].mean()) * 100.0
            gl = str(g_val)
        else:
            act_p = float((tot_te >= 11).mean()) * 100.0
            nb_p = float(pmf_nb[:, 11:].sum(axis=1).mean()) * 100.0
            ot_p = float(pmf_phy_r[:, 11:].sum(axis=1).mean()) * 100.0
            gl = "11+"
        lines.append(f"| {gl} | {act_p:.1f}% | {nb_p:.1f}% | {ot_p:.1f}% | {ot_p - act_p:+.1f}pp |")

    # 3. Real Closing-Odds Validation on Modern Holdout (v20)
    ym, prm, pmm, yp, prp, pmp, yt, prt, pmt = [], [], [], [], [], [], [], [], []
    for i, (_, r) in enumerate(te_df.iterrows()):
        hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
        if hs is None or as_ is None or hs == as_: continue
        hnv, _ = project.devig_two_way(project.american_to_implied_prob(espn_client.parse_american_odds(r.get("home_ml"))), project.american_to_implied_prob(espn_client.parse_american_odds(r.get("away_ml"))))
        if hnv is not None: ym.append(1 if hs > as_ else 0); prm.append(float(pml_v20[i])); pmm.append(hnv)
        hsp = espn_client.safe_float(r.get("home_spread"))
        hpnv, _ = project.devig_two_way(project.american_to_implied_prob(espn_client.parse_american_odds(r.get("home_spread_odds"))), project.american_to_implied_prob(espn_client.parse_american_odds(r.get("away_spread_odds"))))
        if hsp is not None and abs(abs(hsp) - 1.5) < 1e-4 and hpnv is not None:
            yp.append(1 if ((hs - as_) + hsp > 0) else 0); prp.append(float(ph2_v20[i] if hsp < 0 else (1.0 - pa2_v20[i]))); pmp.append(hpnv)
        tl_v = espn_client.safe_float(r.get("total_line"))
        onv, _ = project.devig_two_way(project.american_to_implied_prob(espn_client.parse_american_odds(r.get("over_odds"))), project.american_to_implied_prob(espn_client.parse_american_odds(r.get("under_odds"))))
        if tl_v is not None and tl_v in (5.5, 6.5) and onv is not None:
            yt.append(1 if (hs + as_) > tl_v else 0); prt.append(float(p55_v20[i] if tl_v == 5.5 else p65_v20[i])); pmt.append(onv)

    lines.extend(["", "## 3. `v20` vs. DraftKings Closing Odds (Modern Holdout)", "", "| Market | n | v20 Raw LL | DK No-Vig LL | Optimal `w*` | Blended LL |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
    for lbl, yy, pr, pm in (("Moneyline", ym, prm, pmm), ("Puck Line ±1.5", yp, prp, pmp), ("Totals (OT Grid)", yt, prt, pmt)):
        bw, bll, rll, mll = _optimal_w_mkt(np.array(yy, dtype=float), np.array(pr), np.array(pm))
        lines.append(f"| {lbl} | {len(yy)} | `{rll}` | `{mll}` | **`{bw}`** | `{bll}` |")

    pl_tot_85 = _sim_market_generic(te_df, ph2_v20, pa2_v20, p55_v20, p65_v20, 0.85, 0.90)
    lines.extend(["", f"**`v20` High-Shrink Check (PL `w=0.85`, OT-Grid Tot `w=0.90`):** PL `{pl_tot_85['pl'][0]}-{pl_tot_85['pl'][1]} ({pl_tot_85['pl'][2]:+.2f}u)` · Totals `{pl_tot_85['tot'][0]}-{pl_tot_85['tot'][1]} ({pl_tot_85['tot'][2]:+.2f}u)`", ""])

    # 4. ML Deep-Dive: Execution Fee Modes & Price Bands (Modern Holdout)
    lines.extend(["## 4. Moneyline Deep-Dive (`w_ml = 0.55`, Modern Holdout n=1,412)", "", "| Execution Mode | Bets | W–L | Net Units | ROI% | z-score |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
    for fm, lbl in (("maker0", "PMUS Maker ($0)"), ("kal_mk", "Kalshi ML Maker (0.0175)"), ("dk", "DraftKings Close"), ("kal_tk", "Kalshi Taker (0.07)"), ("pmus_tk", "PMUS Taker (0.11)")):
        s = _sim_ml_slice(te_df, pml_v20, 0.55, fee_mode=fm)
        lines.append(f"| {lbl} | {s['n']} | {s['w']}-{s['l']} | `{s['pnl']:+.2f}u` | `{s['roi']:+.1f}%` | `{s['z']:+.2f}σ` |")

    lines.extend(["", "**ML Breakdown by Price Band (`w_ml = 0.55`, DK Close):**", "| Price Band | Bets | W–L | Net Units | ROI% | z-score |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
    for pb, lbl in (("dog", "Dogs (+100+)"), ("coin", "Pick'em (-130..-100)"), ("sfav", "Small Fav (-175..-131)"), ("bfav", "Big Fav (<-176)")):
        s = _sim_ml_slice(te_df, pml_v20, 0.55, fee_mode="dk", price_band=pb)
        lines.append(f"| {lbl} | {s['n']} | {s['w']}-{s['l']} | `{s['pnl']:+.2f}u` | `{s['roi']:+.1f}%` | `{s['z']:+.2f}σ` |")

    # 5. Multi-Season ML Replication Across ALL Real Odds (2024 + 2026 + 2027)
    print("[audit] Running 3-season ML replication across 2024-2027...")
    rh_a, ra_a, pl_a = _run_oof_preds(post, unpen_home=True, n_splits=8)
    ok_a = (~np.isnan(rh_a)) & (~np.isnan(ra_a)) & (~np.isnan(pl_a))
    sub_a = post.loc[ok_a].reset_index(drop=True)
    rh_a, ra_a, pl_a = rh_a[ok_a], ra_a[ok_a], pl_a[ok_a]
    yw_a = pd.to_numeric(sub_a["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    yo_a = pd.to_numeric(sub_a["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hs_a = pd.to_numeric(sub_a["home_score"], errors="coerce").to_numpy(dtype=float)
    as_a = pd.to_numeric(sub_a["away_score"], errors="coerce").to_numpy(dtype=float)

    pml_a = np.full(len(sub_a), np.nan)
    for start in range(450, len(sub_a), 150):
        end = min(start + 150, len(sub_a))
        cc = _fit_side_cal(rh_a[:start], ra_a[:start], pl_a[:start], yw_a[:start], yo_a[:start], hs_a[:start], as_a[:start], cal_decay=350.0)
        pml_a[start:end], _, _, _, _ = _apply_side_cal(rh_a[start:end], ra_a[start:end], pl_a[start:end], cc)

    lines.extend(["", "## 5. Multi-Season ML Replication (`2024`, `2026`, `2027` Real Closing Odds)", "", "| Season | Odds Games | Raw LL | DK No-Vig LL | `w*` | Blend LL | DK Bets (`w=0.55`) | Net Units | ROI% | z-score |", "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
    comb_idx = []
    for szn in (2024, 2026, 2027):
        smask = (pd.to_numeric(sub_a["season"]) == szn) & (~np.isnan(pml_a))
        if smask.sum() < 50:
            continue
        sdf = sub_a.loc[smask].reset_index(drop=True)
        spml = pml_a[smask]
        yy, pr, pm = [], [], []
        for i, (_, r) in enumerate(sdf.iterrows()):
            hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
            hnv, _ = project.devig_two_way(project.american_to_implied_prob(espn_client.parse_american_odds(r.get("home_ml"))), project.american_to_implied_prob(espn_client.parse_american_odds(r.get("away_ml"))))
            if hs is not None and as_ is not None and hs != as_ and hnv is not None:
                yy.append(1 if hs > as_ else 0); pr.append(float(spml[i])); pm.append(hnv)
        if len(yy) < 50:
            continue
        bw, bll, rll, mll = _optimal_w_mkt(np.array(yy, dtype=float), np.array(pr), np.array(pm))
        sl = _sim_ml_slice(sdf, spml, 0.55, fee_mode="dk")
        lines.append(f"| {szn} | {len(yy)} | `{rll}` | `{mll}` | `{bw}` | `{bll}` | {sl['w']}-{sl['l']} | `{sl['pnl']:+.2f}u` | `{sl['roi']:+.1f}%` | `{sl['z']:+.2f}σ` |")
        comb_idx.extend(sub_a.index[smask].tolist())

    if comb_idx:
        cdf = sub_a.loc[comb_idx].reset_index(drop=True)
        cpml = pml_a[comb_idx]
        yy, pr, pm = [], [], []
        for i, (_, r) in enumerate(cdf.iterrows()):
            hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
            hnv, _ = project.devig_two_way(project.american_to_implied_prob(espn_client.parse_american_odds(r.get("home_ml"))), project.american_to_implied_prob(espn_client.parse_american_odds(r.get("away_ml"))))
            if hs is not None and as_ is not None and hs != as_ and hnv is not None:
                yy.append(1 if hs > as_ else 0); pr.append(float(cpml[i])); pm.append(hnv)
        bw, bll, rll, mll = _optimal_w_mkt(np.array(yy, dtype=float), np.array(pr), np.array(pm))
        sl = _sim_ml_slice(cdf, cpml, 0.55, fee_mode="dk")
        sl_mk = _sim_ml_slice(cdf, cpml, 0.55, fee_mode="maker0")
        lines.append(f"| **ALL** | **{len(yy)}** | `{rll}` | `{mll}` | **`{bw}`** | **`{bll}`** | **{sl['w']}-{sl['l']}** | **`{sl['pnl']:+.2f}u`** | **`{sl['roi']:+.1f}%`** | **`{sl['z']:+.2f}σ`** |")
        lines.extend(["", f"**3-Season Combined ML at Maker `$0` (`w=0.55`):** `{sl_mk['w']}-{sl_mk['l']}` · **`{sl_mk['pnl']:+.2f}u`** (**`{sl_mk['roi']:+.1f}%` ROI**, **`{sl_mk['z']:+.2f}σ`**)"])

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[audit] Round-2 report written to {OUT_PATH}.")


if __name__ == "__main__":
    main()
```


================================================================================
FILE: probe_props.py
================================================================================

```python
from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import config
import espn_client
import exchanges

OUT_PATH = config.REPORTS_DIR / "PROP_LIQUIDITY_PROBE.md"
ET_ZONE = ZoneInfo(config.TZ_ET)

_HEADERS = {
    "User-Agent": "NHLQuantDesk/1.0 (+https://github.com)",
    "Accept": "application/json",
}
_KAL_BASE = config.KALSHI_API_BASE

_FALLBACK_NHL_SERIES = [
    "KXNHLGAME", "KXNHLSPREAD", "KXNHLTOTAL",
    "KXNHLSAVE", "KXNHLSAVES", "KXNHLPTS", "KXNHLPOINTS",
    "KXNHLGOAL", "KXNHLGOALS", "KXNHLANYTIME", "KXNHL1GOAL",
    "KXNHLAST", "KXNHLASSISTS", "KXNHLSOG", "KXNHLSHOTS",
    "KXNHLOT", "KXNHL3WAY", "KXNHLF10G", "KXNHL1P", "KXNHL1PTOTAL",
    "KXNHLTEAMTOTAL", "KXNHLTT", "KXNHLPP",
]

_PMUS_TARGET_TYPES = (
    "hockey_game_overtime",
    "hockey_team_regulation_winner",
    "hockey_team_total_goals",
    "hockey_team_saves",
    "hockey_player_points",
    "hockey_player_assists",
    "hockey_player_goals",
)


def _get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    try:
        r = requests.get(url, params=params, headers=_HEADERS, timeout=config.REQUEST_TIMEOUT)
        if r.status_code != 200:
            return None
        d = r.json()
        return d if isinstance(d, dict) else None
    except Exception:
        return None


def _discover_nhl_series() -> List[Dict[str, str]]:
    found: Dict[str, Dict[str, str]] = {}
    for cat in ("Sports", None):
        cursor = ""
        for _ in range(10):
            params: Dict[str, Any] = {"limit": 500}
            if cat:
                params["category"] = cat
            if cursor:
                params["cursor"] = cursor
            payload = _get_json(f"{_KAL_BASE}/series", params=params)
            if not payload:
                break
            batch = payload.get("series") or payload.get("data") or []
            if not isinstance(batch, list) or not batch:
                break
            for s in batch:
                if not isinstance(s, dict):
                    continue
                tk = str(s.get("ticker") or "").upper()
                title = str(s.get("title") or "")
                if "NHL" in tk or "HOCKEY" in tk or "NHL" in title.upper():
                    found[tk] = {"ticker": tk, "title": title, "freq": str(s.get("frequency") or "")}
            cursor = str(payload.get("cursor") or "")
            if not cursor:
                break
        if found:
            break

    for tk in _FALLBACK_NHL_SERIES:
        found.setdefault(tk, {"ticker": tk, "title": "", "freq": ""})
    return sorted(found.values(), key=lambda x: x["ticker"])


def _fetch_open_events(series_ticker: str) -> List[Dict[str, Any]]:
    events: List[Dict[str, Any]] = []
    cursor = ""
    for _ in range(4):
        params: Dict[str, Any] = {
            "series_ticker": series_ticker,
            "status": "open",
            "with_nested_markets": "true",
            "limit": 200,
        }
        if cursor:
            params["cursor"] = cursor
        payload = _get_json(f"{_KAL_BASE}/events", params=params)
        if not payload:
            break
        batch = payload.get("events") or []
        if not isinstance(batch, list) or not batch:
            break
        events.extend(x for x in batch if isinstance(x, dict))
        cursor = str(payload.get("cursor") or "")
        if not cursor:
            break
    return events


def _px(val: Any) -> Optional[float]:
    f = espn_client.safe_float(val)
    return float(f) if (f is not None and 0.0 < f < 1.0) else None


def _fp(val: Any) -> float:
    f = espn_client.safe_float(val)
    return float(f) if (f is not None and f >= 0.0) else 0.0


def _analyze_kalshi_series(series_meta: Dict[str, str]) -> Optional[Dict[str, Any]]:
    tk = series_meta["ticker"]
    events = _fetch_open_events(tk)
    if not events:
        return None

    markets_rows: List[Dict[str, Any]] = []
    fee_types = set()
    for ev in events:
        ev_title = str(ev.get("title") or "")
        ev_tk = str(ev.get("event_ticker") or "")
        for mk in ev.get("markets") or []:
            if not isinstance(mk, dict):
                continue
            if str(mk.get("status") or "active").lower() not in ("active", "open", "initialized", ""):
                continue
            yb = _px(mk.get("yes_bid_dollars"))
            ya = _px(mk.get("yes_ask_dollars"))
            nb = _px(mk.get("no_bid_dollars"))
            na = _px(mk.get("no_ask_dollars"))
            if yb is None and na is not None:
                yb = round(1.0 - na, 4)
            if ya is None and nb is not None:
                ya = round(1.0 - nb, 4)

            sp_c = round((ya - yb) * 100.0, 1) if (yb is not None and ya is not None and ya >= yb) else None
            markets_rows.append({
                "ticker": str(mk.get("ticker") or ""),
                "label": str(mk.get("yes_sub_title") or mk.get("title") or "").strip(),
                "strike": str(mk.get("floor_strike") or ""),
                "yb": yb,
                "ya": ya,
                "spread_c": sp_c,
                "bid_sz": _fp(mk.get("yes_bid_size_fp")),
                "ask_sz": _fp(mk.get("yes_ask_size_fp")),
                "vol24": _fp(mk.get("volume_24h_fp")),
                "oi": _fp(mk.get("open_interest_fp")),
                "ev_title": ev_title,
                "event": ev_tk,
            })
            fee_types.add(str(mk.get("fee_type") or "?"))

    if not markets_rows:
        return None

    df = pd.DataFrame(markets_rows)
    quoted = df[pd.to_numeric(df["spread_c"], errors="coerce").notna()].copy()
    tight_4 = int((quoted["spread_c"] <= 4.0).sum()) if not quoted.empty else 0
    tight_6 = int((quoted["spread_c"] <= 6.0).sum()) if not quoted.empty else 0
    med_sp = round(float(quoted["spread_c"].median()), 1) if not quoted.empty else None
    p25_sp = round(float(quoted["spread_c"].quantile(0.25)), 1) if not quoted.empty else None
    med_sz = round(float(np.minimum(quoted["bid_sz"], quoted["ask_sz"]).median()), 0) if not quoted.empty else 0.0
    top_samples = df.sort_values(by=["vol24", "oi", "spread_c"], ascending=[False, False, True], na_position="last").head(6).to_dict("records")

    return {
        "ticker": tk,
        "title": series_meta["title"] or (events[0].get("title") or ""),
        "n_events": len(events),
        "n_markets": len(df),
        "n_quoted": len(quoted),
        "tight_4": tight_4,
        "tight_6": tight_6,
        "med_spread_c": med_sp,
        "p25_spread_c": p25_sp,
        "med_top_sz": int(med_sz),
        "vol24_sum": int(round(df["vol24"].sum())),
        "oi_sum": int(round(df["oi"].sum())),
        "fee_types": ", ".join(sorted(fee_types)),
        "samples": top_samples,
    }


def _pmus_bbo_detail(slug: str) -> Optional[Dict[str, float]]:
    time.sleep(0.06)
    d = _get_json(f"{config.PMUS_API_BASE}/v1/markets/{slug}/bbo")
    if not d:
        return None
    md = d.get("marketData") if isinstance(d.get("marketData"), dict) else d
    yb = exchanges._valid_px(md.get("bestBid"))
    ya = exchanges._valid_px(md.get("bestAsk"))
    book = exchanges._normalize_book_pair(yb, ya, None, None)
    if not book:
        return None
    bsz = _fp(md.get("bestBidSize") or md.get("bidSize") or (md.get("bestBid", {}).get("size") if isinstance(md.get("bestBid"), dict) else 0))
    asz = _fp(md.get("bestAskSize") or md.get("askSize") or (md.get("bestAsk", {}).get("size") if isinstance(md.get("bestAsk"), dict) else 0))
    return {**book, "bid_sz": bsz, "ask_sz": asz}


def _probe_pmus_props_bbo(today_et: str) -> List[str]:
    listing = _get_json(f"{config.PMUS_API_BASE}/v2/leagues/nhl/events", params={"limit": 100, "active": "true", "closed": "false"})
    if not listing:
        return ["*PMUS `/v2/leagues/nhl/events` returned empty.*"]
    raw_evs = listing.get("events") or listing.get("data") or []
    evs = []
    for e in raw_evs:
        if not isinstance(e, dict):
            continue
        d_et, away, home, slug = exchanges._pmus_parse_event_key(e)
        if slug and d_et >= today_et:
            evs.append((d_et, away, home, slug))
    evs.sort()
    sample_evs = evs[:3]
    if not sample_evs:
        return [f"*No upcoming PMUS events found (raw={len(raw_evs)}).*"]

    to_fetch: List[Tuple[str, str, str, float]] = []
    for _, _, _, ev_sl in sample_evs:
        time.sleep(0.06)
        ev_d = _get_json(f"{config.PMUS_API_BASE}/v1/events/slug/{ev_sl}", params={"groups": "true"})
        if not ev_d:
            continue
        per_type_count: Dict[str, int] = {}
        for mk in exchanges._pmus_collect_markets(ev_d):
            if mk.get("closed") is True or mk.get("active") is False:
                continue
            smt = str(mk.get("sportsMarketType") or mk.get("sportsMarketTypeV2") or mk.get("marketType") or "").lower()
            if smt not in _PMUS_TARGET_TYPES:
                continue
            if per_type_count.get(smt, 0) >= 6:
                continue
            sl = str(mk.get("slug") or "")
            if not sl:
                continue
            per_type_count[smt] = per_type_count.get(smt, 0) + 1
            q = str(mk.get("question") or mk.get("title") or sl)[:58]
            fc = exchanges._pmus_fee_coef(mk)
            to_fetch.append((smt, sl, q, fc))

    if not to_fetch:
        return [f"*Sampled {len(sample_evs)} PMUS events, 0 target prop markets found.*"]

    bbo_map: Dict[str, Dict[str, float]] = {}
    with ThreadPoolExecutor(max_workers=3) as ex:
        futs = {ex.submit(_pmus_bbo_detail, item[1]): item[1] for item in to_fetch}
        for fut in as_completed(futs):
            sl = futs[fut]
            try:
                res = fut.result()
                if res:
                    bbo_map[sl] = res
            except Exception:
                continue

    by_type: Dict[str, List[Dict[str, Any]]] = {}
    for smt, sl, q, fc in to_fetch:
        bk = bbo_map.get(sl)
        row = {
            "slug": sl, "q": q, "fee_coef": fc,
            "yb": bk["yes_bid"] if bk else None,
            "ya": bk["yes_ask"] if bk else None,
            "sp_c": round(bk["spread"] * 100.0, 1) if bk else None,
            "bsz": int(bk["bid_sz"]) if bk else 0,
            "asz": int(bk["ask_sz"]) if bk else 0,
        }
        by_type.setdefault(smt, []).append(row)

    lines = [
        f"Sampled **{len(sample_evs)}** upcoming PMUS NHL games (`{', '.join(s[3] for s in sample_evs)}`):",
        "",
        "| Prop Type (`sportsMarketType`) | Checked | Quoted | ≤4¢ | ≤6¢ | Med Spread | Taker Coef |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for smt in _PMUS_TARGET_TYPES:
        rows = by_type.get(smt, [])
        if not rows:
            continue
        q_rows = [r for r in rows if r["sp_c"] is not None]
        t4 = sum(1 for r in q_rows if r["sp_c"] <= 4.0)
        t6 = sum(1 for r in q_rows if r["sp_c"] <= 6.0)
        msp = f"{np.median([r['sp_c'] for r in q_rows]):.1f}¢" if q_rows else "—"
        fc_s = f"{rows[0]['fee_coef']:.2f}"
        lines.append(f"| `{smt}` | {len(rows)} | {len(q_rows)} | **{t4}** | {t6} | {msp} | `{fc_s}` |")

    lines.extend(["", "### Sample Live PMUS Prop Order Books", "", "| Type | Sample Question | Bid / Ask | Spread |", "| :--- | :--- | :---: | :---: |"])
    for smt in _PMUS_TARGET_TYPES:
        q_rows = sorted([r for r in by_type.get(smt, []) if r["sp_c"] is not None], key=lambda x: x["sp_c"])
        for r in q_rows[:3]:
            yb_s = f"{int(round(r['yb'] * 100))}¢" if r["yb"] is not None else "—"
            ya_s = f"{int(round(r['ya'] * 100))}¢" if r["ya"] is not None else "—"
            lines.append(f"| `{smt.replace('hockey_', '')}` | {r['q']} | `{yb_s}/{ya_s}` | {r['sp_c']:.1f}¢ |")
    return lines


def main() -> None:
    config.ensure_directories()
    now_utc = datetime.now(timezone.utc).isoformat()[:19]
    now_et_dt = datetime.now(ET_ZONE)
    now_et = now_et_dt.strftime("%Y-%m-%d %H:%M ET")
    today_et = now_et_dt.strftime("%Y-%m-%d")
    print(f"[probe] Scanning Kalshi + Polymarket US NHL props ({now_et})...")

    series_list = _discover_nhl_series()
    results = [res for sm in series_list if (res := _analyze_kalshi_series(sm))]
    results.sort(key=lambda x: (x["vol24_sum"], x["tight_6"], x["n_markets"]), reverse=True)

    lines = [
        "# 🔎 NHL Props Liquidity & Spread Probe (Kalshi + PMUS)",
        "",
        f"**Run Time:** `{now_et}` (`{now_utc}Z`) | **Active Kalshi NHL Series:** `{len(results)}` (scanned `{len(series_list)}`)",
        "",
        "## 1. Kalshi Active NHL Series Summary",
        "",
        "| Series | Title | Events | Mkts | Quoted | ≤4¢ | ≤6¢ | Med Spread (p25) | Med Top Sz | 24h Vol | OI |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        sp_s = f"{r['med_spread_c']}¢ ({r['p25_spread_c']}¢)" if r["med_spread_c"] is not None else "—"
        lines.append(
            f"| `{r['ticker']}` | {str(r['title'])[:28]} | {r['n_events']} | {r['n_markets']} | {r['n_quoted']} | "
            f"**{r['tight_4']}** | {r['tight_6']} | {sp_s} | {r['med_top_sz']} | {r['vol24_sum']:,} | {r['oi_sum']:,} |"
        )

    prop_results = [r for r in results if r["ticker"] not in ("KXNHLGAME", "KXNHLSPREAD", "KXNHLTOTAL")]
    if prop_results:
        lines.extend(["", "## 2. Kalshi Sample Prop Contracts", ""])
        for r in prop_results:
            lines.extend([
                f"### `{r['ticker']}` — {r['title']}",
                "",
                "| Ticker | Label (Strike) | Bid / Ask | Spread | Depth (B/A) | 24h Vol | OI |",
                "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
            ])
            for s in r["samples"]:
                yb_f = espn_client.safe_float(s.get("yb"))
                ya_f = espn_client.safe_float(s.get("ya"))
                sp_f = espn_client.safe_float(s.get("spread_c"))
                bsz = int(espn_client.safe_float(s.get("bid_sz")) or 0)
                asz = int(espn_client.safe_float(s.get("ask_sz")) or 0)
                v24 = int(espn_client.safe_float(s.get("vol24")) or 0)
                oiv = int(espn_client.safe_float(s.get("oi")) or 0)
                yb_s = f"{int(round(yb_f * 100))}¢" if yb_f is not None else "—"
                ya_s = f"{int(round(ya_f * 100))}¢" if ya_f is not None else "—"
                sp_s = f"{sp_f:.1f}¢" if sp_f is not None else "—"
                stk_raw = str(s.get("strike") or "")
                stk = f" ({stk_raw})" if stk_raw and stk_raw not in ("None", "nan", "") else ""
                lines.append(f"| `{s['ticker']}` | {str(s.get('label') or '')[:36]}{stk} | `{yb_s}/{ya_s}` | {sp_s} | `{bsz}/{asz}` | {v24:,} | {oiv:,} |")
            lines.append("")

    lines.extend(["## 3. Polymarket US Live Prop Spreads & BBO Depth", ""])
    lines.extend(_probe_pmus_props_bbo(today_et))

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[probe] Saved liquidity report to {OUT_PATH}.")


if __name__ == "__main__":
    main()
```


================================================================================
FILE: props_desk.py
================================================================================

```python
from __future__ import annotations

import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import espn_client
import exchanges
import features
import goalies
import injuries
import model
import project

ET_ZONE = ZoneInfo(config.TZ_ET)
CT_ZONE = ZoneInfo(config.TZ_CT)

PROPS_MD = config.REPORTS_DIR / "PROPS.md"
PROPS_LOG_CSV = config.DATA_DIR / "props_log.csv"

# Real-money-grade prop risk & edge parameters
W_MKT_SKATER = 0.60         # 60% PMUS midpoint / 40% Quant skater model
W_MKT_OT = 0.50             # 50% PMUS midpoint / 50% v20 p_reg_tie
W_MKT_TEAM_TOT = 0.70       # 70% PMUS midpoint / 30% v20 OT-adjusted team PMF
MIN_EV_MAKER = 0.035        # >= +3.5% $0-fee Maker EV at bid
MIN_EDGE_VS_MID = 0.020     # >= +2.0pp real disagreement vs MID
MAX_SPREAD_SKATER = 0.04
MAX_SPREAD_TT = 0.04
MAX_SPREAD_OT = 0.06
MIN_ENTRY_PX = 0.12         # Avoid <12c lottery-tick & hidden-scratch noise
MIN_PRIOR_GP = 8
MAX_TEAM_GAMES_MISSED = 1   # Skip AHL/inactive players
MIN_SKATER_MKT_MID = 0.10
MAX_SKATER_PROB_GAP = 0.12
NAIVE_UNPEN_SCALE = 5.0
PRE_TIP_LOCK_MINUTES = 2

PROP_KELLY_FRAC = 0.10
PROP_MIN_U = 0.15
PROP_MAX_U = 0.75
PROP_MAX_TICKETS = 10       # Strict top-10 daily card so heat never exceeds 2.50u
PROP_DAY_CAP_U = 2.50
PROP_READY_N = 150

_FEAT_COLS_NH = [
    "log_team_gf_mult", "log_toi_10g", "toi_trend",
    "log_pp_10g", "pp_trend", "log_sog_10g", "sh_pct_eb",
    "opp_xga", "opp_ga", "team_pp", "opp_pk",
    "is_home", "team_b2b", "opp_b2b", "pos_is_d",
]

_STR_LOG_COLS = (
    "game_id", "game_date_et", "away_team", "home_team", "market_type",
    "entity", "side", "slug", "logged_utc", "close_utc", "final_state", "result",
)
_NUM_LOG_COLS = (
    "line", "model_raw_prob", "mkt_mid", "shrunk_prob", "edge_vs_mid",
    "bid_px", "ask_px", "entry_px", "entry_mid", "max_px", "stake_u",
    "ev_maker", "ev_taker", "close_mid", "clv_prob", "actual_val", "pnl_u", "pnl_1u",
)
PROPS_LOG_COLS = [
    "game_id", "game_date_et", "away_team", "home_team", "market_type",
    "entity", "line", "side", "slug", "logged_utc",
    "model_raw_prob", "mkt_mid", "shrunk_prob", "edge_vs_mid",
    "bid_px", "ask_px", "entry_px", "entry_mid", "max_px", "stake_u",
    "ev_maker", "ev_taker", "close_mid", "close_utc", "clv_prob",
    "final_state", "actual_val", "result", "pnl_u", "pnl_1u",
]


def _parse_utc(ts_val: Any) -> Optional[datetime]:
    s = espn_client.clean_str(ts_val)
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _coerce_log_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in PROPS_LOG_COLS:
        if c not in out.columns:
            out[c] = pd.NA
    out = out[PROPS_LOG_COLS].copy()
    for c in _STR_LOG_COLS:
        out[c] = out[c].astype(object)
    for c in _NUM_LOG_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out


def _norm_name(s: Any) -> str:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.sub(r"[^a-zA-Z\s]", " ", txt).lower().split())


def _get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    return exchanges._http_get_json(url, params=params, tag="")


def _fetch_live_slate_guard(today_et: str, games_df: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, datetime]]:
    """
    Build real-time game_state and commence_time_utc from live ESPN scoreboard
    (falling back to games_df) so stale CSVs never allow post-tip entries or CLV.
    """
    state_by_gid: Dict[str, str] = {}
    commence_by_gid: Dict[str, datetime] = {}

    if games_df is not None and not games_df.empty:
        for _, r in games_df.iterrows():
            gid = espn_client.clean_str(r.get("game_id"))
            if not gid:
                continue
            state_by_gid[gid] = espn_client.clean_str(r.get("game_state") or "pre").lower()
            dt_u = _parse_utc(r.get("commence_time_utc"))
            if dt_u is not None:
                commence_by_gid[gid] = dt_u

    sb = espn_client.fetch_scoreboard_date(today_et.replace("-", ""))
    if sb and isinstance(sb.get("events"), list):
        for ev in sb["events"]:
            parsed = espn_client.parse_scoreboard_event(ev)
            if not parsed or not parsed.get("game_id"):
                continue
            gid = str(parsed["game_id"])
            state_by_gid[gid] = str(parsed.get("game_state") or "pre").lower()
            dt_u = _parse_utc(parsed.get("commence_time_utc"))
            if dt_u is not None:
                commence_by_gid[gid] = dt_u

    return state_by_gid, commence_by_gid


def _is_strictly_pre_tip(
    gid: str,
    now_utc: datetime,
    state_by_gid: Dict[str, str],
    commence_by_gid: Dict[str, datetime],
) -> bool:
    if state_by_gid.get(gid, "pre") != "pre":
        return False
    c_dt = commence_by_gid.get(gid)
    if c_dt is None:
        return False
    return c_dt > (now_utc + timedelta(minutes=PRE_TIP_LOCK_MINUTES))


def _predict_skater_bundle(bundle: Dict[str, Any], X_df: pd.DataFrame, logit_naive: np.ndarray) -> np.ndarray:
    Xn = bundle["scaler"].transform(X_df[_FEAT_COLS_NH].astype(float))
    Xa = np.column_stack([Xn, logit_naive * NAIVE_UNPEN_SCALE])
    return np.clip(bundle["clf"].predict_proba(Xa)[:, 1], 0.01, 0.99)


def _prop_kelly_u(p_win: float, entry_px: float) -> float:
    if entry_px <= 0.01 or entry_px >= 0.99:
        return 0.0
    b = (1.0 - entry_px) / entry_px
    f_full = (p_win * b - (1.0 - p_win)) / b
    if f_full <= 0.0:
        return 0.0
    clamped = float(np.clip(100.0 * PROP_KELLY_FRAC * f_full, PROP_MIN_U, PROP_MAX_U))
    return float(np.clip(round(round(clamped / 0.05) * 0.05, 2), PROP_MIN_U, PROP_MAX_U))


def _fit_skater_models(feat_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    if not config.PLAYER_LOGS_CSV.exists():
        return {}, {}
    pl = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str})
    pl = pl[pd.to_numeric(pl["is_goalie"], errors="coerce").fillna(0) == 0].copy()
    for c in ("toi_min", "pp_toi_min", "goals", "assists", "points", "sog"):
        pl[c] = pd.to_numeric(pl[c], errors="coerce").fillna(0.0)
    pl = pl[pl["toi_min"] > 0.5].copy()
    pl["pos_is_d"] = (pl["position"].astype(str).str.upper() == "D").astype(float)
    pl["is_home"] = (pl["home_away"].astype(str).str.lower() == "home").astype(float)
    pl["game_date_et"] = pl["game_date_et"].astype(str)
    pl["team_norm"] = pl["team"].apply(lambda x: config.normalize_team(abbr=x))
    pl["name_norm"] = pl["player_name"].apply(_norm_name)
    pl = pl.sort_values(["athlete_id", "game_date_et", "game_id"]).reset_index(drop=True)

    team_recent_dts: Dict[str, List[str]] = {}
    tg = pl[["team_norm", "game_id", "game_date_et"]].drop_duplicates(subset=["team_norm", "game_id"])
    for tm, grp in tg.groupby("team_norm"):
        team_recent_dts[str(tm)] = sorted(grp["game_date_et"].astype(str).tolist())

    g = pl.groupby("athlete_id", sort=False)
    pl["gp_prior"] = g.cumcount()
    pl["g_pri"] = np.where(pl["pos_is_d"] > 0.5, 0.08, 0.22)
    pl["a_pri"] = np.where(pl["pos_is_d"] > 0.5, 0.22, 0.30)
    pl["p_pri"] = np.where(pl["pos_is_d"] > 0.5, 0.30, 0.52)

    for col, sh, k_eb, pri_c in (("goals", "g", 16.0, "g_pri"), ("assists", "a", 12.0, "a_pri"), ("points", "p", 10.0, "p_pri")):
        scum = g[col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        eb = (k_eb * pl[pri_c] + scum) / (k_eb + pl["gp_prior"])
        ewm = g[col].transform(lambda s: s.shift(1).ewm(halflife=18.0, min_periods=1).mean()).fillna(pl[pri_c])
        we = (pl["gp_prior"] / (pl["gp_prior"] + k_eb)).clip(0.0, 0.75)
        pl[f"{sh}_rate"] = (1.0 - we) * eb + we * ewm
        pl[f"y_{sh}_1p"] = (pl[col] >= 1.0).astype(int)

    pl["sog_eb"] = (10.0 * 1.5 + g["sog"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())) / (10.0 + pl["gp_prior"])
    pl["sog_10g"] = g["sog"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(pl["sog_eb"])
    pl["toi_szn"] = g["toi_min"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean()).fillna(14.0)
    pl["toi_10g"] = g["toi_min"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(pl["toi_szn"])
    pl["toi_3g"] = g["toi_min"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(pl["toi_10g"])
    pl["toi_trend"] = (pl["toi_3g"] - pl["toi_szn"]).clip(-8.0, 8.0)
    pl["pp_szn"] = g["pp_toi_min"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean()).fillna(0.5)
    pl["pp_10g"] = g["pp_toi_min"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(pl["pp_szn"])
    pl["pp_3g"] = g["pp_toi_min"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(pl["pp_10g"])
    pl["pp_trend"] = (pl["pp_3g"] - pl["pp_szn"]).clip(-4.0, 4.0)
    pl["sh_pct_eb"] = (12.0 + g["goals"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())) / (120.0 + g["sog"].transform(lambda s: s.shift(1).fillna(0.0).cumsum()))

    snaps: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for aid, grp in pl.groupby("athlete_id", sort=False):
        gp = len(grp)
        if gp < MIN_PRIOR_GP:
            continue
        last = grp.iloc[-1]
        team = str(last["team_norm"])
        if not team:
            continue
        last_dt = str(last["game_date_et"])
        if sum(1 for d in team_recent_dts.get(team, []) if d > last_dt) > MAX_TEAM_GAMES_MISSED:
            continue
        pos_d = float(last["pos_is_d"])
        t10, t3, tszn = float(grp["toi_min"].tail(10).mean()), float(grp["toi_min"].tail(3).mean()), float(grp["toi_min"].mean())
        p10, p3, pszn = float(grp["pp_toi_min"].tail(10).mean()), float(grp["pp_toi_min"].tail(3).mean()), float(grp["pp_toi_min"].mean())
        rates: Dict[str, float] = {}
        for col, sh, k_eb, pri_v in (("goals", "g", 16.0, 0.08 if pos_d > 0.5 else 0.22), ("assists", "a", 12.0, 0.22 if pos_d > 0.5 else 0.30), ("points", "p", 10.0, 0.30 if pos_d > 0.5 else 0.52)):
            eb = (k_eb * pri_v + float(grp[col].sum())) / (k_eb + gp)
            ewm = float(grp[col].ewm(halflife=18.0, min_periods=1).mean().iloc[-1])
            we = min(gp / (gp + k_eb), 0.75)
            rates[sh] = (1.0 - we) * eb + we * ewm
        snaps[(team, str(last["name_norm"]))] = {
            "athlete_id": str(aid), "player_name": str(last["player_name"]), "team": team,
            "pos_is_d": pos_d, "gp": gp, "g_rate": rates["g"], "a_rate": rates["a"], "p_rate": rates["p"],
            "toi_10g": t10, "toi_trend": float(np.clip(t3 - tszn, -8.0, 8.0)),
            "pp_10g": p10, "pp_trend": float(np.clip(p3 - pszn, -4.0, 4.0)),
            "sog_10g": float(grp["sog"].tail(10).mean()),
            "sh_pct_eb": (12.0 + float(grp["goals"].sum())) / (120.0 + float(grp["sog"].sum())),
        }

    ctx_cols = [
        "game_id", "h_att_sos_xgf_side", "h_def_sos_xga_side", "h_att_pp_pct_side", "h_def_pk_pct_side",
        "h_att_is_b2b", "h_def_is_b2b", "h_def_sos_ga_side",
        "a_att_sos_xgf_side", "a_def_sos_xga_side", "a_att_pp_pct_side", "a_def_pk_pct_side",
        "a_att_is_b2b", "a_def_is_b2b", "a_def_sos_ga_side",
    ]
    ctx = feat_df[[c for c in ctx_cols if c in feat_df.columns]].drop_duplicates("game_id", keep="last")
    tr = pl[pl["gp_prior"] >= MIN_PRIOR_GP].merge(ctx, on="game_id", how="inner")
    is_h = tr["is_home"] > 0.5
    tr["team_xgf"] = np.where(is_h, tr["h_att_sos_xgf_side"], tr["a_att_sos_xgf_side"])
    tr["opp_xga"] = np.where(is_h, tr["h_def_sos_xga_side"], tr["a_def_sos_xga_side"])
    tr["opp_ga"] = np.where(is_h, tr["h_def_sos_ga_side"], tr["a_def_sos_ga_side"])
    tr["team_pp"] = np.where(is_h, tr["h_att_pp_pct_side"], tr["a_att_pp_pct_side"])
    tr["opp_pk"] = np.where(is_h, tr["h_def_pk_pct_side"], tr["a_def_pk_pct_side"])
    tr["team_b2b"] = np.where(is_h, tr["h_att_is_b2b"], tr["a_att_is_b2b"])
    tr["opp_b2b"] = np.where(is_h, tr["h_def_is_b2b"], tr["a_def_is_b2b"])
    gf_est = (0.5 * (tr["team_xgf"] + tr["opp_xga"]) + np.where(is_h, 0.08, -0.08) - 0.12 * tr["team_b2b"] + 0.08 * tr["opp_b2b"]).clip(1.6, 4.6)
    tr["log_team_gf_mult"] = np.log((gf_est / 3.00).clip(0.60, 1.45))
    tr["log_toi_10g"] = np.log(np.clip(tr["toi_10g"], 1.0, 35.0))
    tr["log_pp_10g"] = np.log(np.clip(tr["pp_10g"] + 0.5, 0.5, 12.0))
    tr["log_sog_10g"] = np.log(np.clip(tr["sog_10g"] + 0.5, 0.5, 10.0))

    scaler = StandardScaler()
    Xn = scaler.fit_transform(tr[_FEAT_COLS_NH].astype(float))
    models_out: Dict[str, Dict[str, Any]] = {}
    for sh, c_val in (("p", 0.05), ("a", 0.05), ("g", 0.03)):
        z_nv = logit(np.clip(1.0 - np.exp(-np.clip(tr[f"{sh}_rate"].to_numpy(dtype=float), 0.01, 3.5)), 0.01, 0.99))
        clf = LogisticRegression(C=c_val, max_iter=500)
        clf.fit(np.column_stack([Xn, z_nv * NAIVE_UNPEN_SCALE]), tr[f"y_{sh}_1p"].to_numpy(dtype=int))
        models_out[sh] = {"scaler": scaler, "clf": clf}
    return models_out, snaps


def _marginal_team_pmfs(lh: float, la: float, tau: float, eps: float) -> Tuple[np.ndarray, np.ndarray, float]:
    k = np.arange(0, 11)
    ph = poisson.pmf(k, lh); ph /= ph.sum()
    pa = poisson.pmf(k, la); pa /= pa.sum()
    g = np.outer(ph, pa)
    margin = k[:, None] - k[None, :]
    p_reg_h = float(g[margin >= 2].sum() + (1.0 - tau) * g[margin == 1].sum())
    p_reg_a = float(g[margin <= -2].sum() + (1.0 - tau) * g[margin == -1].sum())
    ot_h = float(np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_h - p_reg_a), 0.38, 0.62))
    ot_a = 1.0 - ot_h
    p_tie = float(g[margin == 0].sum() + tau * (g[margin == 1].sum() + g[margin == -1].sum()))

    pmf_h, pmf_a = np.zeros(16, dtype=float), np.zeros(16, dtype=float)
    for i in range(11):
        for j in range(11):
            pij = float(g[i, j])
            if i == j:
                pmf_h[i + 1] += ot_h * pij; pmf_a[j] += ot_h * pij
                pmf_h[i] += ot_a * pij; pmf_a[j + 1] += ot_a * pij
            elif i - j == 1:
                pmf_h[i] += (1.0 - eps - tau) * pij; pmf_a[j] += (1.0 - eps - tau) * pij
                pmf_h[i + 1] += eps * pij; pmf_a[j] += eps * pij
                pmf_h[i + 1] += ot_h * tau * pij; pmf_a[j + 1] += ot_h * tau * pij
                pmf_h[i] += ot_a * tau * pij; pmf_a[j + 2] += ot_a * tau * pij
            elif j - i == 1:
                pmf_h[i] += (1.0 - eps - tau) * pij; pmf_a[j] += (1.0 - eps - tau) * pij
                pmf_h[i] += eps * pij; pmf_a[j + 1] += eps * pij
                pmf_h[i + 1] += ot_h * tau * pij; pmf_a[j + 1] += ot_h * tau * pij
                pmf_h[i + 2] += ot_a * tau * pij; pmf_a[j] += ot_a * tau * pij
            else:
                pmf_h[i] += pij; pmf_a[j] += pij
    pmf_h /= max(float(pmf_h.sum()), 1e-12)
    pmf_a /= max(float(pmf_a.sum()), 1e-12)
    return pmf_h, pmf_a, p_tie


def _pmus_fetch_prop_bbo(slug: str) -> Optional[Dict[str, float]]:
    time.sleep(0.05)
    d = _get_json(f"{config.PMUS_API_BASE}/v1/markets/{slug}/bbo")
    if not d:
        return None
    md = d.get("marketData") if isinstance(d.get("marketData"), dict) else d
    return exchanges._normalize_book_pair(exchanges._valid_px(md.get("bestBid")), exchanges._valid_px(md.get("bestAsk")), None, None)


def _match_player_snap(q: str, away: str, home: str, snaps: Dict[Tuple[str, str], Dict[str, Any]], out_names: set) -> Optional[Dict[str, Any]]:
    m = re.match(r"^will\s+(.+?)\s+record\s+at\s+least\s+1\s+(?:point|points|assist|assists|goal|goals)", q.strip().lower())
    if not m:
        return None
    p_norm = _norm_name(m.group(1))
    if not p_norm or p_norm in out_names:
        return None
    for t in (away, home):
        if (t, p_norm) in snaps:
            return snaps[(t, p_norm)]
    return None


def _bayes_shrink(p_mod: float, p_mkt: float, w_mkt: float) -> float:
    return float(np.clip(expit((1.0 - w_mkt) * logit(np.clip(p_mod, 0.005, 0.995)) + w_mkt * logit(np.clip(p_mkt, 0.005, 0.995))), 0.01, 0.99))


def _load_props_log(commence_by_gid: Dict[str, datetime]) -> Tuple[pd.DataFrame, int]:
    if not PROPS_LOG_CSV.exists():
        return _coerce_log_dtypes(pd.DataFrame(columns=PROPS_LOG_COLS)), 0
    try:
        df = _coerce_log_dtypes(pd.read_csv(PROPS_LOG_CSV, dtype={c: str for c in _STR_LOG_COLS}))
        e_px = pd.to_numeric(df["entry_px"], errors="coerce")
        ed_m = pd.to_numeric(df["edge_vs_mid"], errors="coerce")
        valid_row = e_px.notna() & (e_px >= MIN_ENTRY_PX) & ed_m.notna() & (ed_m >= MIN_EDGE_VS_MID)
        df = df[valid_row].reset_index(drop=True)

        # Retroactively purge any post-tip entries (logged_utc >= commence_time_utc)
        keep_mask: List[bool] = []
        purged = 0
        for _, r in df.iterrows():
            gid = espn_client.clean_str(r.get("game_id"))
            c_dt = commence_by_gid.get(gid)
            l_dt = _parse_utc(r.get("logged_utc"))
            if c_dt is not None and l_dt is not None and l_dt >= c_dt:
                keep_mask.append(False)
                purged += 1
            else:
                keep_mask.append(True)
        return df[keep_mask].reset_index(drop=True), purged
    except Exception:
        return _coerce_log_dtypes(pd.DataFrame(columns=PROPS_LOG_COLS)), 0


def _grade_props_log(
    log_df: pd.DataFrame, games_df: pd.DataFrame, commence_by_gid: Dict[str, datetime]
) -> pd.DataFrame:
    if log_df.empty:
        return _coerce_log_dtypes(log_df)
    out = _coerce_log_dtypes(log_df)
    g_idx = {espn_client.clean_str(r["game_id"]): r.to_dict() for _, r in games_df.iterrows()}
    p_idx: Dict[Tuple[str, str], Dict[str, float]] = {}
    if config.PLAYER_LOGS_CSV.exists():
        pl = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str})
        for _, r in pl[pd.to_numeric(pl["is_goalie"], errors="coerce").fillna(0) == 0].iterrows():
            p_idx[(str(r["game_id"]), _norm_name(r["player_name"]))] = {
                "p": float(espn_client.safe_float(r.get("points")) or 0.0),
                "a": float(espn_client.safe_float(r.get("assists")) or 0.0),
                "g": float(espn_client.safe_float(r.get("goals")) or 0.0),
            }

    for idx, r in out.iterrows():
        gid = espn_client.clean_str(r.get("game_id"))
        gr = g_idx.get(gid)
        if not gr or str(gr.get("game_state") or "").lower() != "post":
            continue
        hs, as_ = espn_client.safe_int(gr.get("home_score")), espn_client.safe_int(gr.get("away_score"))
        if hs is None or as_ is None:
            continue
        out.at[idx, "final_state"] = "post"
        mt, side, ent = str(r.get("market_type") or ""), str(r.get("side") or "YES").upper(), str(r.get("entity") or "")
        ln = espn_client.safe_float(r.get("line")) or 0.5
        act_v: Optional[float] = None
        hit: Optional[bool] = None
        if mt == "OT":
            is_ot = float(espn_client.safe_int(gr.get("is_ot_so")) or 0)
            act_v, hit = is_ot, ((is_ot >= 1.0) if side == "YES" else (is_ot < 1.0))
        elif mt == "TT":
            team_g = float(hs if ent == str(gr.get("home_team")) else as_)
            act_v, hit = team_g, ((team_g > ln) if side == "YES" else (team_g < ln))
        elif mt in ("PTS", "AST", "GOAL"):
            st = p_idx.get((gid, _norm_name(ent)))
            if st is None:
                out.at[idx, "result"] = "VOID"
                continue
            k_c = "p" if mt == "PTS" else ("a" if mt == "AST" else "g")
            act_v, hit = st[k_c], ((st[k_c] >= 1.0) if side == "YES" else (st[k_c] < 1.0))
        if hit is None:
            continue
        e_px = espn_client.safe_float(r.get("entry_px")) or 0.5
        st_u = espn_client.safe_float(r.get("stake_u")) or PROP_MIN_U
        pnl_1 = ((1.0 - e_px) / e_px) if hit else -1.0
        out.at[idx, "actual_val"] = float(act_v) if act_v is not None else np.nan
        out.at[idx, "result"] = "W" if hit else "L"
        out.at[idx, "pnl_1u"] = round(float(pnl_1), 4)
        out.at[idx, "pnl_u"] = round(float(st_u * pnl_1), 4)

        # Strictly require logged_utc <= close_utc < commence_time_utc (blocks polluted live CLV)
        e_mid = espn_client.safe_float(r.get("entry_mid"))
        c_mid = espn_client.safe_float(r.get("close_mid"))
        c_dt = commence_by_gid.get(gid)
        l_dt = _parse_utc(r.get("logged_utc"))
        cl_dt = _parse_utc(r.get("close_utc"))
        if (
            e_mid is not None
            and c_mid is not None
            and c_dt is not None
            and l_dt is not None
            and cl_dt is not None
            and l_dt <= cl_dt < c_dt
        ):
            out.at[idx, "clv_prob"] = round(float((c_mid - e_mid) if side == "YES" else (e_mid - c_mid)), 4)
        else:
            out.at[idx, "clv_prob"] = np.nan
    return out


def _apply_prop_heat_cap(picks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not picks:
        return picks
    tot = sum(p["stake_u"] for p in picks)
    if tot <= PROP_DAY_CAP_U + 1e-6:
        return picks
    sc = PROP_DAY_CAP_U / tot
    out = []
    for p in picks:
        pc = dict(p)
        pc["stake_u"] = round(max(0.10, round((p["stake_u"] * sc) / 0.05) * 0.05), 2)
        out.append(pc)
    return out


def main() -> None:
    config.ensure_directories()
    now_utc_dt = datetime.now(timezone.utc)
    now_ct = now_utc_dt.astimezone(CT_ZONE).strftime("%b %d, %Y · %I:%M %p CT").replace(" 0", " ")
    now_utc = now_utc_dt.isoformat()
    today_et = now_utc_dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")

    games_df = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    state_by_gid, commence_by_gid = _fetch_live_slate_guard(today_et, games_df)

    mp_df = features._load_moneypuck_games()
    feat_df = features.build_feature_table(games_df, mp_df=mp_df)
    sk_models, snaps = _fit_skater_models(feat_df)

    slate = feat_df[feat_df["game_date_et"].astype(str) == today_et].copy()
    if not slate.empty:
        pre_mask = slate["game_id"].astype(str).apply(
            lambda gid: _is_strictly_pre_tip(gid, now_utc_dt, state_by_gid, commence_by_gid)
        )
        slate = slate[pre_mask].copy()

    inj_report = injuries.compute_team_injury_report(today_et) if not slate.empty else {}
    out_names = {_norm_name(it["player_name"]) for rep in inj_report.values() for it in rep.get("items", []) if it.get("is_out")}

    proj_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not slate.empty:
        goal_b, _, _, model_ml = model.load_models()
        cal = project.load_calibration_params()
        b2b_eff = model.extract_b2b_def_effect(goal_b, fallback=goalies.AVG_B2B_BACKUP_PENALTY)
        g_map = goalies.resolve_slate_goalies(slate, today_et, inj_report, use_dailyfaceoff=True, model_b2b_def_effect=b2b_eff)
        Xh = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
        Xa = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
        Xhu, Xau = Xh.copy(), Xa.copy(); Xhu["is_home"], Xau["is_home"] = 1.0, 0.0
        rlh, rla = model.predict_goal_model(goal_b, Xhu), model.predict_goal_model(goal_b, Xau)
        plog = model_ml.predict_proba((Xh - Xa)[model.ML_DIFF_COLS].astype(float))[:, 1]
        tau, eps = cal["tau_tie_pull"], cal["eps_empty_net"]
        for i, (_, r) in enumerate(slate.iterrows()):
            h, a = str(r["home_team"]), str(r["away_team"])
            hi, ai = inj_report.get(h, {}), inj_report.get(a, {})
            hg, ag = g_map.get(h, {}), g_map.get(a, {})
            lsum = float(rlh[i]) + float(rla[i])
            cd = cal["margin_intercept"] + cal["margin_slope"] * (float(rlh[i]) - float(rla[i]))
            ch = float(np.clip(0.5 * (lsum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            ca = float(np.clip(0.5 * (lsum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            lhi = float(np.clip(ch - float(hi.get("off_loss", 0)) + float(ai.get("def_loss", 0)) + float(ag.get("goalie_ga_adj", 0)), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            lai = float(np.clip(ca - float(ai.get("off_loss", 0)) + float(hi.get("def_loss", 0)) + float(hg.get("goalie_ga_adj", 0)), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            bg = project.build_poisson_grid(ch, ca, tau_tie=tau, eps_en=eps)
            ag_p = project.build_poisson_grid(lhi, lai, tau_tie=tau, eps_en=eps)
            rb = float(np.clip(cal["w_logit_ml"] * float(plog[i]) + (1.0 - cal["w_logit_ml"]) * bg["home_win_prob"], 0.01, 0.99))
            tp = float(np.clip(expit(cal["temp_a"] + cal["temp_b"] * logit(rb)), 0.02, 0.98))
            bml = float(np.clip(expit(logit(tp) + float(logit(np.clip(ag_p["home_win_prob"], 0.02, 0.98)) - logit(np.clip(bg["home_win_prob"], 0.02, 0.98)))), 0.02, 0.98))
            lh, la, _ = project._solve_coherent_lambdas(lhi, lai, bml, tau=tau, eps=eps)
            pmf_h, pmf_a, p_tie = _marginal_team_pmfs(lh, la, tau, eps)
            proj_map[(a, h)] = {"gid": str(r["game_id"]), "tip": str(r.get("commence_time_ct") or ""), "lh": lh, "la": la, "pmf_h": pmf_h, "pmf_a": pmf_a, "p_tie": p_tie, "row": r}

    raw_picks: List[Dict[str, Any]] = []
    bbo_map: Dict[str, Dict[str, float]] = {}
    filtered_scratches = filtered_spread_illusions = 0
    if proj_map:
        listing = _get_json(f"{config.PMUS_API_BASE}/v2/leagues/nhl/events", params={"limit": 100, "active": "true", "closed": "false"})
        evs = (listing or {}).get("events") or (listing or {}).get("data") or []
        cands: List[Dict[str, Any]] = []
        for ev in evs:
            if not isinstance(ev, dict):
                continue
            d_et, a, h, ev_sl = exchanges._pmus_parse_event_key(ev)
            pm = proj_map.get((a, h)) or proj_map.get((h, a))
            if d_et != today_et or not pm or not ev_sl:
                continue
            if (h, a) in proj_map:
                a, h = h, a
            time.sleep(0.05)
            ed = _get_json(f"{config.PMUS_API_BASE}/v1/events/slug/{ev_sl}", params={"groups": "true"})
            if not ed:
                continue
            for mk in exchanges._pmus_collect_markets(ed):
                if mk.get("closed") is True or mk.get("active") is False:
                    continue
                smt = str(mk.get("sportsMarketType") or mk.get("sportsMarketTypeV2") or "").lower()
                sl = str(mk.get("slug") or "")
                q = str(mk.get("question") or mk.get("title") or "").strip()
                if not sl:
                    continue
                ln = espn_client.safe_float(mk.get("line"))
                if smt == "hockey_game_overtime":
                    cands.append({"mt": "OT", "a": a, "h": h, "ent": f"{a}@{h}", "ln": 0.5, "sl": sl, "p_raw": pm["p_tie"], "w_mkt": W_MKT_OT, "max_sp": MAX_SPREAD_OT, "t_coef": exchanges._pmus_fee_coef(mk)})
                elif smt == "hockey_team_total_goals" and ln in (1.5, 2.5, 3.5):
                    tm = exchanges._match_team_from_text(q, a, h)
                    if tm not in (a, h):
                        continue
                    pmf_t = pm["pmf_h"] if tm == h else pm["pmf_a"]
                    cands.append({"mt": "TT", "a": a, "h": h, "ent": tm, "ln": ln, "sl": sl, "p_raw": float(pmf_t[np.arange(16) > ln].sum()), "w_mkt": W_MKT_TEAM_TOT, "max_sp": MAX_SPREAD_TT, "t_coef": exchanges._pmus_fee_coef(mk)})
                elif smt in ("hockey_player_points", "hockey_player_assists", "hockey_player_goals") and (ln is None or abs(ln - 0.5) < 1e-4 or abs(ln - 1.0) < 1e-4) and ("gte1" in sl.lower() or "at least 1 " in q.lower()):
                    sn = _match_player_snap(q, a, h, snaps, out_names)
                    if not sn:
                        continue
                    sh = "p" if "points" in smt else ("a" if "assists" in smt else "g")
                    mt = "PTS" if sh == "p" else ("AST" if sh == "a" else "GOAL")
                    is_h = 1.0 if sn["team"] == h else 0.0
                    rr = pm["row"]
                    team_lam = pm["lh"] if is_h else pm["la"]
                    x_row = pd.DataFrame([{
                        "log_team_gf_mult": float(np.log(np.clip(team_lam / 3.00, 0.60, 1.45))),
                        "log_toi_10g": float(np.log(np.clip(sn["toi_10g"], 1.0, 35.0))),
                        "toi_trend": sn["toi_trend"],
                        "log_pp_10g": float(np.log(np.clip(sn["pp_10g"] + 0.5, 0.5, 12.0))),
                        "pp_trend": sn["pp_trend"],
                        "log_sog_10g": float(np.log(np.clip(sn["sog_10g"] + 0.5, 0.5, 10.0))),
                        "sh_pct_eb": sn["sh_pct_eb"],
                        "opp_xga": float(rr.get("h_def_sos_xga_side" if is_h else "a_def_sos_xga_side", 3.0)),
                        "opp_ga": float(rr.get("h_def_sos_ga_side" if is_h else "a_def_sos_ga_side", 3.0)),
                        "team_pp": float(rr.get("h_att_pp_pct_side" if is_h else "a_att_pp_pct_side", 0.21)),
                        "opp_pk": float(rr.get("h_def_pk_pct_side" if is_h else "a_def_pk_pct_side", 0.79)),
                        "is_home": is_h,
                        "team_b2b": float(rr.get("h_att_is_b2b" if is_h else "a_att_is_b2b", 0.0)),
                        "opp_b2b": float(rr.get("h_def_is_b2b" if is_h else "a_def_is_b2b", 0.0)),
                        "pos_is_d": sn["pos_is_d"],
                    }])
                    z_nv = np.array([float(logit(np.clip(1.0 - np.exp(-sn[f"{sh}_rate"]), 0.01, 0.99)))])
                    cands.append({"mt": mt, "a": a, "h": h, "ent": sn["player_name"], "ln": 0.5, "sl": sl, "p_raw": float(_predict_skater_bundle(sk_models[sh], x_row, z_nv)[0]), "w_mkt": W_MKT_SKATER, "max_sp": MAX_SPREAD_SKATER, "t_coef": exchanges._pmus_fee_coef(mk)})

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_pmus_fetch_prop_bbo, c["sl"]): c["sl"] for c in cands}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    if res:
                        bbo_map[futs[fut]] = res
                except Exception:
                    continue

        for c in cands:
            bk = bbo_map.get(c["sl"])
            if not bk or bk["spread"] > c["max_sp"]:
                continue
            if c["mt"] in ("PTS", "AST", "GOAL"):
                if not (MIN_SKATER_MKT_MID <= bk["yes_mid"] <= (1.0 - MIN_SKATER_MKT_MID)) or abs(c["p_raw"] - bk["yes_mid"]) > MAX_SKATER_PROB_GAP:
                    filtered_scratches += 1
                    continue

            p_shr = _bayes_shrink(c["p_raw"], bk["yes_mid"], c["w_mkt"])
            best: Optional[Dict[str, Any]] = None
            for side, p_w, bid_s, ask_s, side_mid in (
                ("YES", p_shr, bk["yes_bid"], bk["yes_ask"], bk["yes_mid"]),
                ("NO", 1.0 - p_shr, bk["no_bid"], bk["no_ask"], 1.0 - bk["yes_mid"]),
            ):
                mk_px = exchanges.maker_limit_price(bid_s, ask_s)
                if mk_px < MIN_ENTRY_PX:
                    continue
                edge_vs_mid = p_w - side_mid
                ev_mk, _, _ = exchanges.calc_ev_for_price(p_w, mk_px, 0.0)
                ev_tk, _, _ = exchanges.calc_ev_for_price(p_w, ask_s, c["t_coef"])
                if edge_vs_mid < MIN_EDGE_VS_MID:
                    if ev_mk >= MIN_EV_MAKER:
                        filtered_spread_illusions += 1
                    continue
                if ev_mk >= MIN_EV_MAKER:
                    if best is None or edge_vs_mid > best["edge_vs_mid"] or (abs(edge_vs_mid - best["edge_vs_mid"]) <= 1e-4 and ev_mk > best["ev_mk"]):
                        best = {
                            "game_id": proj_map[(c["a"], c["h"])]["gid"], "game_date_et": today_et,
                            "tip": proj_map[(c["a"], c["h"])]["tip"], "away_team": c["a"], "home_team": c["h"],
                            "market_type": c["mt"], "entity": c["ent"], "line": c["ln"], "side": side, "slug": c["sl"],
                            "model_raw_prob": round(c["p_raw"], 4), "mkt_mid": bk["yes_mid"], "shrunk_prob": round(p_shr, 4),
                            "edge_vs_mid": round(edge_vs_mid, 4), "bid_px": bid_s, "ask_px": ask_s,
                            "entry_px": mk_px, "entry_mid": bk["yes_mid"],
                            "max_px": exchanges.solve_max_buy_price(p_w, 0.0, MIN_EV_MAKER),
                            "stake_u": _prop_kelly_u(p_w, mk_px), "ev_mk": ev_mk, "ev_tk": ev_tk,
                        }
            if best:
                raw_picks.append(best)

    raw_picks.sort(key=lambda x: (x["edge_vs_mid"], x["ev_mk"]), reverse=True)
    seen_ent = set()
    deduped: List[Dict[str, Any]] = []
    for pk in raw_picks:
        ekey = (pk["game_id"], pk["market_type"] if pk["market_type"] in ("OT", "TT") else "SKATER", pk["entity"], pk["line"] if pk["market_type"] == "TT" else 0.0)
        if ekey in seen_ent:
            continue
        seen_ent.add(ekey)
        deduped.append(pk)
    picks = _apply_prop_heat_cap(deduped[:PROP_MAX_TICKETS])

    log_df, purged_post_tip = _load_props_log(commence_by_gid)
    log_map = {(espn_client.clean_str(r["game_id"]), str(r["slug"]), str(r["side"])): r.to_dict() for _, r in log_df.iterrows()}

    # Refresh close_mid ONLY for strictly pre-tip games using fresh wall-clock guard
    now_refresh_dt = datetime.now(timezone.utc)
    now_refresh_iso = now_refresh_dt.isoformat()
    for key, row_d in list(log_map.items()):
        gid = espn_client.clean_str(row_d.get("game_id"))
        if str(row_d.get("final_state") or "pre").lower() == "pre" and _is_strictly_pre_tip(gid, now_refresh_dt, state_by_gid, commence_by_gid):
            bk = bbo_map.get(str(row_d.get("slug") or ""))
            if bk:
                row_d["close_mid"] = bk["yes_mid"]
                row_d["close_utc"] = now_refresh_iso

    for pk in picks:
        key = (pk["game_id"], pk["slug"], pk["side"])
        prev = log_map.get(key)
        row_d = {col: pd.NA for col in PROPS_LOG_COLS}
        if prev:
            row_d.update(prev)
        row_d.update({
            "game_id": pk["game_id"], "game_date_et": today_et, "away_team": pk["away_team"], "home_team": pk["home_team"],
            "market_type": pk["market_type"], "entity": pk["entity"], "line": pk["line"], "side": pk["side"], "slug": pk["slug"],
            "logged_utc": prev["logged_utc"] if (prev and espn_client.clean_str(prev.get("logged_utc"))) else now_utc,
            "model_raw_prob": pk["model_raw_prob"], "mkt_mid": pk["mkt_mid"], "shrunk_prob": pk["shrunk_prob"],
            "edge_vs_mid": pk["edge_vs_mid"], "bid_px": pk["bid_px"], "ask_px": pk["ask_px"],
            "entry_px": prev["entry_px"] if (prev and espn_client.safe_float(prev.get("entry_px")) is not None) else pk["entry_px"],
            "entry_mid": prev["entry_mid"] if (prev and espn_client.safe_float(prev.get("entry_mid")) is not None) else pk["entry_mid"],
            "max_px": pk["max_px"], "stake_u": pk["stake_u"], "ev_maker": round(pk["ev_mk"], 4), "ev_taker": round(pk["ev_tk"], 4),
            "close_mid": pk["mkt_mid"], "close_utc": now_refresh_iso, "final_state": "pre",
        })
        log_map[key] = row_d

    out_log = _coerce_log_dtypes(pd.DataFrame(list(log_map.values())) if log_map else pd.DataFrame(columns=PROPS_LOG_COLS))
    out_log = _grade_props_log(out_log, games_df, commence_by_gid)
    if not out_log.empty:
        out_log = out_log.sort_values(["game_date_et", "market_type", "entity"]).reset_index(drop=True)
    out_log.to_csv(PROPS_LOG_CSV, index=False)

    gr = out_log[out_log["result"].isin(["W", "L"])] if not out_log.empty else pd.DataFrame()
    pw = int((gr["result"] == "W").sum()) if not gr.empty else 0
    pl_n = int((gr["result"] == "L").sum()) if not gr.empty else 0
    ppnl_u = float(pd.to_numeric(gr["pnl_u"], errors="coerce").fillna(0).sum()) if not gr.empty else 0.0
    clvs = pd.to_numeric(gr["clv_prob"], errors="coerce").dropna() if not gr.empty else pd.Series(dtype=float)
    clv_s = f"`{len(clvs)}` · Avg **`{clvs.mean()*100:+.2f}pp`** · Beat **`{(clvs>0).mean()*100:.0f}%`**" if not clvs.empty else "Arming (strict pre-tip `close_utc` verified)"
    tot_u = sum(p["stake_u"] for p in picks)
    g_ic = "🟢" if len(gr) >= PROP_READY_N and not clvs.empty and float(clvs.mean()) > 0.0 else "🟡"

    lines = [
        "# 🎯 NHL Props Desk (Polymarket US · `$0` Maker Fee)",
        "",
        f"**Last Sync:** {now_ct} | **Mode:** `PAPER TRACK` *(separate from `v20`)* | **Gate:** {g_ic} `{len(gr)} / {PROP_READY_N}` graded props",
        f"**Paper P&L:** **`{pw}W–{pl_n}L`** (`{ppnl_u:+.2f}u` · `0.10×` Kelly, `{tot_u:.2f}u / {PROP_DAY_CAP_U:.2f}u` heat) · **CLV:** {clv_s}",
        f"**Shields:** `Edge vs Mid ≥ +{MIN_EDGE_VS_MID*100:.1f}pp` · `Sp ≤ 4¢` (`OT ≤ 6¢`) · `Px ≥ 12¢` · `Top {PROP_MAX_TICKETS}` · *(Dropped: `{filtered_scratches}` scratch, `{filtered_spread_illusions}` spread-only)*",
        "",
        "---",
        "",
        "### Top 10 Actionable Limit Tickets (`$0`-Fee Maker · Chosen-Side Bid/Mid/Ask)",
        "",
    ]
    if not picks:
        lines.append("No open tight-spread props right now — waiting for tomorrow's slate.")
    else:
        lines.extend(["| Type | Pick (`Game`) | Bid/Mid/Ask | Edge vs Mid | Maker EV (Taker) | Size (`Max`) |", "| :---: | :--- | :---: | :---: | :---: | :---: |"])
        for pk in picks:
            ln_s = f" >{pk['line']:g}" if pk["market_type"] == "TT" else (" 1+" if pk["market_type"] in ("PTS", "AST", "GOAL") else "")
            b_c = int(round(pk["bid_px"] * 100))
            m_c = int(round((pk["mkt_mid"] if pk["side"] == "YES" else (1.0 - pk["mkt_mid"])) * 100))
            a_c = int(round(pk["ask_px"] * 100))
            mx_c = f"{int(round(pk['max_px']*100))}¢" if pk["max_px"] is not None else "—"
            warn = " ⚠️" if pk["ev_mk"] >= 0.15 else ""
            lines.append(
                f"| `{pk['market_type']}` | **{pk['side']} {pk['entity']}{ln_s}**{warn}<br>*{pk['away_team']}@{pk['home_team']} ({pk['tip']})* | `{b_c}/{m_c}/{a_c}¢` | **`+{pk['edge_vs_mid']*100:.1f}pp`** | **`{pk['ev_mk']*100:+.1f}%`** (`{pk['ev_tk']*100:+.1f}%`) | `{pk['stake_u']:.2f}u` (`≤{mx_c}`) |"
            )
        lines.append("")
        lines.append("*(Before ever risking real money on `OT`, confirm inside PMUS app rules that tied-after-60-min incl. shootout resolves **YES**.)*")

    if not gr.empty:
        lines.extend(["", "---", "", "### Paper Record by Prop Type", "", "| Type | W–L | Net (u) | Avg CLV |", "| :---: | :---: | :---: | :---: |"])
        for mt, mg in gr.groupby("market_type"):
            mw, ml = int((mg["result"] == "W").sum()), int((mg["result"] == "L").sum())
            mp = float(pd.to_numeric(mg["pnl_u"], errors="coerce").fillna(0).sum())
            mc = pd.to_numeric(mg["clv_prob"], errors="coerce").dropna()
            mcs = f"{mc.mean()*100:+.2f}pp" if not mc.empty else "—"
            lines.append(f"| `{mt}` | {mw}-{ml} | `{mp:+.2f}u` | `{mcs}` |")

        lines.extend(["", "### Recent Graded Props (Last 12)", "", "| Date | Type | Pick | Entry | Res | Net | CLV |", "| :---: | :---: | :--- | :---: | :---: | :---: | :---: |"])
        rec_gr = gr.sort_values(["game_date_et", "market_type", "entity"], ascending=[False, True, True]).head(12)
        for _, rr in rec_gr.iterrows():
            ds = str(rr["game_date_et"])[5:]
            epx = espn_client.safe_float(rr.get("entry_px"))
            epx_s = f"{int(round(epx * 100))}¢" if epx is not None else "—"
            pv = float(espn_client.safe_float(rr.get("pnl_u")) or 0.0)
            cv = espn_client.safe_float(rr.get("clv_prob"))
            cv_s = f"{cv * 100:+.1f}pp" if cv is not None else "—"
            lines.append(f"| {ds} | `{rr['market_type']}` | {rr['side']} {rr['entity']} | {epx_s} | {rr['result']} | `{pv:+.2f}u` | `{cv_s}` |")

    PROPS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[props_desk] Saved {len(picks)} signals to {PROPS_MD} ({len(out_log)} total paper rows; purged {purged_post_tip} post-tip; dropped {filtered_scratches} scratch, {filtered_spread_illusions} spread-only).")


if __name__ == "__main__":
    main()
```


================================================================================
FILE: bundle_code.py
================================================================================

```python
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
```


================================================================================
FILE: main.py
================================================================================

```python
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
```
