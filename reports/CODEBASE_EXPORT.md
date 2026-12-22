# 🏒 NHL QUANTITATIVE BETTING PIPELINE — MASTER CODEBASE DOSSIER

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
REGIME_VERSION = "v19"

# =============================================================================
# PUBLIC DATA ENDPOINTS & HTTP SETTINGS
# =============================================================================
ESPN_SCOREBOARD_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/scoreboard"
ESPN_SUMMARY_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary"
ESPN_INJURIES_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/injuries"
ESPN_TEAMS_URL = "https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/teams"

MONEYPUCK_ALL_TEAMS_URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/all_teams.csv"
MONEYPUCK_GOALIES_URL_TMPL = "https://moneypuck.com/moneypuck/playerData/seasonSummary/{season}/regular/goalies.csv"
DAILYFACEOFF_GOALIES_URL = "https://www.dailyfaceoff.com/starting-goalies"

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
# POISSON MODELING, BAYESIAN MARKET SHRINKAGE & SINGLE-SOURCE-OF-TRUTH EV GATES
# =============================================================================
POISSON_MAX_GOALS = 10
LEAGUE_AVG_GOALS_PER_TEAM = 3.00
MIN_EXPECTED_GOALS = 1.40
MAX_EXPECTED_GOALS = 5.20
OT_SKILL_TILT = 0.25

# Odds parsing guard
MIN_AMERICAN_ODDS_ABS = 100

# Bayesian No-Vig Market-Prior Log-Odds Shrinkage Weights
# (Until 200+ closing-line snapshots optimize these empirically via log-loss)
W_MKT_SIDE = 0.50                # 50% no-vig market prior / 50% calibrated model (sides)
W_MKT_TOTAL = 0.55               # 55% no-vig market prior / 45% calibrated model (totals)

# Post-Shrink True Expected ROI & Probability Edge Gates
TRUE_EV_ML_MIN = 0.030           # >= +3.0% post-shrink Expected ROI on Moneyline
PROB_EDGE_ML_MIN = 0.015         # >= +1.5% post-shrink probability edge (~3.0%+ raw)
ML_MIN_WIN_PROB = 0.420          # >= 42.0% post-shrink win prob (variance guard vs longshots)

TRUE_EV_PL_MIN = 0.030           # >= +3.0% post-shrink Expected ROI on Puck Line
PROB_EDGE_PL_MIN = 0.015         # >= +1.5% post-shrink probability edge

TRUE_EV_TOTAL_MIN = 0.030        # >= +3.0% post-shrink Expected ROI on Totals (push-discounted)
PROB_EDGE_TOTAL_MIN = 0.015      # >= +1.5% post-shrink conditional edge

# Conviction tiers (post-shrink True EV %; calibrated for W_MKT 0.50/0.55)
STRONG_TRUE_EV_MIN = 0.040       # >= +4.0% post-shrink EV
SWEET_SPOT_TRUE_EV_MIN = 0.060   # >= +6.0% post-shrink EV (~9-11%+ raw)
DIAMOND_TRUE_EV_MIN = 0.085      # >= +8.5% post-shrink EV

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
# INSTITUTIONAL BANKROLL & FRACTIONAL KELLY SIZING (1.00u = 1% OF BANKROLL)
# =============================================================================
KELLY_FRACTION = 0.15            # 0.15x full Kelly (conservative under estimation noise)
KELLY_MIN_RISK_UNITS = 0.25      # Minimum actionable ticket size
KELLY_MAX_RISK_UNITS = 1.50      # Hard per-play risk ceiling (eliminates -395 blowup risk)
KELLY_STEP_UNITS = 0.05          # Clean mobile rounding increment
MAX_DAILY_EXPOSURE_UNITS = 8.00  # Daily slate portfolio heat cap (proportional scaling)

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
        return []

    records: List[Dict[str, Any]] = []
    team_blocks = payload.get("injuries") or []
    if not isinstance(team_blocks, list):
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
    Also logs multi-game DTD/Questionable key players in `dtd_items` (unpenalized).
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
            and games_missed >= 2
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
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import config
import features

CAL_VERSION = 19
ALPHA_GRID = np.logspace(1.5, 4.5, 28)
C_GRID = np.logspace(-3.5, -0.3, 18)
MODEL_ML_PKL = config.MODELS_DIR / "model_ml.pkl"
TRAIN_DECAY_SCALE_GAMES = 1600.0
TOT_SHIFT_DECAY_SCALE_GAMES = 450.0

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
        fold_errs = []
        fold_ws = []
        for tr, va in tscv.split(X):
            w_tr_sum = max(float(sample_weight[tr].sum()), 1.0)
            alpha_fold = float(alpha) * (w_tr_sum / n_full)

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            reg = Ridge(alpha=alpha_fold)
            reg.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            pred = reg.predict(X_va)
            mse_w = np.average((y_arr[va] - pred) ** 2, weights=sample_weight[va])
            fold_errs.append(float(mse_w))
            fold_ws.append(float(sample_weight[va].sum()))
        avg_err = float(np.average(fold_errs, weights=fold_ws))
        if avg_err < best_loss:
            best_loss = avg_err
            best_alpha = float(alpha)

    pipe = Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=best_alpha))])
    pipe.fit(X, y_arr, ridge__sample_weight=sample_weight)
    return pipe, best_alpha


def _fit_weighted_logit_ts(
    X: pd.DataFrame, y: pd.Series, sample_weight: np.ndarray
) -> Tuple[Pipeline, float]:
    tscv = TimeSeriesSplit(n_splits=4)
    best_c = 0.02
    best_ll = float("inf")

    y_arr = y.to_numpy(dtype=int)
    n_full = max(float(sample_weight.sum()), 1.0)

    for c_val in C_GRID:
        fold_lls = []
        fold_ws = []
        for tr, va in tscv.split(X):
            w_tr_sum = max(float(sample_weight[tr].sum()), 1.0)
            c_fold = float(c_val) * (n_full / w_tr_sum)

            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X.iloc[tr])
            X_va = scaler.transform(X.iloc[va])
            clf = LogisticRegression(C=c_fold, max_iter=500)
            clf.fit(X_tr, y_arr[tr], sample_weight=sample_weight[tr])
            prob = np.clip(clf.predict_proba(X_va)[:, 1], 0.005, 0.995)
            ll_w = log_loss(y_arr[va], prob, sample_weight=sample_weight[va])
            fold_lls.append(float(ll_w))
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
        w_tr = w_games[tr_idx]
        w_tr = w_tr / np.mean(w_tr)

        X_u_tr, y_u_tr, w_u_tr = _interleave_home_away(
            X_home.iloc[tr_idx], y_home.iloc[tr_idx], X_away.iloc[tr_idx], y_away.iloc[tr_idx], w_tr
        )
        goal_pipe, _ = _fit_weighted_ridge_ts(X_u_tr, y_u_tr, w_u_tr)

        Xh_te = X_home.iloc[te_idx].copy()
        Xh_te["is_home"] = 1.0
        Xa_te = X_away.iloc[te_idx].copy()
        Xa_te["is_home"] = 0.0
        oof_home[te_idx] = goal_pipe.predict(Xh_te)
        oof_away[te_idx] = goal_pipe.predict(Xa_te)

        ml_pipe, _ = _fit_weighted_logit_ts(X_diff.iloc[tr_idx], y_win.iloc[tr_idx], w_tr)
        oof_logit[te_idx] = ml_pipe.predict_proba(X_diff.iloc[te_idx])[:, 1]

        tot_pipe, _ = _fit_weighted_ridge_ts(X_tot.iloc[tr_idx], y_tot.iloc[tr_idx], w_tr)
        oof_tot[te_idx] = tot_pipe.predict(X_tot.iloc[te_idx])

    valid = ~np.isnan(oof_home)
    yh_v = y_home.to_numpy(dtype=float)[valid]
    ya_v = y_away.to_numpy(dtype=float)[valid]
    yt_v = y_tot.to_numpy(dtype=float)[valid]
    ph_v = oof_home[valid]
    pa_v = oof_away[valid]
    pt_v = oof_tot[valid]

    side_mae = 0.5 * (mean_absolute_error(yh_v, ph_v) + mean_absolute_error(ya_v, pa_v))
    side_rmse = 0.5 * (
        np.sqrt(mean_squared_error(yh_v, ph_v)) + np.sqrt(mean_squared_error(ya_v, pa_v))
    )

    metrics = {
        "home_cv": {
            "cv_mae": round(float(mean_absolute_error(yh_v, ph_v)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(yh_v, ph_v))), 4),
            "cv_samples": int(valid.sum()),
        },
        "away_cv": {
            "cv_mae": round(float(mean_absolute_error(ya_v, pa_v)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(ya_v, pa_v))), 4),
            "cv_samples": int(valid.sum()),
        },
        "tot_cv": {
            "cv_mae": round(float(mean_absolute_error(yt_v, pt_v)), 4),
            "cv_rmse": round(float(np.sqrt(mean_squared_error(yt_v, pt_v))), 4),
            "cv_samples": int(valid.sum()),
        },
        "side_cv_mae": round(float(side_mae), 4),
        "side_cv_rmse": round(float(side_rmse), 4),
    }
    return oof_home, oof_away, oof_tot, oof_logit, metrics


def _extract_feature_weights(coefs: np.ndarray, feature_names: List[str]) -> Dict[str, float]:
    pairs = sorted(
        zip(feature_names, coefs),
        key=lambda x: abs(float(x[1])),
        reverse=True,
    )
    return {name: round(float(val), 4) for name, val in pairs}


def _nb_pmf_matrix(lam_t: np.ndarray, disp: float) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, 26)
    mu = np.clip(lam_t, 1.0, 12.0)[:, None]
    if disp <= 1.005:
        pmf = poisson.pmf(t[None, :], mu)
    else:
        p = 1.0 / float(disp)
        r = mu / (float(disp) - 1.0)
        pmf = nbinom.pmf(t[None, :], r, p)
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return t, pmf


def _over_prob_from_pmf(t: np.ndarray, pmf: np.ndarray, line: float) -> np.ndarray:
    p_over = pmf[:, t > line + 1e-9].sum(axis=1)
    p_under = pmf[:, t < line - 1e-9].sum(axis=1)
    dec = np.maximum(p_over + p_under, 1e-9)
    return np.clip(p_over / dec, 0.01, 0.99)


def _platt_calibrated_over_probs(
    lam_t: np.ndarray, line: float, platt_a: float, platt_b: float, disp: float = 1.0
) -> np.ndarray:
    t, pmf = _nb_pmf_matrix(lam_t, disp=disp)
    p_raw = _over_prob_from_pmf(t, pmf, line)
    z = platt_a + platt_b * logit(np.clip(p_raw, 0.005, 0.995))
    return np.clip(expit(z), 0.01, 0.99)


def _fit_calibration_params(
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    raw_t: np.ndarray,
    p_logit: np.ndarray,
    y_home_win: np.ndarray,
    y_is_ot: np.ndarray,
    h_sc: np.ndarray,
    a_sc: np.ndarray,
) -> Dict[str, float]:
    n = len(raw_h)
    age = np.arange(n - 1, -1, -1, dtype=float)
    rec_w = np.exp(-age / 750.0)
    rec_w = rec_w / np.mean(rec_w)

    # Faster recency solely for 1-parameter scalar scoring-environment level shift
    rec_w_shift = np.exp(-age / TOT_SHIFT_DECAY_SCALE_GAMES)
    rec_w_shift = rec_w_shift / np.mean(rec_w_shift)

    lam_sum = raw_h + raw_a
    raw_diff = raw_h - raw_a
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    m_h2p = margin >= 2
    m_a2p = margin <= -2
    m_h1 = margin == 1
    m_a1 = margin == -1
    m_eq = margin == 0

    obs_tie = float(np.average(y_is_ot, weights=rec_w))
    obs_2plus = float(np.average((np.abs(h_sc - a_sc) >= 2.0).astype(float), weights=rec_w))

    def _grid_components(b0: float, b1: float):
        cal_diff = b0 + b1 * raw_diff
        lh = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)

        ph = poisson.pmf(k[None, :], lh[:, None])
        pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True)
        pa /= pa.sum(axis=1, keepdims=True)
        grids = ph[:, :, None] * pa[:, None, :]

        return (
            grids[:, m_h2p].sum(axis=1),
            grids[:, m_a2p].sum(axis=1),
            grids[:, m_h1].sum(axis=1),
            grids[:, m_a1].sum(axis=1),
            grids[:, m_eq].sum(axis=1),
        )

    def _compute_tau_eps(
        rh2p: np.ndarray, ra2p: np.ndarray, rh1: np.ndarray, ra1: np.ndarray, rtie: np.ndarray
    ) -> Tuple[float, float]:
        mean_1goal = float(np.average(rh1 + ra1, weights=rec_w))
        raw_tie_mean = float(np.average(rtie, weights=rec_w))
        raw_2plus_mean = float(np.average(rh2p + ra2p, weights=rec_w))

        tau_v = float(np.clip((obs_tie - raw_tie_mean) / max(mean_1goal, 0.05), 0.0, 0.28))
        eps_v = float(np.clip((obs_2plus - raw_2plus_mean) / max(mean_1goal, 0.05), 0.0, 0.34))
        if tau_v + eps_v > 0.58:
            sc = 0.58 / (tau_v + eps_v)
            tau_v *= sc
            eps_v *= sc
        return tau_v, eps_v

    tau, eps = 0.0, 0.0
    intercept, slope = 0.0, 1.15
    for _ in range(2):
        def ml_obj(params: np.ndarray, cur_tau: float = tau, cur_eps: float = eps) -> float:
            b0, b1 = float(params[0]), float(params[1])
            rh2p, ra2p, rh1, ra1, rtie = _grid_components(b0, b1)
            ch2p = rh2p + cur_eps * rh1
            ca2p = ra2p + cur_eps * ra1
            ch1 = (1.0 - cur_eps - cur_tau) * rh1
            ca1 = (1.0 - cur_eps - cur_tau) * ra1
            ctie = rtie + cur_tau * (rh1 + ra1)
            h_reg = ch2p + ch1
            a_reg = ca2p + ca1
            ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62)
            p_ml = np.clip(h_reg + ot_share * ctie, 0.01, 0.99)
            return float(log_loss(y_home_win, p_ml, sample_weight=rec_w))

        opt = minimize(
            ml_obj,
            x0=np.array([intercept, slope]),
            bounds=[(-0.06, 0.06), (0.95, 1.35)],
            method="L-BFGS-B",
        )
        if opt.success:
            intercept = float(opt.x[0])
            slope = float(opt.x[1])
        rh2p, ra2p, rh1, ra1, rtie = _grid_components(intercept, slope)
        tau, eps = _compute_tau_eps(rh2p, ra2p, rh1, ra1, rtie)

    raw_h2p, raw_a2p, raw_h1, raw_a1, raw_tie = _grid_components(intercept, slope)
    ch2p = raw_h2p + eps * raw_h1
    ca2p = raw_a2p + eps * raw_a1
    ch1 = (1.0 - eps - tau) * raw_h1
    ca1 = (1.0 - eps - tau) * raw_a1
    ctie = raw_tie + tau * (raw_h1 + raw_a1)
    h_reg = ch2p + ch1
    a_reg = ca2p + ca1
    ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62)
    p_grid_ml = np.clip(h_reg + ot_share * ctie, 0.01, 0.99)
    p_log_c = np.clip(p_logit, 0.01, 0.99)

    def blend_obj(params: np.ndarray) -> float:
        w, t_a, t_b = float(params[0]), float(params[1]), float(params[2])
        p_b = np.clip(w * p_log_c + (1.0 - w) * p_grid_ml, 0.01, 0.99)
        p_t = np.clip(expit(t_a + t_b * logit(p_b)), 0.01, 0.99)
        return float(log_loss(y_home_win, p_t, sample_weight=rec_w))

    b_opt = minimize(
        blend_obj,
        x0=np.array([0.30, 0.0, 1.00]),
        bounds=[(0.0, 0.65), (-0.06, 0.06), (0.80, 1.15)],
        method="L-BFGS-B",
    )
    w_logit = float(b_opt.x[0]) if b_opt.success else 0.30
    temp_a = float(b_opt.x[1]) if b_opt.success else 0.0
    temp_b = float(b_opt.x[2]) if b_opt.success else 1.00

    obs_tot = h_sc + a_sc
    y55 = (obs_tot > 5.5).astype(int)
    y65 = (obs_tot > 6.5).astype(int)
    mask60 = obs_tot != 6.0
    y60 = (obs_tot[mask60] > 6.0).astype(int)
    rec_w60 = rec_w[mask60]

    def _tot_shift_for_w(w_sum: float) -> float:
        comb_raw = (1.0 - w_sum) * raw_t + w_sum * lam_sum
        return float(np.clip(np.average(obs_tot - comb_raw, weights=rec_w_shift), -0.75, 0.75))

    def tot_obj(params: np.ndarray) -> float:
        w_sum, disp_v, a_p, b_p = (
            float(params[0]),
            float(params[1]),
            float(params[2]),
            float(params[3]),
        )
        comb_raw = (1.0 - w_sum) * raw_t + w_sum * lam_sum
        sh_v = float(np.clip(np.average(obs_tot - comb_raw, weights=rec_w_shift), -0.75, 0.75))
        lam_c = np.clip(comb_raw + sh_v, 3.5, 9.5)

        t_arr, pmf = _nb_pmf_matrix(lam_c, disp=disp_v)
        p55_raw = logit(_over_prob_from_pmf(t_arr, pmf, 5.5))
        p60_raw = logit(_over_prob_from_pmf(t_arr, pmf, 6.0))
        p65_raw = logit(_over_prob_from_pmf(t_arr, pmf, 6.5))

        q55 = np.clip(expit(a_p + b_p * p55_raw), 0.01, 0.99)
        q60 = np.clip(expit(a_p + b_p * p60_raw[mask60]), 0.01, 0.99)
        q65 = np.clip(expit(a_p + b_p * p65_raw), 0.01, 0.99)
        return float(
            log_loss(y55, q55, sample_weight=rec_w)
            + log_loss(y60, q60, sample_weight=rec_w60)
            + log_loss(y65, q65, sample_weight=rec_w)
        )

    t_opt = minimize(
        tot_obj,
        x0=np.array([0.40, 1.25, 0.0, 1.0]),
        bounds=[(0.0, 1.0), (1.00, 2.20), (-0.55, 0.55), (0.75, 1.80)],
        method="L-BFGS-B",
    )
    tot_w_sum = float(t_opt.x[0]) if t_opt.success else 0.0
    tot_disp = float(t_opt.x[1]) if t_opt.success else 1.25
    platt_a = float(t_opt.x[2]) if t_opt.success else 0.0
    platt_b = float(t_opt.x[3]) if t_opt.success else 1.0
    tot_shift = _tot_shift_for_w(tot_w_sum)

    return {
        "margin_slope": round(slope, 4),
        "margin_intercept": round(intercept, 4),
        "tau_tie_pull": round(tau, 4),
        "eps_empty_net": round(eps, 4),
        "w_logit_ml": round(w_logit, 4),
        "temp_a": round(temp_a, 4),
        "temp_b": round(temp_b, 4),
        "tot_w_sum": round(tot_w_sum, 4),
        "tot_mean_shift": round(tot_shift, 4),
        "tot_disp": round(tot_disp, 4),
        "tot_platt_a": round(platt_a, 4),
        "tot_platt_b": round(platt_b, 4),
    }


def _evaluate_calibrated_oos(
    sub: pd.DataFrame,
    raw_h: np.ndarray,
    raw_a: np.ndarray,
    raw_t: np.ndarray,
    p_logit: np.ndarray,
    cal: Dict[str, float],
) -> Dict[str, Any]:
    y_home_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    y_is_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)

    lam_sum = raw_h + raw_a
    cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (raw_h - raw_a)
    lam_h = np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    lam_a = np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)

    w_sum_t = float(cal.get("tot_w_sum", 0.0))
    comb_raw_t = (1.0 - w_sum_t) * raw_t + w_sum_t * lam_sum
    lam_t = np.clip(comb_raw_t + cal["tot_mean_shift"], 3.5, 9.5)

    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    tau = cal["tau_tie_pull"]
    eps = cal["eps_empty_net"]

    ph = poisson.pmf(k[None, :], lam_h[:, None])
    pa = poisson.pmf(k[None, :], lam_a[:, None])
    ph /= ph.sum(axis=1, keepdims=True)
    pa /= pa.sum(axis=1, keepdims=True)
    grids = ph[:, :, None] * pa[:, None, :]

    rh2 = grids[:, margin >= 2].sum(axis=1)
    ra2 = grids[:, margin <= -2].sum(axis=1)
    rh1 = grids[:, margin == 1].sum(axis=1)
    ra1 = grids[:, margin == -1].sum(axis=1)
    rtie = grids[:, margin == 0].sum(axis=1)

    cal_h2p = rh2 + eps * rh1
    cal_a2p = ra2 + eps * ra1
    cal_h1 = (1.0 - eps - tau) * rh1
    cal_a1 = (1.0 - eps - tau) * ra1
    cal_tie = rtie + tau * (rh1 + ra1)

    h_reg = cal_h2p + cal_h1
    a_reg = cal_a2p + cal_a1
    ot_share = np.clip(0.50 + config.OT_SKILL_TILT * (h_reg - a_reg), 0.38, 0.62)
    p_grid_ml = np.clip(h_reg + ot_share * cal_tie, 0.01, 0.99)

    w_log = cal.get("w_logit_ml", 0.5)
    t_a = cal.get("temp_a", 0.0)
    t_b = cal.get("temp_b", 1.0)
    p_blend = np.clip(w_log * p_logit + (1.0 - w_log) * p_grid_ml, 0.01, 0.99)
    cal_home_ml = np.clip(expit(t_a + t_b * logit(p_blend)), 0.01, 0.99)

    ml_acc = float(np.mean((cal_home_ml >= 0.50).astype(int) == y_home_win))
    ml_brier = float(brier_score_loss(y_home_win, cal_home_ml))
    ml_logloss = float(log_loss(y_home_win, cal_home_ml))
    home_bias_pp = round(float((cal_home_ml.mean() - y_home_win.mean()) * 100.0), 2)

    y_home_m15 = ((h_sc - a_sc) >= 2.0).astype(int)
    y_away_m15 = ((a_sc - h_sc) >= 2.0).astype(int)
    pl_h_brier = float(brier_score_loss(y_home_m15, np.clip(cal_h2p, 0.01, 0.99)))
    pl_a_brier = float(brier_score_loss(y_away_m15, np.clip(cal_a2p, 0.01, 0.99)))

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

    tot_actual = h_sc + a_sc
    total_bias_goals = round(float(lam_t.mean() - tot_actual.mean()), 3)
    pa_t, pb_t = cal["tot_platt_a"], cal["tot_platt_b"]
    disp_t = float(cal.get("tot_disp", 1.0))
    p55 = _platt_calibrated_over_probs(lam_t, 5.5, pa_t, pb_t, disp=disp_t)
    p60 = _platt_calibrated_over_probs(lam_t, 6.0, pa_t, pb_t, disp=disp_t)
    p65 = _platt_calibrated_over_probs(lam_t, 6.5, pa_t, pb_t, disp=disp_t)
    m60 = tot_actual != 6.0

    ou_summary = [
        {
            "line": "O/U 5.5",
            "pred_over_pct": round(float(p55.mean() * 100.0), 1),
            "actual_over_pct": round(float((tot_actual > 5.5).mean() * 100.0), 1),
            "acc_pct": round(float(np.mean((p55 >= 0.50) == (tot_actual > 5.5)) * 100.0), 1),
        },
        {
            "line": "O/U 6.0",
            "pred_over_pct": round(float(p60[m60].mean() * 100.0), 1),
            "actual_over_pct": round(float((tot_actual[m60] > 6.0).mean() * 100.0), 1),
            "acc_pct": round(float(np.mean((p60[m60] >= 0.50) == (tot_actual[m60] > 6.0)) * 100.0), 1),
        },
        {
            "line": "O/U 6.5",
            "pred_over_pct": round(float(p65.mean() * 100.0), 1),
            "actual_over_pct": round(float((tot_actual > 6.5).mean() * 100.0), 1),
            "acc_pct": round(float(np.mean((p65 >= 0.50) == (tot_actual > 6.5)) * 100.0), 1),
        },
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
    oof_total: np.ndarray,
    oof_logit: np.ndarray,
) -> Dict[str, Any]:
    valid = (~np.isnan(oof_home)) & (~np.isnan(oof_away)) & (~np.isnan(oof_total)) & (~np.isnan(oof_logit))
    sub = train_df.loc[valid].copy().reset_index(drop=True)
    rh = oof_home[valid]
    ra = oof_away[valid]
    rt = oof_total[valid]
    pl = oof_logit[valid]

    y_win = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    y_ot = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    h_sc = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    a_sc = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)

    split_idx = max(len(sub) // 2, 100)
    fit_cal = _fit_calibration_params(
        rh[:split_idx],
        ra[:split_idx],
        rt[:split_idx],
        pl[:split_idx],
        y_win[:split_idx],
        y_ot[:split_idx],
        h_sc[:split_idx],
        a_sc[:split_idx],
    )
    audit = _evaluate_calibrated_oos(
        sub.iloc[split_idx:].reset_index(drop=True),
        rh[split_idx:],
        ra[split_idx:],
        rt[split_idx:],
        pl[split_idx:],
        fit_cal,
    )

    prod_cal = _fit_calibration_params(rh, ra, rt, pl, y_win, y_ot, h_sc, a_sc)
    prod_cal.update(audit["calibration_check"])
    prod_cal["cal_version"] = CAL_VERSION
    return {
        "calibration": prod_cal,
        "validation": audit["validation"],
    }


def train_models(feat_df: pd.DataFrame) -> Dict[str, Any]:
    """
    Train modern (season >= 2025) time-decayed Unified Ridge + deduplicated Logistic ML
    + Dedicated Totals Ridge (with High-Danger xG & Shots-Allowed Pace).
    """
    config.ensure_directories()

    train = feat_df[(feat_df["game_state"] == "post") & (pd.to_numeric(feat_df["season"], errors="coerce") >= 2025)].copy()
    train = train.dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total"]
    ).copy()

    train = train.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)

    if len(train) < 200:
        raise RuntimeError(
            f"Insufficient real historical training rows ({len(train)}). Need at least 200."
        )

    X_home = features.get_side_feature_matrix(train, "home")[SIDE_TRAIN_COLS].copy()
    y_home = train["target_home_reg"].astype(float)

    X_away = features.get_side_feature_matrix(train, "away")[SIDE_TRAIN_COLS].copy()
    y_away = train["target_away_reg"].astype(float)

    X_tot = features.get_total_feature_matrix(train)[TOTAL_TRAIN_COLS].copy()
    y_tot = train["target_official_total"].astype(float)

    y_win = pd.to_numeric(train["home_winner"], errors="coerce").fillna(0).astype(int)

    n = len(train)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w_games = np.exp(-age / TRAIN_DECAY_SCALE_GAMES)
    w_games = w_games / np.mean(w_games)

    print(
        f"[model] Training Time-Decayed Unified Ridge ({2 * n} team-games) "
        f"+ Deduplicated ML Logistic + Totals Ridge on {n} NHL games..."
    )

    oof_home, oof_away, oof_tot, oof_logit, cv_metrics = _walk_forward_unified_and_tot(
        X_home, y_home, X_away, y_away, X_tot, y_tot, y_win, w_games
    )

    audit = _fit_poisson_grid_calibration_and_audit(
        train, oof_home, oof_away, oof_tot, oof_logit
    )

    X_u_all, y_u_all, w_u_all = _interleave_home_away(X_home, y_home, X_away, y_away, w_games)
    unified_goal_pipe, alpha_goal = _fit_weighted_ridge_ts(X_u_all, y_u_all, w_u_all)

    X_diff_all = (X_home - X_away)[ML_DIFF_COLS].astype(float)
    ml_pipe, best_c = _fit_weighted_logit_ts(X_diff_all, y_win, w_games)

    model_total, alpha_total = _fit_weighted_ridge_ts(X_tot, y_tot, w_games)

    Xh_in = X_home.copy()
    Xh_in["is_home"] = 1.0
    Xa_in = X_away.copy()
    Xa_in["is_home"] = 0.0
    pred_h_in = np.clip(unified_goal_pipe.predict(Xh_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_a_in = np.clip(unified_goal_pipe.predict(Xa_in), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pred_t_in = np.clip(model_total.predict(X_tot), 3.5, 9.5)

    joblib.dump(unified_goal_pipe, config.MODEL_HOME_PKL)
    joblib.dump(unified_goal_pipe, config.MODEL_AWAY_PKL)
    joblib.dump(model_total, config.MODEL_TOTAL_PKL)
    joblib.dump(ml_pipe, MODEL_ML_PKL)

    goal_weights = _extract_feature_weights(
        unified_goal_pipe.named_steps["ridge"].coef_, list(X_u_all.columns)
    )
    ml_weights = _extract_feature_weights(
        ml_pipe.named_steps["logit"].coef_[0], list(X_diff_all.columns)
    )
    tot_weights = _extract_feature_weights(
        model_total.named_steps["ridge"].coef_, list(X_tot.columns)
    )

    meta = {
        "trained_utc": datetime.now(timezone.utc).isoformat(),
        "n_games": int(n),
        "date_min": str(train["game_date_et"].min()),
        "date_max": str(train["game_date_et"].max()),
        "home_model": {
            "alpha": round(alpha_goal, 4),
            "target": "unified_team_reg_goals",
            "train_mean_target": round(float(y_home.mean()), 4),
            "train_mean_pred": round(float(pred_h_in.mean()), 4),
            **cv_metrics["home_cv"],
            "features": list(X_u_all.columns),
            "weights": goal_weights,
        },
        "away_model": {
            "alpha": round(alpha_goal, 4),
            "target": "unified_team_reg_goals",
            "train_mean_target": round(float(y_away.mean()), 4),
            "train_mean_pred": round(float(pred_a_in.mean()), 4),
            **cv_metrics["away_cv"],
            "features": list(X_u_all.columns),
            "weights": goal_weights,
        },
        "ml_model": {
            "c": round(best_c, 5),
            "target": "home_winner_logit",
            "train_win_rate": round(float(y_win.mean()), 4),
            "features": list(X_diff_all.columns),
            "weights": ml_weights,
        },
        "total_model": {
            "alpha": round(alpha_total, 4),
            "target": "target_official_total",
            "train_mean_target": round(float(y_tot.mean()), 4),
            "train_mean_pred": round(float(pred_t_in.mean()), 4),
            **cv_metrics["tot_cv"],
            "features": list(X_tot.columns),
            "weights": tot_weights,
        },
        **audit,
    }

    with open(config.MODEL_META_JSON, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)

    val = audit["validation"]
    cal = audit["calibration"]
    print(
        f"[model] v{CAL_VERSION} Side CV MAE={cv_metrics['side_cv_mae']} (alpha={alpha_goal:.1f}) | "
        f"Total CV MAE={cv_metrics['tot_cv']['cv_mae']} (alpha_tot={alpha_total:.1f}) | "
        f"OOS ML Acc={val['ml_accuracy_pct']}% (Brier={val['ml_brier']}, LogLoss={val['ml_log_loss']}, "
        f"HomeBias={val['home_bias_pp']:+.2f}pp, TotBias={val['total_bias_goals']:+.3f}g) | "
        f"tot=(w_sum={cal['tot_w_sum']}, shift={cal['tot_mean_shift']}, disp={cal['tot_disp']})"
    )
    return meta


def load_models() -> Tuple[Pipeline, Pipeline, Pipeline, Pipeline]:
    if not (
        config.MODEL_HOME_PKL.exists()
        and config.MODEL_TOTAL_PKL.exists()
        and MODEL_ML_PKL.exists()
    ):
        raise FileNotFoundError("Trained model artifacts not found in models/.")
    return (
        joblib.load(config.MODEL_HOME_PKL),
        joblib.load(config.MODEL_AWAY_PKL),
        joblib.load(config.MODEL_TOTAL_PKL),
        joblib.load(MODEL_ML_PKL),
    )


if __name__ == "__main__":
    if not config.GAMES_CSV.exists():
        raise SystemExit("Run ingest.py first to populate data/nhl_games.csv.")
    games = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    fdf = features.build_feature_table(games)
    train_models(fdf)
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
from scipy.stats import nbinom, poisson

import config
import espn_client
import features
import goalies
import injuries
import model

# Single source of truth imported from config.py
W_MKT_SIDE = config.W_MKT_SIDE
W_MKT_TOTAL = config.W_MKT_TOTAL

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

LEAN_TRUE_EV_MIN = config.LEAN_TRUE_EV_MIN
LEAN_PROB_EDGE_MIN = config.LEAN_PROB_EDGE_MIN
LEAN_ML_MIN_WIN_PROB = config.LEAN_ML_MIN_WIN_PROB


def load_calibration_params() -> Dict[str, float]:
    """Load empirical out-of-fold calibration parameters from model_meta.json."""
    defaults = {
        "margin_slope": 1.0,
        "margin_intercept": 0.0,
        "tau_tie_pull": 0.0,
        "eps_empty_net": 0.0,
        "w_logit_ml": 0.30,
        "temp_a": 0.0,
        "temp_b": 1.0,
        "tot_w_sum": 0.0,
        "tot_mean_shift": 0.0,
        "tot_disp": 1.0,
        "tot_platt_a": 0.0,
        "tot_platt_b": 1.0,
    }
    if not config.MODEL_META_JSON.exists():
        return defaults
    try:
        with open(config.MODEL_META_JSON, "r", encoding="utf-8") as f:
            meta = json.load(f)
        cal = meta.get("calibration") or {}
        return {k: float(cal.get(k, v)) for k, v in defaults.items()}
    except Exception:
        return defaults


def _extract_learned_b2b_def_effect(goal_pipe: Any) -> float:
    """Extract exact unstandardized goal impact of def_is_b2b from Unified Goal Ridge."""
    try:
        scaler = goal_pipe.named_steps["scaler"]
        ridge = goal_pipe.named_steps["ridge"]
        col_names = list(model.SIDE_TRAIN_COLS) + ["is_home"]
        idx = col_names.index("def_is_b2b")
        scale = float(scaler.scale_[idx])
        if scale <= 1e-9:
            return goalies.AVG_B2B_BACKUP_PENALTY
        effect = float(ridge.coef_[idx]) / scale
        return float(np.clip(max(0.0, effect), 0.0, 0.15))
    except Exception:
        return goalies.AVG_B2B_BACKUP_PENALTY


def american_to_implied_prob(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return abs(parsed) / (abs(parsed) + 100.0)
    return 100.0 / (parsed + 100.0)


def american_to_profit_per_unit(odds: Optional[int]) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return 100.0 / abs(parsed)
    return parsed / 100.0


def devig_two_way(
    imp_a: Optional[float], imp_b: Optional[float]
) -> Tuple[Optional[float], Optional[float]]:
    if imp_a is None or imp_b is None:
        return (None, None)
    vig_sum = imp_a + imp_b
    if vig_sum <= 1e-6:
        return (None, None)
    return (float(imp_a / vig_sum), float(imp_b / vig_sum))


def _bayes_market_shrink(
    p_model: float, p_mkt_novig: Optional[float], w_mkt: float
) -> float:
    """Exact logit-space Bayesian pooling of model probability with no-vig market prior."""
    pm = float(np.clip(p_model, 0.005, 0.995))
    if p_mkt_novig is None or w_mkt <= 0.0:
        return float(np.clip(pm, 0.01, 0.99))
    pk = float(np.clip(p_mkt_novig, 0.005, 0.995))
    return float(np.clip(expit((1.0 - w_mkt) * logit(pm) + w_mkt * logit(pk)), 0.01, 0.99))


def compute_true_ev(
    p_win_decisive: Optional[float],
    odds: Optional[int],
    p_push: float = 0.0,
) -> Optional[float]:
    """Expected profit per unit risked (Expected ROI), push-discounted on integer lines."""
    if p_win_decisive is None:
        return None
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    b = (100.0 / abs(parsed)) if parsed < 0 else (parsed / 100.0)
    p_dec = float(np.clip(1.0 - p_push, 0.0, 1.0))
    p_w = float(np.clip(p_win_decisive, 0.0, 1.0))
    return float(p_dec * (p_w * b - (1.0 - p_w)))


def compute_kelly_stake(
    p_win_decisive: Optional[float],
    odds: Optional[int],
    p_push: float = 0.0,
    kelly_fraction: float = config.KELLY_FRACTION,
    min_risk_units: float = config.KELLY_MIN_RISK_UNITS,
    max_risk_units: float = config.KELLY_MAX_RISK_UNITS,
    step_units: float = config.KELLY_STEP_UNITS,
) -> Tuple[float, float]:
    """
    Return (risk_units, win_profit_units) using capped Fractional Kelly (1.00u = 1% bankroll).
    Push-invariant single-bet optimum on decisive outcome; hard-capped at max_risk_units.
    """
    ev = compute_true_ev(p_win_decisive, odds, p_push=p_push)
    b = american_to_profit_per_unit(odds)
    if ev is None or ev <= 0.0 or b is None or b <= 0.0 or p_win_decisive is None:
        return (0.0, 0.0)

    p_d = float(np.clip(p_win_decisive, 0.0, 1.0))
    f_full = (p_d * b - (1.0 - p_d)) / b
    if f_full <= 0.0:
        return (0.0, 0.0)

    raw_u = 100.0 * float(kelly_fraction) * f_full
    clamped = float(np.clip(raw_u, min_risk_units, max_risk_units))
    risk_u = round(round(clamped / step_units) * step_units, 2)
    risk_u = float(np.clip(risk_u, min_risk_units, max_risk_units))
    win_u = round(risk_u * b, 2)
    return (risk_u, win_u)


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
        tau = float(tau_tie)
        eps = float(eps_en)

    k = np.arange(0, max_goals + 1)
    p_h = poisson.pmf(k, lambda_home)
    p_a = poisson.pmf(k, lambda_away)
    p_h = p_h / p_h.sum()
    p_a = p_a / p_a.sum()

    grid = np.outer(p_h, p_a)
    margin = k[:, None] - k[None, :]

    raw_h2p = float(grid[margin >= 2].sum())
    raw_a2p = float(grid[margin <= -2].sum())
    raw_h1 = float(grid[margin == 1].sum())
    raw_a1 = float(grid[margin == -1].sum())
    raw_tie = float(grid[margin == 0].sum())

    p_home_minus_1_5 = raw_h2p + eps * raw_h1
    p_away_minus_1_5 = raw_a2p + eps * raw_a1
    p_h1_cal = (1.0 - eps - tau) * raw_h1
    p_a1_cal = (1.0 - eps - tau) * raw_a1
    p_reg_tie = raw_tie + tau * (raw_h1 + raw_a1)

    p_reg_home = p_home_minus_1_5 + p_h1_cal
    p_reg_away = p_away_minus_1_5 + p_a1_cal

    ot_home_share = float(np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_home - p_reg_away), 0.38, 0.62))
    home_win_prob = p_reg_home + ot_home_share * p_reg_tie
    away_win_prob = 1.0 - home_win_prob

    return {
        "grid": grid,
        "p_reg_home": p_reg_home,
        "p_reg_away": p_reg_away,
        "p_reg_tie": p_reg_tie,
        "home_win_prob": home_win_prob,
        "away_win_prob": away_win_prob,
        "p_home_minus_1_5": p_home_minus_1_5,
        "p_away_plus_1_5": 1.0 - p_home_minus_1_5,
        "p_away_minus_1_5": p_away_minus_1_5,
        "p_home_plus_1_5": 1.0 - p_away_minus_1_5,
        "p_h1_cal": p_h1_cal,
        "p_a1_cal": p_a1_cal,
        "ot_home_share": ot_home_share,
        "tau": tau,
        "eps": eps,
    }


def _solve_coherent_lambdas(
    lam_home_init: float,
    lam_away_init: float,
    target_home_win_prob: float,
    tau: float,
    eps: float,
) -> Tuple[float, float, Dict[str, Any]]:
    lam_sum = float(
        np.clip(
            lam_home_init + lam_away_init,
            2.0 * config.MIN_EXPECTED_GOALS,
            2.0 * config.MAX_EXPECTED_GOALS,
        )
    )
    max_diff = min(
        lam_sum - 2.0 * config.MIN_EXPECTED_GOALS,
        2.0 * config.MAX_EXPECTED_GOALS - lam_sum,
    )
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
            g_mid = build_poisson_grid(0.5 * (lam_sum + mid), 0.5 * (lam_sum - mid), tau_tie=tau, eps_en=eps)
            if g_mid["home_win_prob"] < target:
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
    """Return (decisive_cover_prob, push_prob) for a given spread and side."""
    if abs(spread + 1.5) < 1e-6:
        return (grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"], 0.0)
    if abs(spread - 1.5) < 1e-6:
        return (grid_info["p_home_plus_1_5"] if is_home else grid_info["p_away_plus_1_5"], 0.0)

    if abs(spread + 1.0) < 1e-6:
        p_2plus = grid_info["p_home_minus_1_5"] if is_home else grid_info["p_away_minus_1_5"]
        p_reg1 = grid_info["p_h1_cal"] if is_home else grid_info["p_a1_cal"]
        ot_w = grid_info["ot_home_share"] if is_home else (1.0 - grid_info["ot_home_share"])
        p_push = p_reg1 + ot_w * grid_info["p_reg_tie"]
        p_loss = 1.0 - p_2plus - p_push
        dec = max(p_2plus + p_loss, 1e-9)
        return (float(np.clip(p_2plus / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))
    if abs(spread - 1.0) < 1e-6:
        p_opp_2plus = grid_info["p_away_minus_1_5"] if is_home else grid_info["p_home_minus_1_5"]
        p_opp_reg1 = grid_info["p_a1_cal"] if is_home else grid_info["p_h1_cal"]
        opp_ot_w = (1.0 - grid_info["ot_home_share"]) if is_home else grid_info["ot_home_share"]
        p_push = p_opp_reg1 + opp_ot_w * grid_info["p_reg_tie"]
        p_win = 1.0 - p_opp_2plus - p_push
        dec = max(p_win + p_opp_2plus, 1e-9)
        return (float(np.clip(p_win / dec, 0.01, 0.99)), float(np.clip(p_push, 0.0, 0.6)))

    grid = grid_info["grid"]
    k = np.arange(0, grid.shape[0])
    margin = (k[:, None] - k[None, :]) if is_home else (k[None, :] - k[:, None])

    if spread < 0:
        req_margin = math.floor(abs(spread)) + 1
        return (float(grid[margin >= req_margin].sum()), 0.0)
    if spread < 1.0:
        return (grid_info["home_win_prob"] if is_home else grid_info["away_win_prob"], 0.0)
    opp_req = math.floor(spread) + 1
    return (1.0 - float(grid[margin <= -opp_req].sum()), 0.0)


def puck_line_prob_for_spread(grid_info: Dict[str, Any], spread: float, is_home: bool) -> float:
    prob, _ = puck_line_prob_and_push_for_spread(grid_info, spread, is_home)
    return prob


def discrete_total_probs(
    lambda_total: float,
    book_total: float,
    platt_a: Optional[float] = None,
    platt_b: Optional[float] = None,
    disp: Optional[float] = None,
    max_total: int = 25,
) -> Dict[str, float]:
    if platt_a is None or platt_b is None or disp is None:
        cal = load_calibration_params()
        pa = cal["tot_platt_a"] if platt_a is None else float(platt_a)
        pb = cal["tot_platt_b"] if platt_b is None else float(platt_b)
        dp = cal["tot_disp"] if disp is None else float(disp)
    else:
        pa, pb, dp = float(platt_a), float(platt_b), float(disp)

    t = np.arange(0, max_total + 1)
    mu_c = float(max(lambda_total, 1.0))
    if dp <= 1.005:
        pmf = poisson.pmf(t, mu_c)
    else:
        pmf = nbinom.pmf(t, mu_c / (dp - 1.0), 1.0 / dp)
    pmf = pmf / max(float(pmf.sum()), 1e-12)

    p_over_raw = float(pmf[t > book_total + 1e-9].sum())
    p_under_raw = float(pmf[t < book_total - 1e-9].sum())
    p_push = float(pmf[np.abs(t - book_total) <= 1e-9].sum())

    decisive = p_over_raw + p_under_raw
    if decisive > 1e-9:
        p_over_nopush_raw = min(max(p_over_raw / decisive, 0.005), 0.995)
        p_over_cal = float(np.clip(expit(pa + pb * logit(p_over_nopush_raw)), 0.01, 0.99))
        p_under_cal = 1.0 - p_over_cal
    else:
        p_over_cal, p_under_cal = 0.5, 0.5

    return {
        "p_over_raw": p_over_raw,
        "p_under_raw": p_under_raw,
        "p_push": p_push,
        "over_prob": p_over_cal,
        "under_prob": p_under_cal,
    }


def _evaluate_matchup_markets(
    row: pd.Series,
    lambda_home: float,
    lambda_away: float,
    lambda_total: float,
    grid_info: Dict[str, Any],
    platt_a: float,
    platt_b: float,
    tot_disp: float = 1.0,
) -> Dict[str, Any]:
    home = str(row["home_team"])
    away = str(row["away_team"])

    home_win_raw = float(grid_info["home_win_prob"])
    away_win_raw = float(grid_info["away_win_prob"])

    # 1. Moneyline (Bayesian No-Vig Market-Prior Shrinkage + Fractional Kelly)
    home_ml = espn_client.parse_american_odds(row.get("home_ml"))
    away_ml = espn_client.parse_american_odds(row.get("away_ml"))
    home_ml_imp = american_to_implied_prob(home_ml)
    away_ml_imp = american_to_implied_prob(away_ml)
    home_ml_nv, away_ml_nv = devig_two_way(home_ml_imp, away_ml_imp)

    home_win_prob = _bayes_market_shrink(home_win_raw, home_ml_nv, W_MKT_SIDE)
    away_win_prob = 1.0 - home_win_prob

    home_ml_edge = (home_win_prob - home_ml_imp) if home_ml_imp is not None else None
    away_ml_edge = (away_win_prob - away_ml_imp) if away_ml_imp is not None else None
    home_ml_ev = compute_true_ev(home_win_prob, home_ml)
    away_ml_ev = compute_true_ev(away_win_prob, away_ml)

    ml_candidates: List[Tuple[float, float, str, str, int, float, float]] = []
    ml_lean_candidates: List[Tuple[float, str]] = []
    ml_all_eval: List[Tuple[float, float, Optional[float]]] = []

    for ev_val, p_edge, t_abbr, side_nm, odds_v, m_prob, imp_p in [
        (home_ml_ev, home_ml_edge, home, "home", home_ml, home_win_prob, home_ml_imp),
        (away_ml_ev, away_ml_edge, away, "away", away_ml, away_win_prob, away_ml_imp),
    ]:
        if ev_val is None or p_edge is None or odds_v is None or imp_p is None:
            continue
        ml_all_eval.append((ev_val, m_prob, imp_p))
        if ev_val >= TRUE_EV_ML_MIN and p_edge >= PROB_EDGE_ML_MIN and m_prob >= ML_MIN_WIN_PROB:
            ml_candidates.append((ev_val, p_edge, t_abbr, side_nm, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_TRUE_EV_MIN and p_edge >= LEAN_PROB_EDGE_MIN and m_prob >= LEAN_ML_MIN_WIN_PROB:
            ml_lean_candidates.append((ev_val, f"{t_abbr} ML ({format_american(odds_v)})"))

    if ml_candidates:
        ml_candidates.sort(key=lambda x: x[0], reverse=True)
        ml_ev, _, ml_team, ml_side, ml_odds, ml_prob, ml_imp = ml_candidates[0]
        ml_pick = f"{ml_team} ML ({format_american(ml_odds)})"
        ml_sweet = int(ml_ev >= SWEET_SPOT_TRUE_EV_MIN)
        ml_stake, _ = compute_kelly_stake(ml_prob, ml_odds)
        ml_lean, ml_lean_ev = "", None
    else:
        ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
        if ml_all_eval:
            ml_all_eval.sort(key=lambda x: x[0], reverse=True)
            ml_ev, ml_prob, ml_imp = ml_all_eval[0]
        else:
            ml_ev, ml_prob, ml_imp = None, max(home_win_prob, away_win_prob), None
        if ml_lean_candidates:
            ml_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            ml_lean_ev, ml_lean = ml_lean_candidates[0]
        else:
            ml_lean, ml_lean_ev = "", None

    # 2. Puck Line (Bayesian No-Vig Market-Prior Shrinkage + Push-Aware Kelly)
    home_spread = espn_client.safe_float(row.get("home_spread"))
    away_spread = espn_client.safe_float(row.get("away_spread"))
    if home_spread is not None and away_spread is None:
        away_spread = round(-home_spread, 2)
    elif away_spread is not None and home_spread is None:
        home_spread = round(-away_spread, 2)

    home_sp_odds = espn_client.parse_american_odds(row.get("home_spread_odds"))
    away_sp_odds = espn_client.parse_american_odds(row.get("away_spread_odds"))

    if home_spread is not None:
        home_pl_raw, home_pl_push = puck_line_prob_and_push_for_spread(grid_info, home_spread, is_home=True)
    else:
        home_pl_raw, home_pl_push = grid_info["p_home_minus_1_5"], 0.0

    if away_spread is not None:
        away_pl_raw, away_pl_push = puck_line_prob_and_push_for_spread(grid_info, away_spread, is_home=False)
    else:
        away_pl_raw, away_pl_push = grid_info["p_away_plus_1_5"], 0.0

    home_pl_imp = american_to_implied_prob(home_sp_odds)
    away_pl_imp = american_to_implied_prob(away_sp_odds)
    home_pl_nv, away_pl_nv = devig_two_way(home_pl_imp, away_pl_imp)

    home_pl_prob = _bayes_market_shrink(home_pl_raw, home_pl_nv, W_MKT_SIDE)
    away_pl_prob = (
        1.0 - home_pl_prob
        if (home_spread is not None and away_spread is not None and abs(home_spread + away_spread) < 1e-6)
        else _bayes_market_shrink(away_pl_raw, away_pl_nv, W_MKT_SIDE)
    )

    home_pl_edge = (home_pl_prob - home_pl_imp) if home_pl_imp is not None else None
    away_pl_edge = (away_pl_prob - away_pl_imp) if away_pl_imp is not None else None
    home_pl_ev = compute_true_ev(home_pl_prob, home_sp_odds, p_push=home_pl_push)
    away_pl_ev = compute_true_ev(away_pl_prob, away_sp_odds, p_push=away_pl_push)

    pl_candidates: List[Tuple[float, float, str, str, float, int, float, float, float]] = []
    pl_lean_candidates: List[Tuple[float, str]] = []
    pl_all_eval: List[Tuple[float, Optional[float], float, Optional[float]]] = []

    for ev_val, p_edge, t_abbr, side_nm, sp_ln, odds_v, m_prob, imp_p, push_p in [
        (home_pl_ev, home_pl_edge, home, "home", home_spread, home_sp_odds, home_pl_prob, home_pl_imp, home_pl_push),
        (away_pl_ev, away_pl_edge, away, "away", away_spread, away_sp_odds, away_pl_prob, away_pl_imp, away_pl_push),
    ]:
        if ev_val is None or p_edge is None or sp_ln is None or odds_v is None or imp_p is None:
            continue
        pl_all_eval.append((ev_val, sp_ln, m_prob, imp_p))
        sign_str = f"+{sp_ln:g}" if sp_ln > 0 else f"{sp_ln:g}"
        label = f"{t_abbr} {sign_str} ({format_american(odds_v)})"
        if ev_val >= TRUE_EV_PL_MIN and p_edge >= PROB_EDGE_PL_MIN:
            pl_candidates.append((ev_val, p_edge, t_abbr, side_nm, sp_ln, odds_v, m_prob, imp_p, push_p))
        elif ev_val >= LEAN_TRUE_EV_MIN and p_edge >= LEAN_PROB_EDGE_MIN:
            pl_lean_candidates.append((ev_val, label))

    if pl_candidates:
        pl_candidates.sort(key=lambda x: x[0], reverse=True)
        pl_ev, _, pl_team, pl_side, pl_line, pl_odds, pl_prob, pl_imp, pl_push_sel = pl_candidates[0]
        pl_sign = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
        pl_pick = f"{pl_team} {pl_sign} ({format_american(pl_odds)})"
        pl_sweet = int(pl_ev >= SWEET_SPOT_TRUE_EV_MIN)
        pl_stake, _ = compute_kelly_stake(pl_prob, pl_odds, p_push=pl_push_sel)
        pl_lean, pl_lean_ev = "", None
    else:
        pl_pick, pl_team, pl_side, pl_odds, pl_sweet, pl_stake = "PASS", "", "", None, 0, 0.0
        if pl_all_eval:
            pl_all_eval.sort(key=lambda x: x[0], reverse=True)
            pl_ev, pl_line, pl_prob, pl_imp = pl_all_eval[0]
        else:
            pl_ev, pl_line, pl_prob, pl_imp = None, home_spread, None, None
        if pl_lean_candidates:
            pl_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            pl_lean_ev, pl_lean = pl_lean_candidates[0]
        else:
            pl_lean, pl_lean_ev = "", None

    # Single-Best-Side Rule: Never double-bet correlated ML + PL on the same team
    if ml_pick != "PASS" and pl_pick != "PASS" and ml_team == pl_team:
        if (pl_ev or 0.0) >= (ml_ev or 0.0):
            ml_lean, ml_lean_ev = ml_pick, ml_ev
            ml_pick, ml_team, ml_side, ml_odds, ml_sweet, ml_stake = "PASS", "", "", None, 0, 0.0
        else:
            pl_lean, pl_lean_ev = pl_pick, pl_ev
            pl_pick, pl_team, pl_side, pl_odds, pl_sweet, pl_stake = "PASS", "", "", None, 0, 0.0

    # 3. Game Totals (Negative Binomial + Bayesian No-Vig Shrinkage + Kelly)
    total_line = espn_client.safe_float(row.get("total_line"))
    over_odds = espn_client.parse_american_odds(row.get("over_odds"))
    under_odds = espn_client.parse_american_odds(row.get("under_odds"))

    eval_line = total_line if total_line is not None else 6.0
    tot_probs = discrete_total_probs(
        lambda_total, eval_line, platt_a=platt_a, platt_b=platt_b, disp=tot_disp
    )
    over_raw = tot_probs["over_prob"]
    under_raw = 1.0 - over_raw
    push_prob = tot_probs["p_push"]

    over_imp = american_to_implied_prob(over_odds)
    under_imp = american_to_implied_prob(under_odds)
    over_nv, _ = devig_two_way(over_imp, under_imp)

    over_prob = _bayes_market_shrink(over_raw, over_nv, W_MKT_TOTAL) if total_line is not None else over_raw
    under_prob = 1.0 - over_prob

    over_edge = (over_prob - over_imp) if (total_line is not None and over_imp is not None) else None
    under_edge = (under_prob - under_imp) if (total_line is not None and under_imp is not None) else None
    over_ev = compute_true_ev(over_prob, over_odds, p_push=push_prob) if total_line is not None else None
    under_ev = compute_true_ev(under_prob, under_odds, p_push=push_prob) if total_line is not None else None

    tot_candidates: List[Tuple[float, float, str, float, int, float, float]] = []
    tot_lean_candidates: List[Tuple[float, str]] = []
    tot_all_eval: List[Tuple[float, float, Optional[float]]] = []

    for ev_val, p_edge, side_nm, odds_v, m_prob, imp_p in [
        (over_ev, over_edge, "OVER", over_odds, over_prob, over_imp),
        (under_ev, under_edge, "UNDER", under_odds, under_prob, under_imp),
    ]:
        if ev_val is None or p_edge is None or total_line is None or odds_v is None or imp_p is None:
            continue
        tot_all_eval.append((ev_val, m_prob, imp_p))
        label = f"{side_nm} {total_line:g} ({format_american(odds_v)})"
        if ev_val >= TRUE_EV_TOTAL_MIN and p_edge >= PROB_EDGE_TOTAL_MIN:
            tot_candidates.append((ev_val, p_edge, side_nm, total_line, odds_v, m_prob, imp_p))
        elif ev_val >= LEAN_TRUE_EV_MIN and p_edge >= LEAN_PROB_EDGE_MIN:
            tot_lean_candidates.append((ev_val, label))

    if tot_candidates:
        tot_candidates.sort(key=lambda x: x[0], reverse=True)
        tot_ev, _, tot_side, tot_ln, tot_odds, tot_prob, tot_imp = tot_candidates[0]
        tot_pick = f"{tot_side} {tot_ln:g} ({format_american(tot_odds)})"
        tot_sweet = int(tot_ev >= SWEET_SPOT_TRUE_EV_MIN)
        tot_stake, _ = compute_kelly_stake(tot_prob, tot_odds, p_push=push_prob)
        tot_lean, tot_lean_ev = "", None
    else:
        tot_pick, tot_side, tot_ln, tot_odds, tot_sweet, tot_stake = "PASS", "", total_line, None, 0, 0.0
        if tot_all_eval:
            tot_all_eval.sort(key=lambda x: x[0], reverse=True)
            tot_ev, tot_prob, tot_imp = tot_all_eval[0]
        else:
            tot_ev, tot_prob, tot_imp = None, None, None
        if tot_lean_candidates:
            tot_lean_candidates.sort(key=lambda x: x[0], reverse=True)
            tot_lean_ev, tot_lean = tot_lean_candidates[0]
        else:
            tot_lean, tot_lean_ev = "", None

    return {
        "regime": config.REGIME_VERSION,
        "lambda_home": round(lambda_home, 3),
        "lambda_away": round(lambda_away, 3),
        "lambda_total": round(lambda_total, 3),
        "reg_tie_prob": round(grid_info["p_reg_tie"], 4),
        "raw_home_win_prob": round(home_win_raw, 4),
        "raw_away_win_prob": round(away_win_raw, 4),
        "raw_home_pl_prob": round(home_pl_raw, 4),
        "raw_away_pl_prob": round(away_pl_raw, 4),
        "raw_over_prob": round(over_raw, 4),
        "raw_under_prob": round(under_raw, 4),
        "mkt_home_nv": round(home_ml_nv, 4) if home_ml_nv is not None else None,
        "mkt_home_pl_nv": round(home_pl_nv, 4) if home_pl_nv is not None else None,
        "mkt_over_nv": round(over_nv, 4) if over_nv is not None else None,
        "home_win_prob": round(home_win_prob, 4),
        "away_win_prob": round(away_win_prob, 4),
        "home_pl_prob": round(home_pl_prob, 4),
        "away_pl_prob": round(away_pl_prob, 4),
        "p_home_minus_1_5": round(grid_info["p_home_minus_1_5"], 4),
        "p_away_minus_1_5": round(grid_info["p_away_minus_1_5"], 4),
        "over_prob": round(over_prob, 4),
        "under_prob": round(under_prob, 4),
        "total_push_prob": round(push_prob, 4),
        "home_ml": home_ml,
        "away_ml": away_ml,
        "home_spread": home_spread,
        "away_spread": away_spread,
        "home_spread_odds": home_sp_odds,
        "away_spread_odds": away_sp_odds,
        "total_line": total_line,
        "over_odds": over_odds,
        "under_odds": under_odds,
        "ml_pick": ml_pick,
        "ml_team": ml_team,
        "ml_side": ml_side,
        "ml_odds": ml_odds,
        "ml_prob": round(ml_prob, 4) if ml_prob is not None else None,
        "ml_imp_prob": round(ml_imp, 4) if ml_imp is not None else None,
        "ml_ev": round(ml_ev, 4) if ml_ev is not None else None,
        "ml_sweet": ml_sweet,
        "ml_stake": ml_stake,
        "ml_lean": ml_lean,
        "ml_lean_ev": round(ml_lean_ev, 4) if ml_lean_ev is not None else None,
        "pl_pick": pl_pick,
        "pl_team": pl_team,
        "pl_side": pl_side,
        "pl_line": pl_line,
        "pl_odds": pl_odds,
        "pl_prob": round(pl_prob, 4) if pl_prob is not None else None,
        "pl_imp_prob": round(pl_imp, 4) if pl_imp is not None else None,
        "pl_ev": round(pl_ev, 4) if pl_ev is not None else None,
        "pl_sweet": pl_sweet,
        "pl_stake": pl_stake,
        "pl_lean": pl_lean,
        "pl_lean_ev": round(pl_lean_ev, 4) if pl_lean_ev is not None else None,
        "total_pick": tot_pick,
        "total_side": tot_side,
        "total_odds": tot_odds,
        "total_prob": round(tot_prob, 4) if tot_prob is not None else None,
        "total_imp_prob": round(tot_imp, 4) if tot_imp is not None else None,
        "total_ev": round(tot_ev, 4) if tot_ev is not None else None,
        "total_sweet": tot_sweet,
        "total_stake": tot_stake,
        "total_lean": tot_lean,
        "total_lean_ev": round(tot_lean_ev, 4) if tot_lean_ev is not None else None,
    }


def _apply_daily_heat_cap(df: pd.DataFrame) -> pd.DataFrame:
    """Proportionally scale open pre-game Kelly stakes if slate exceeds MAX_DAILY_EXPOSURE_UNITS."""
    if df.empty:
        return df
    pre_mask = df["game_state"].astype(str).str.lower() == "pre"
    if not pre_mask.any():
        return df

    stake_cols = ("ml_stake", "pl_stake", "total_stake")
    total_open = sum(float(pd.to_numeric(df.loc[pre_mask, c], errors="coerce").fillna(0.0).sum()) for c in stake_cols)
    cap = float(config.MAX_DAILY_EXPOSURE_UNITS)
    if total_open <= cap + 1e-6 or total_open <= 0.0:
        return df

    scale = cap / total_open
    step = float(config.KELLY_STEP_UNITS)
    floor_u = float(config.KELLY_MIN_RISK_UNITS)
    out = df.copy()
    for c in stake_cols:
        vals = pd.to_numeric(out.loc[pre_mask, c], errors="coerce").fillna(0.0)
        scaled = vals.apply(
            lambda v: round(max(floor_u, round((v * scale) / step) * step), 2) if v > 0.0 else 0.0
        )
        out.loc[pre_mask, c] = scaled
    return out


def project_slate(
    feat_df: pd.DataFrame,
    target_date_et: str,
    use_dailyfaceoff: bool = True,
) -> Tuple[pd.DataFrame, Dict[str, Dict[str, Any]]]:
    """Generate calibrated v19 projections with Bayesian shrinkage & capped Fractional Kelly."""
    slate = feat_df[feat_df["game_date_et"].astype(str) == str(target_date_et)].copy()
    if slate.empty:
        return pd.DataFrame(), {}

    slate = slate.sort_values(
        by=["commence_time_utc", "game_id"], ascending=[True, True]
    ).reset_index(drop=True)

    unified_goal_pipe, _, model_total, model_ml = model.load_models()
    cal = load_calibration_params()
    b2b_def_eff = _extract_learned_b2b_def_effect(unified_goal_pipe)

    X_home = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
    X_away = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
    X_tot = features.get_total_feature_matrix(slate)[model.TOTAL_TRAIN_COLS].copy()

    Xh_u = X_home.copy()
    Xh_u["is_home"] = 1.0
    Xa_u = X_away.copy()
    Xa_u["is_home"] = 0.0
    X_diff = (X_home - X_away)[model.ML_DIFF_COLS].astype(float)

    raw_lam_h = unified_goal_pipe.predict(Xh_u)
    raw_lam_a = unified_goal_pipe.predict(Xa_u)
    raw_lam_t = model_total.predict(X_tot)
    p_logit_ml = model_ml.predict_proba(X_diff)[:, 1]

    b2b_teams: Dict[str, bool] = {}
    for _, r in slate.iterrows():
        b2b_teams[str(r["home_team"])] = bool(float(r.get("home_is_b2b", 0.0)) >= 0.5)
        b2b_teams[str(r["away_team"])] = bool(float(r.get("away_is_b2b", 0.0)) >= 0.5)

    inj_report = injuries.compute_team_injury_report(target_date_et, b2b_teams=b2b_teams)
    goalie_map = goalies.resolve_slate_goalies(
        slate,
        target_date_et,
        inj_report,
        use_dailyfaceoff=use_dailyfaceoff,
        model_b2b_def_effect=b2b_def_eff,
    )

    w_log = cal["w_logit_ml"]
    t_a, t_b = cal["temp_a"], cal["temp_b"]
    tau, eps = cal["tau_tie_pull"], cal["eps_empty_net"]
    tot_w_sum = cal.get("tot_w_sum", 0.0)
    tot_disp = cal.get("tot_disp", 1.0)
    proj_rows: List[Dict[str, Any]] = []

    for idx, row in slate.iterrows():
        home, away = str(row["home_team"]), str(row["away_team"])
        h_inj, a_inj = inj_report.get(home, {}), inj_report.get(away, {})
        h_g, a_g = goalie_map.get(home, {}), goalie_map.get(away, {})

        h_off_loss = float(h_inj.get("off_loss", 0.0))
        h_def_loss = float(h_inj.get("def_loss", 0.0))
        a_off_loss = float(a_inj.get("off_loss", 0.0))
        a_def_loss = float(a_inj.get("def_loss", 0.0))

        h_goalie_adj = float(h_g.get("goalie_ga_adj", 0.0))
        a_goalie_adj = float(a_g.get("goalie_ga_adj", 0.0))
        h_goalie_adj_raw = float(h_g.get("goalie_ga_adj_raw", h_goalie_adj))
        a_goalie_adj_raw = float(a_g.get("goalie_ga_adj_raw", a_goalie_adj))

        rh_base, ra_base = float(raw_lam_h[idx]), float(raw_lam_a[idx])
        lam_sum = rh_base + ra_base
        cal_diff = cal["margin_intercept"] + cal["margin_slope"] * (rh_base - ra_base)
        cal_h_base = float(np.clip(0.5 * (lam_sum + cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
        cal_a_base = float(np.clip(0.5 * (lam_sum - cal_diff), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))

        lam_h_init = float(
            np.clip(cal_h_base - h_off_loss + a_def_loss + a_goalie_adj, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        )
        lam_a_init = float(
            np.clip(cal_a_base - a_off_loss + h_def_loss + h_goalie_adj, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        )

        raw_tot_blend = (1.0 - tot_w_sum) * float(raw_lam_t[idx]) + tot_w_sum * lam_sum
        lam_t = float(
            np.clip(
                raw_tot_blend
                + cal["tot_mean_shift"]
                - 0.70 * (h_off_loss + a_off_loss)
                + 0.80 * (h_def_loss + a_def_loss)
                + 0.75 * (h_goalie_adj_raw + a_goalie_adj_raw),
                3.50,
                9.50,
            )
        )

        base_grid = build_poisson_grid(cal_h_base, cal_a_base, tau_tie=tau, eps_en=eps)
        adj_grid_raw = build_poisson_grid(lam_h_init, lam_a_init, tau_tie=tau, eps_en=eps)

        raw_blend = float(np.clip(w_log * float(p_logit_ml[idx]) + (1.0 - w_log) * base_grid["home_win_prob"], 0.01, 0.99))
        temp_cal_prob = float(np.clip(expit(t_a + t_b * logit(raw_blend)), 0.02, 0.98))

        p_base_c = float(np.clip(base_grid["home_win_prob"], 0.02, 0.98))
        p_adj_c = float(np.clip(adj_grid_raw["home_win_prob"], 0.02, 0.98))
        blended_home_ml = float(np.clip(expit(logit(temp_cal_prob) + float(logit(p_adj_c) - logit(p_base_c))), 0.02, 0.98))

        lam_h, lam_a, coherent_grid = _solve_coherent_lambdas(
            lam_h_init, lam_a_init, blended_home_ml, tau=tau, eps=eps
        )
        mkt = _evaluate_matchup_markets(
            row, lam_h, lam_a, lam_t, coherent_grid, cal["tot_platt_a"], cal["tot_platt_b"], tot_disp=tot_disp
        )

        a_st = str(a_g.get("goalie_status") or "Projected")
        h_st = str(h_g.get("goalie_status") or "Projected")
        a_ready = int(a_st in ("Confirmed", "Likely"))
        h_ready = int(h_st in ("Confirmed", "Likely"))

        proj_rows.append(
            {
                "game_id": str(row["game_id"]),
                "game_date_et": str(row["game_date_et"]),
                "commence_time_utc": str(row.get("commence_time_utc") or ""),
                "commence_time_ct": str(row.get("commence_time_ct") or "TBD CT"),
                "game_state": str(row.get("game_state") or "pre"),
                "status_desc": str(row.get("status_desc") or ""),
                "home_score": espn_client.safe_int(row.get("home_score")),
                "away_score": espn_client.safe_int(row.get("away_score")),
                "is_so": espn_client.safe_int(row.get("is_so")) or 0,
                "is_ot_so": espn_client.safe_int(row.get("is_ot_so")) or 0,
                "away_team": away,
                "home_team": home,
                "odds_provider": str(row.get("odds_provider") or ""),
                "away_goalie": str(a_g.get("goalie_short") or "TBD"),
                "away_goalie_status": a_st,
                "away_goalie_icon": str(a_g.get("status_icon") or "🔄"),
                "away_goalie_ready": a_ready,
                "away_goalie_sv": float(a_g.get("goalie_sv_pct", 0.902)),
                "away_goalie_gsax": float(a_g.get("goalie_gsax_60", 0.0)),
                "away_goalie_adj": a_goalie_adj,
                "away_goalie_adj_raw": a_goalie_adj_raw,
                "home_goalie": str(h_g.get("goalie_short") or "TBD"),
                "home_goalie_status": h_st,
                "home_goalie_icon": str(h_g.get("status_icon") or "🔄"),
                "home_goalie_ready": h_ready,
                "home_goalie_sv": float(h_g.get("goalie_sv_pct", 0.902)),
                "home_goalie_gsax": float(h_g.get("goalie_gsax_60", 0.0)),
                "home_goalie_adj": h_goalie_adj,
                "home_goalie_adj_raw": h_goalie_adj_raw,
                "goalies_ready": int(a_ready == 1 and h_ready == 1),
                "raw_lambda_home": round(rh_base, 3),
                "raw_lambda_away": round(ra_base, 3),
                "raw_lambda_total": round(raw_tot_blend, 3),
                "home_inj_off": round(h_off_loss, 3),
                "home_inj_def": round(h_def_loss, 3),
                "away_inj_off": round(a_off_loss, 3),
                "away_inj_def": round(a_def_loss, 3),
                "home_is_b2b": int(float(row.get("home_is_b2b", 0.0)) >= 0.5),
                "away_is_b2b": int(float(row.get("away_is_b2b", 0.0)) >= 0.5),
                "home_sv_pct_10g": round(float(row.get("home_sv_pct_10g", 0.900)), 4),
                "away_sv_pct_10g": round(float(row.get("away_sv_pct_10g", 0.900)), 4),
                "home_xg_pct_5v5": round(float(row.get("home_xg_pct_5v5", 0.500)), 4),
                "away_xg_pct_5v5": round(float(row.get("away_xg_pct_5v5", 0.500)), 4),
                "home_shot_share": round(float(row.get("home_shot_share_side", 0.500)), 4),
                "away_shot_share": round(float(row.get("away_shot_share_side", 0.500)), 4),
                **mkt,
            }
        )

    out_df = pd.DataFrame(proj_rows)
    return _apply_daily_heat_cap(out_df), inj_report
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

import config
import espn_client

FORWARD_LOG_COLUMNS = [
    "game_id",
    "regime",
    "game_date_et",
    "commence_time_utc",
    "commence_time_ct",
    "logged_utc",
    "logged_game_state",
    "away_team",
    "home_team",
    "odds_provider",
    "lambda_home",
    "lambda_away",
    "lambda_total",
    "raw_home_win_prob",
    "raw_away_win_prob",
    "raw_home_pl_prob",
    "raw_away_pl_prob",
    "raw_over_prob",
    "raw_under_prob",
    "mkt_home_nv",
    "mkt_home_pl_nv",
    "mkt_over_nv",
    "home_win_prob",
    "away_win_prob",
    "home_pl_prob",
    "away_pl_prob",
    "over_prob",
    "under_prob",
    "home_ml",
    "away_ml",
    "home_spread",
    "away_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "ml_pick",
    "ml_team",
    "ml_side",
    "ml_odds",
    "ml_prob",
    "ml_imp_prob",
    "ml_ev",
    "ml_sweet",
    "ml_stake",
    "pl_pick",
    "pl_team",
    "pl_side",
    "pl_line",
    "pl_odds",
    "pl_prob",
    "pl_imp_prob",
    "pl_ev",
    "pl_sweet",
    "pl_stake",
    "total_pick",
    "total_side",
    "total_odds",
    "total_prob",
    "total_imp_prob",
    "total_ev",
    "total_sweet",
    "total_stake",
    "ml_entry_utc",
    "ml_entry_side",
    "ml_entry_odds",
    "ml_entry_nv",
    "ml_entry_stake",
    "pl_entry_utc",
    "pl_entry_side",
    "pl_entry_line",
    "pl_entry_odds",
    "pl_entry_nv",
    "pl_entry_stake",
    "total_entry_utc",
    "total_entry_side",
    "total_entry_line",
    "total_entry_odds",
    "total_entry_nv",
    "total_entry_stake",
    "ml_clv_prob",
    "pl_clv_prob",
    "total_clv_prob",
    "final_state",
    "home_score",
    "away_score",
    "home_reg_goals",
    "away_reg_goals",
    "is_ot_so",
    "ml_result",
    "ml_risk",
    "ml_pnl",
    "pl_result",
    "pl_risk",
    "pl_pnl",
    "total_result",
    "total_risk",
    "total_pnl",
]

SNAPSHOT_COLUMNS = [
    "snapshot_utc",
    "game_id",
    "game_date_et",
    "away_team",
    "home_team",
    "odds_provider",
    "away_goalie",
    "away_goalie_status",
    "home_goalie",
    "home_goalie_status",
    "home_ml",
    "away_ml",
    "home_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "raw_home_win_prob",
    "home_win_prob",
    "mkt_home_nv",
    "raw_over_prob",
    "over_prob",
    "mkt_over_nv",
    "ml_pick",
    "ml_stake",
    "ml_ev",
    "pl_pick",
    "pl_stake",
    "pl_ev",
    "total_pick",
    "total_stake",
    "total_ev",
]

_SNAPSHOT_DIFF_KEYS = (
    "home_ml",
    "away_ml",
    "home_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "away_goalie",
    "home_goalie",
    "ml_pick",
    "pl_pick",
    "total_pick",
)

_ML_ENTRY_COLS = ("ml_entry_utc", "ml_entry_side", "ml_entry_odds", "ml_entry_nv", "ml_entry_stake")
_PL_ENTRY_COLS = ("pl_entry_utc", "pl_entry_side", "pl_entry_line", "pl_entry_odds", "pl_entry_nv", "pl_entry_stake")
_TOT_ENTRY_COLS = ("total_entry_utc", "total_entry_side", "total_entry_line", "total_entry_odds", "total_entry_nv", "total_entry_stake")


def _imp_prob(odds: Any) -> Optional[float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return None
    if parsed < 0:
        return abs(parsed) / (abs(parsed) + 100.0)
    return 100.0 / (parsed + 100.0)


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
    result: str, odds: Optional[int], stake: Optional[float] = None
) -> Tuple[float, float]:
    """
    Compute Unit Risk and Net P&L:
    - v19+ Kelly stake (>0): risk exact stake units to win stake * b.
    - Legacy (stake missing/0): risk |odds|/100 to win +1.00u on favs; risk 1.00u on dogs.
    """
    if result not in ("W", "L", "P"):
        return (0.0, 0.0)
    parsed_odds = espn_client.parse_american_odds(odds)
    if parsed_odds is None:
        parsed_odds = -110

    b = (100.0 / abs(parsed_odds)) if parsed_odds < 0 else (parsed_odds / 100.0)
    st_val = espn_client.safe_float(stake)
    if st_val is not None and st_val > 0.0:
        risk = st_val
        win_profit = st_val * b
    elif parsed_odds < 0:
        risk = abs(parsed_odds) / 100.0
        win_profit = 1.0
    else:
        risk = 1.0
        win_profit = parsed_odds / 100.0

    if result == "W":
        return (round(risk, 4), round(win_profit, 4))
    if result == "L":
        return (round(risk, 4), round(-risk, 4))
    return (round(risk, 4), 0.0)


def _has_entry(rec: Dict[str, Any], side_col: str) -> bool:
    return bool(espn_client.clean_str(rec.get(side_col)))


def _flip_side(side: str) -> str:
    s = espn_client.clean_str(side).lower()
    if s == "home":
        return "away"
    if s == "away":
        return "home"
    return s


def _update_entry_freeze(
    rec: Dict[str, Any],
    prev: Optional[Dict[str, Any]],
    now_utc: str,
    swapped: bool,
) -> None:
    """Preserve first-triggered entry odds/stakes across pre-tip refreshes for true CLV."""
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

    # Freeze ML entry first time a pre-tip ML bet qualifies
    if not _has_entry(rec, "ml_entry_side") and (espn_client.clean_str(rec.get("ml_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("ml_side")).lower()
        h_nv, a_nv = _novig_pair(rec.get("home_ml"), rec.get("away_ml"))
        entry_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        rec["ml_entry_utc"] = now_utc
        rec["ml_entry_side"] = side
        rec["ml_entry_odds"] = espn_client.parse_american_odds(rec.get("ml_odds"))
        rec["ml_entry_nv"] = entry_nv
        rec["ml_entry_stake"] = espn_client.safe_float(rec.get("ml_stake"))

    # Freeze PL entry first time a pre-tip PL bet qualifies
    if not _has_entry(rec, "pl_entry_side") and (espn_client.clean_str(rec.get("pl_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("pl_side")).lower()
        h_nv, a_nv = _novig_pair(rec.get("home_spread_odds"), rec.get("away_spread_odds"))
        entry_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        rec["pl_entry_utc"] = now_utc
        rec["pl_entry_side"] = side
        rec["pl_entry_line"] = espn_client.safe_float(rec.get("pl_line"))
        rec["pl_entry_odds"] = espn_client.parse_american_odds(rec.get("pl_odds"))
        rec["pl_entry_nv"] = entry_nv
        rec["pl_entry_stake"] = espn_client.safe_float(rec.get("pl_stake"))

    # Freeze Total entry first time a pre-tip Total bet qualifies
    if not _has_entry(rec, "total_entry_side") and (espn_client.clean_str(rec.get("total_pick")) or "PASS") != "PASS":
        side = espn_client.clean_str(rec.get("total_side")).upper()
        o_nv, u_nv = _novig_pair(rec.get("over_odds"), rec.get("under_odds"))
        entry_nv = o_nv if side == "OVER" else (u_nv if side == "UNDER" else None)
        rec["total_entry_utc"] = now_utc
        rec["total_entry_side"] = side
        rec["total_entry_line"] = espn_client.safe_float(rec.get("total_line"))
        rec["total_entry_odds"] = espn_client.parse_american_odds(rec.get("total_odds"))
        rec["total_entry_nv"] = entry_nv
        rec["total_entry_stake"] = espn_client.safe_float(rec.get("total_stake"))


def _compute_row_clv(row: Dict[str, Any]) -> None:
    """Compute exact probability CLV = close_novig_prob - entry_novig_prob (same line only)."""
    if _has_entry(row, "ml_entry_side"):
        side = espn_client.clean_str(row.get("ml_entry_side")).lower()
        e_nv = espn_client.safe_float(row.get("ml_entry_nv"))
        h_nv, a_nv = _novig_pair(row.get("home_ml"), row.get("away_ml"))
        c_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        if e_nv is not None and c_nv is not None:
            row["ml_clv_prob"] = round(c_nv - e_nv, 4)

    if _has_entry(row, "pl_entry_side"):
        side = espn_client.clean_str(row.get("pl_entry_side")).lower()
        e_nv = espn_client.safe_float(row.get("pl_entry_nv"))
        e_ln = espn_client.safe_float(row.get("pl_entry_line"))
        c_ln = espn_client.safe_float(row.get("home_spread") if side == "home" else row.get("away_spread"))
        h_nv, a_nv = _novig_pair(row.get("home_spread_odds"), row.get("away_spread_odds"))
        c_nv = h_nv if side == "home" else (a_nv if side == "away" else None)
        if e_nv is not None and c_nv is not None and e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            row["pl_clv_prob"] = round(c_nv - e_nv, 4)

    if _has_entry(row, "total_entry_side"):
        side = espn_client.clean_str(row.get("total_entry_side")).upper()
        e_nv = espn_client.safe_float(row.get("total_entry_nv"))
        e_ln = espn_client.safe_float(row.get("total_entry_line"))
        c_ln = espn_client.safe_float(row.get("total_line"))
        o_nv, u_nv = _novig_pair(row.get("over_odds"), row.get("under_odds"))
        c_nv = o_nv if side == "OVER" else (u_nv if side == "UNDER" else None)
        if e_nv is not None and c_nv is not None and e_ln is not None and c_ln is not None and abs(e_ln - c_ln) < 1e-6:
            row["total_clv_prob"] = round(c_nv - e_nv, 4)


def _append_odds_snapshots(proj_df: pd.DataFrame, now_utc: str) -> None:
    """Append compact pre-tip odds/goalie/model snapshots only when odds, goalies, or picks change."""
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
        changed = prev is None
        if not changed and prev is not None:
            for k in _SNAPSHOT_DIFF_KEYS:
                if espn_client.clean_str(rec.get(k)) != espn_client.clean_str(prev.get(k)):
                    changed = True
                    break
        if changed:
            new_rows.append(rec)

    if new_rows:
        add_df = pd.DataFrame(new_rows)[SNAPSHOT_COLUMNS]
        combined = pd.concat([snaps[SNAPSHOT_COLUMNS], add_df], ignore_index=True) if not snaps.empty else add_df
        combined.to_csv(config.ODDS_SNAPSHOTS_CSV, index=False)


def _grade_row(row: Dict[str, Any], game_row: Dict[str, Any]) -> Dict[str, Any]:
    """Grade Moneyline, Puck Line, and Total picks on a completed ('post') NHL game."""
    state = espn_client.clean_str(game_row.get("game_state") or "pre").lower()
    row["final_state"] = state
    if state != "post":
        return row

    h_score = espn_client.safe_int(game_row.get("home_score"))
    a_score = espn_client.safe_int(game_row.get("away_score"))
    if h_score is None or a_score is None:
        return row

    h_reg = espn_client.safe_int(game_row.get("home_reg_goals"))
    a_reg = espn_client.safe_int(game_row.get("away_reg_goals"))

    row_home = espn_client.clean_str(row.get("home_team"))
    row_away = espn_client.clean_str(row.get("away_team"))
    g_home = espn_client.clean_str(game_row.get("home_team"))
    g_away = espn_client.clean_str(game_row.get("away_team"))
    swapped = bool(row_home and row_away and row_home == g_away and row_away == g_home)
    if swapped:
        h_score, a_score = a_score, h_score
        h_reg, a_reg = a_reg, h_reg

    row["home_score"] = h_score
    row["away_score"] = a_score
    row["home_reg_goals"] = h_reg
    row["away_reg_goals"] = a_reg
    row["is_ot_so"] = espn_client.safe_int(game_row.get("is_ot_so")) or 0

    eff_home_ml = game_row.get("away_ml") if swapped else game_row.get("home_ml")
    eff_away_ml = game_row.get("home_ml") if swapped else game_row.get("away_ml")
    eff_home_sp_odds = game_row.get("away_spread_odds") if swapped else game_row.get("home_spread_odds")
    eff_away_sp_odds = game_row.get("home_spread_odds") if swapped else game_row.get("away_spread_odds")

    _compute_row_clv(row)

    # 1. Moneyline Grading
    ml_pick = espn_client.clean_str(row.get("ml_pick")) or "PASS"
    if ml_pick != "PASS":
        ml_side = espn_client.clean_str(row.get("ml_side")).lower()
        ml_odds = espn_client.parse_american_odds(row.get("ml_odds"))
        if ml_odds is None:
            ml_odds = espn_client.parse_american_odds(eff_home_ml if ml_side == "home" else eff_away_ml)
            row["ml_odds"] = ml_odds
        res = "W" if ((ml_side == "home" and h_score > a_score) or (ml_side == "away" and a_score > h_score)) else ("L" if ml_side in ("home", "away") else "")
        if res:
            risk, pnl = _unit_risk_and_pnl(res, ml_odds, stake=row.get("ml_stake"))
            row["ml_result"], row["ml_risk"], row["ml_pnl"] = res, risk, pnl
    else:
        row["ml_result"], row["ml_risk"], row["ml_pnl"] = "PASS", 0.0, 0.0

    # 2. Puck Line Grading
    pl_pick = espn_client.clean_str(row.get("pl_pick")) or "PASS"
    if pl_pick != "PASS":
        pl_side = espn_client.clean_str(row.get("pl_side")).lower()
        pl_line = espn_client.safe_float(row.get("pl_line"))
        pl_odds = espn_client.parse_american_odds(row.get("pl_odds"))
        if pl_odds is None:
            pl_odds = espn_client.parse_american_odds(eff_home_sp_odds if pl_side == "home" else eff_away_sp_odds)
            row["pl_odds"] = pl_odds
        if pl_line is not None and pl_side in ("home", "away"):
            margin = (h_score - a_score) if pl_side == "home" else (a_score - h_score)
            adj = margin + pl_line
            res = "W" if adj > 1e-6 else ("L" if adj < -1e-6 else "P")
            risk, pnl = _unit_risk_and_pnl(res, pl_odds, stake=row.get("pl_stake"))
            row["pl_result"], row["pl_risk"], row["pl_pnl"] = res, risk, pnl
    else:
        row["pl_result"], row["pl_risk"], row["pl_pnl"] = "PASS", 0.0, 0.0

    # 3. Total Grading
    tot_pick = espn_client.clean_str(row.get("total_pick")) or "PASS"
    if tot_pick != "PASS":
        tot_side = espn_client.clean_str(row.get("total_side")).upper()
        tot_line = espn_client.safe_float(row.get("total_line"))
        tot_odds = espn_client.parse_american_odds(row.get("total_odds"))
        if tot_odds is None:
            tot_odds = espn_client.parse_american_odds(game_row.get("over_odds") if tot_side == "OVER" else game_row.get("under_odds"))
            row["total_odds"] = tot_odds
        if tot_line is not None and tot_side in ("OVER", "UNDER"):
            official_tot = float(h_score + a_score)
            if tot_side == "OVER":
                res = "W" if official_tot > tot_line + 1e-6 else ("L" if official_tot < tot_line - 1e-6 else "P")
            else:
                res = "W" if official_tot < tot_line - 1e-6 else ("L" if official_tot > tot_line + 1e-6 else "P")
            risk, pnl = _unit_risk_and_pnl(res, tot_odds, stake=row.get("total_stake"))
            row["total_result"], row["total_risk"], row["total_pnl"] = res, risk, pnl
    else:
        row["total_result"], row["total_risk"], row["total_pnl"] = "PASS", 0.0, 0.0

    return row


def update_forward_log(
    proj_df: pd.DataFrame,
    games_df: pd.DataFrame,
) -> pd.DataFrame:
    """Upsert today's pre-game projections (preserving frozen entry_*), log snapshots, & grade finals."""
    config.ensure_directories()
    existing = _load_forward_log()
    now_utc = datetime.now(timezone.utc).isoformat()

    log_map: Dict[str, Dict[str, Any]] = {}
    if not existing.empty:
        for _, r in existing.iterrows():
            gid = espn_client.clean_str(r["game_id"])
            if gid:
                log_map[gid] = r.to_dict()

    if proj_df is not None and not proj_df.empty:
        _append_odds_snapshots(proj_df, now_utc)
        for _, p in proj_df.iterrows():
            gid = espn_client.clean_str(p["game_id"])
            if not gid:
                continue
            if (espn_client.clean_str(p.get("game_state") or "pre").lower()) != "pre":
                continue

            prev = log_map.get(gid)
            rec: Dict[str, Any] = {col: pd.NA for col in FORWARD_LOG_COLUMNS}
            for col in FORWARD_LOG_COLUMNS:
                if col in p.index:
                    rec[col] = p[col]
            rec["regime"] = espn_client.clean_str(rec.get("regime")) or config.REGIME_VERSION
            rec["logged_utc"] = now_utc
            rec["logged_game_state"] = "pre"
            rec["final_state"] = "pre"

            swapped = False
            if prev:
                swapped = bool(
                    espn_client.clean_str(prev.get("home_team")) == espn_client.clean_str(rec.get("away_team"))
                    and espn_client.clean_str(prev.get("away_team")) == espn_client.clean_str(rec.get("home_team"))
                )
            _update_entry_freeze(rec, prev, now_utc, swapped)
            _compute_row_clv(rec)
            log_map[gid] = rec

    games_index: Dict[str, Dict[str, Any]] = {}
    if games_df is not None and not games_df.empty:
        for _, g in games_df.iterrows():
            gid = espn_client.clean_str(g["game_id"])
            if gid:
                games_index[gid] = g.to_dict()

    for gid, rec in list(log_map.items()):
        g_row = games_index.get(gid)
        if g_row:
            log_map[gid] = _grade_row(rec, g_row)

    if not log_map:
        out_df = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
        out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
        return out_df

    out_df = pd.DataFrame(list(log_map.values()))
    for col in FORWARD_LOG_COLUMNS:
        if col not in out_df.columns:
            out_df[col] = pd.NA
    out_df = out_df[FORWARD_LOG_COLUMNS].copy()
    out_df = out_df.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    out_df.to_csv(config.FORWARD_LOG_CSV, index=False)
    return out_df


def _summarize_market(df: pd.DataFrame, res_col: str, risk_col: str, pnl_col: str) -> Dict[str, Any]:
    if df.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    sub = df[df[res_col].isin(["W", "L", "P"])].copy()
    if sub.empty:
        return {"w": 0, "l": 0, "p": 0, "win_pct": 0.0, "pnl": 0.0, "risk": 0.0, "roi": 0.0}
    w = int((sub[res_col] == "W").sum())
    l = int((sub[res_col] == "L").sum())
    p = int((sub[res_col] == "P").sum())
    dec = w + l
    pnl = float(pd.to_numeric(sub[pnl_col], errors="coerce").fillna(0.0).sum())
    risk = float(pd.to_numeric(sub[risk_col], errors="coerce").fillna(0.0).sum())
    return {
        "w": w,
        "l": l,
        "p": p,
        "win_pct": round((100.0 * w / dec) if dec > 0 else 0.0, 1),
        "pnl": round(pnl, 2),
        "risk": round(risk, 2),
        "roi": round((100.0 * pnl / risk) if risk > 0 else 0.0, 1),
    }


def _bce(y_list: List[int], p_list: List[float]) -> Optional[float]:
    if not y_list or len(y_list) != len(p_list):
        return None
    y = np.array(y_list, dtype=float)
    p = np.clip(np.array(p_list, dtype=float), 0.005, 0.995)
    return round(float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))), 4)


def compute_closing_line_audit(log_df: pd.DataFrame) -> Dict[str, Any]:
    """Compare Model Raw vs Market No-Vig vs Shrunk LogLoss & summarize CLV across graded games."""
    out: Dict[str, Any] = {
        "ml_n": 0,
        "ml_market_ll": None,
        "ml_posted_ll": None,
        "ml_raw_ll": None,
        "ml_raw_n": 0,
        "tot_n": 0,
        "tot_market_ll": None,
        "tot_posted_ll": None,
        "tot_raw_ll": None,
        "tot_raw_n": 0,
        "clv_n": 0,
        "avg_clv_pp": None,
        "beat_close_pct": None,
    }
    if log_df is None or log_df.empty:
        return out

    graded = log_df[
        (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if graded.empty:
        return out

    y_ml: List[int] = []
    p_mkt_ml: List[float] = []
    p_post_ml: List[float] = []
    y_ml_r: List[int] = []
    p_raw_ml: List[float] = []

    y_t: List[int] = []
    p_mkt_t: List[float] = []
    p_post_t: List[float] = []
    y_t_r: List[int] = []
    p_raw_t: List[float] = []

    clvs: List[float] = []
    for _, r in graded.iterrows():
        hs = espn_client.safe_int(r.get("home_score"))
        as_ = espn_client.safe_int(r.get("away_score"))
        if hs is not None and as_ is not None and hs != as_:
            hw = 1 if hs > as_ else 0
            h_nv, _ = _novig_pair(r.get("home_ml"), r.get("away_ml"))
            if h_nv is None:
                h_nv = espn_client.safe_float(r.get("mkt_home_nv"))
            hp = espn_client.safe_float(r.get("home_win_prob"))
            hr = espn_client.safe_float(r.get("raw_home_win_prob"))
            if h_nv is not None and hp is not None:
                y_ml.append(hw)
                p_mkt_ml.append(h_nv)
                p_post_ml.append(hp)
            if hr is not None:
                y_ml_r.append(hw)
                p_raw_ml.append(hr)

        tot_ln = espn_client.safe_float(r.get("total_line"))
        if hs is not None and as_ is not None and tot_ln is not None and abs((hs + as_) - tot_ln) > 1e-6:
            ov = 1 if (hs + as_) > tot_ln else 0
            o_nv, _ = _novig_pair(r.get("over_odds"), r.get("under_odds"))
            if o_nv is None:
                o_nv = espn_client.safe_float(r.get("mkt_over_nv"))
            op = espn_client.safe_float(r.get("over_prob"))
            orr = espn_client.safe_float(r.get("raw_over_prob"))
            if o_nv is not None and op is not None:
                y_t.append(ov)
                p_mkt_t.append(o_nv)
                p_post_t.append(op)
            if orr is not None:
                y_t_r.append(ov)
                p_raw_t.append(orr)

        for cc in ("ml_clv_prob", "pl_clv_prob", "total_clv_prob"):
            cv = espn_client.safe_float(r.get(cc))
            if cv is not None:
                clvs.append(cv)

    out["ml_n"] = len(y_ml)
    out["ml_market_ll"] = _bce(y_ml, p_mkt_ml)
    out["ml_posted_ll"] = _bce(y_ml, p_post_ml)
    out["ml_raw_n"] = len(y_ml_r)
    out["ml_raw_ll"] = _bce(y_ml_r, p_raw_ml)

    out["tot_n"] = len(y_t)
    out["tot_market_ll"] = _bce(y_t, p_mkt_t)
    out["tot_posted_ll"] = _bce(y_t, p_post_t)
    out["tot_raw_n"] = len(y_t_r)
    out["tot_raw_ll"] = _bce(y_t_r, p_raw_t)

    if clvs:
        arr = np.array(clvs, dtype=float)
        out["clv_n"] = int(len(arr))
        out["avg_clv_pp"] = round(float(arr.mean() * 100.0), 2)
        out["beat_close_pct"] = round(float((arr > 0.0).mean() * 100.0), 1)
    return out


def compute_daily_pnl_series(log_df: pd.DataFrame) -> List[Dict[str, Any]]:
    if log_df is None or log_df.empty:
        return []
    graded = log_df[
        (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if graded.empty:
        return []
    graded["row_pnl"] = (
        pd.to_numeric(graded["ml_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["pl_pnl"], errors="coerce").fillna(0.0)
        + pd.to_numeric(graded["total_pnl"], errors="coerce").fillna(0.0)
    )
    by_day = graded.groupby("game_date_et", as_index=False)["row_pnl"].sum().sort_values("game_date_et")
    cum = 0.0
    series: List[Dict[str, Any]] = []
    for _, r in by_day.iterrows():
        d_pnl = float(r["row_pnl"])
        cum += d_pnl
        series.append({"date_et": str(r["game_date_et"]), "daily_pnl": round(d_pnl, 2), "cum_pnl": round(cum, 2)})
    return series


def compute_performance_summary(
    log_df: pd.DataFrame, regime: Optional[str] = None
) -> Dict[str, Any]:
    if log_df is None or log_df.empty:
        graded = pd.DataFrame(columns=FORWARD_LOG_COLUMNS)
    else:
        graded = log_df[
            (log_df["logged_game_state"].astype(str).str.lower() == "pre")
            & (log_df["final_state"] == "post")
        ].copy()
        if regime is not None and "regime" in graded.columns:
            graded = graded[graded["regime"].astype(str) == str(regime)].copy()

    ml = _summarize_market(graded, "ml_result", "ml_risk", "ml_pnl")
    pl = _summarize_market(graded, "pl_result", "pl_risk", "pl_pnl")
    tot = _summarize_market(graded, "total_result", "total_risk", "total_pnl")

    sw_w = sw_l = sw_p = 0
    sw_pnl = sw_risk = 0.0
    for res_c, risk_c, pnl_c, sw_c in [
        ("ml_result", "ml_risk", "ml_pnl", "ml_sweet"),
        ("pl_result", "pl_risk", "pl_pnl", "pl_sweet"),
        ("total_result", "total_risk", "total_pnl", "total_sweet"),
    ]:
        if graded.empty:
            continue
        sub = graded[(pd.to_numeric(graded[sw_c], errors="coerce").fillna(0) == 1) & graded[res_c].isin(["W", "L", "P"])]
        if not sub.empty:
            sw_w += int((sub[res_c] == "W").sum())
            sw_l += int((sub[res_c] == "L").sum())
            sw_p += int((sub[res_c] == "P").sum())
            sw_pnl += float(pd.to_numeric(sub[pnl_c], errors="coerce").fillna(0.0).sum())
            sw_risk += float(pd.to_numeric(sub[risk_c], errors="coerce").fillna(0.0).sum())

    sw_dec = sw_w + sw_l
    sweet = {
        "w": sw_w,
        "l": sw_l,
        "p": sw_p,
        "win_pct": round((100.0 * sw_w / sw_dec) if sw_dec > 0 else 0.0, 1),
        "pnl": round(sw_pnl, 2),
        "risk": round(sw_risk, 2),
        "roi": round((100.0 * sw_pnl / sw_risk) if sw_risk > 0 else 0.0, 1),
    }

    all_w, all_l, all_p = ml["w"] + pl["w"] + tot["w"], ml["l"] + pl["l"] + tot["l"], ml["p"] + pl["p"] + tot["p"]
    all_dec = all_w + all_l
    all_pnl = round(ml["pnl"] + pl["pnl"] + tot["pnl"], 2)
    all_risk = round(ml["risk"] + pl["risk"] + tot["risk"], 2)
    combined = {
        "w": all_w,
        "l": all_l,
        "p": all_p,
        "win_pct": round((100.0 * all_w / all_dec) if all_dec > 0 else 0.0, 1),
        "pnl": all_pnl,
        "risk": all_risk,
        "roi": round((100.0 * all_pnl / all_risk) if all_risk > 0 else 0.0, 1),
    }

    side_mae = total_mae = None
    if not graded.empty:
        lam_h = pd.to_numeric(graded["lambda_home"], errors="coerce")
        lam_a = pd.to_numeric(graded["lambda_away"], errors="coerce")
        reg_h = pd.to_numeric(graded["home_reg_goals"], errors="coerce")
        reg_a = pd.to_numeric(graded["away_reg_goals"], errors="coerce")
        v_side = lam_h.notna() & lam_a.notna() & reg_h.notna() & reg_a.notna()
        if v_side.any():
            side_mae = round(float(np.concatenate([np.abs(lam_h[v_side] - reg_h[v_side]), np.abs(lam_a[v_side] - reg_a[v_side])]).mean()), 3)

        lam_t = pd.to_numeric(graded["lambda_total"], errors="coerce")
        hs = pd.to_numeric(graded["home_score"], errors="coerce")
        as_ = pd.to_numeric(graded["away_score"], errors="coerce")
        v_tot = lam_t.notna() & hs.notna() & as_.notna()
        if v_tot.any():
            total_mae = round(float(np.abs(lam_t[v_tot] - (hs[v_tot] + as_[v_tot])).mean()), 3)

    return {
        "n_graded_games": int(len(graded)),
        "ml": ml,
        "pl": pl,
        "total": tot,
        "sweet": sweet,
        "combined": combined,
        "live_side_mae": side_mae,
        "live_total_mae": total_mae,
    }
```


================================================================================
FILE: signals.py
================================================================================

```python
from __future__ import annotations

import json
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


def _clean_opt_str(val: Any) -> str:
    return espn_client.clean_str(val)


def _goalie_last(short_name: Any) -> str:
    s = _clean_opt_str(short_name)
    if not s:
        return "TBD"
    parts = s.split()
    return parts[-1] if parts else s


def _fmt_record_nba(s: Dict[str, Any]) -> str:
    return f"**{s['w']}W – {s['l']}L ({s['p']}P)**"


def _fmt_pnl_and_roi(pnl: float, roi: float) -> str:
    pnl_str = "0.00u" if abs(pnl) < 0.005 else (f"+{pnl:.2f}u" if pnl > 0 else f"{pnl:.2f}u")
    roi_str = "0.0%" if abs(roi) < 0.05 else (f"+{roi:.1f}%" if roi > 0 else f"{roi:.1f}%")
    return f"**{pnl_str}** ({roi_str})"


def _fmt_pct(val: float) -> str:
    return f"**{val:.1f}%**"


def _fmt_ev(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return ""
    pct = v * 100.0
    return f"+{pct:.1f}% EV" if pct >= 0 else f"{pct:.1f}% EV"


def _fmt_lean_ev(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return ""
    pct = v * 100.0
    return f"+{pct:.1f}%" if pct >= 0 else f"{pct:.1f}%"


def _ev_tier_icon(ev: float) -> str:
    if ev >= project.DIAMOND_TRUE_EV_MIN:
        return "💎"
    if ev >= project.SWEET_SPOT_TRUE_EV_MIN:
        return "⭐"
    if ev >= 0.05:
        return "🔥"
    return ""


def _ticket_risk_win(odds: Optional[int]) -> Tuple[float, float]:
    parsed = espn_client.parse_american_odds(odds)
    if parsed is None:
        return (1.10, 1.00)
    if parsed < 0:
        return (round(abs(parsed) / 100.0, 2), 1.00)
    return (1.00, round(parsed / 100.0, 2))


def _build_log_lookup(log_df: Optional[pd.DataFrame]) -> Dict[str, Dict[str, Any]]:
    lookup: Dict[str, Dict[str, Any]] = {}
    if log_df is None or log_df.empty:
        return lookup
    for _, r in log_df.iterrows():
        gid = _clean_opt_str(r.get("game_id"))
        if gid:
            lookup[gid] = r.to_dict()
    return lookup


def _count_slate_signals(proj_df: pd.DataFrame) -> Dict[str, int]:
    if proj_df is None or proj_df.empty:
        return {
            "games": 0,
            "pre": 0,
            "live": 0,
            "final": 0,
            "open_plays": 0,
            "open_sweet": 0,
            "open_leans": 0,
            "b2b": 0,
        }

    states = proj_df["game_state"].astype(str).str.lower()
    pre_df = proj_df[states == "pre"]
    pre_n = int(len(pre_df))
    live_n = int((states == "in").sum())
    final_n = int((states == "post").sum())

    open_plays = 0
    open_sweet = 0
    open_leans = 0
    if not pre_df.empty:
        ml_n = int((pre_df["ml_pick"].astype(str) != "PASS").sum())
        pl_n = int((pre_df["pl_pick"].astype(str) != "PASS").sum())
        tot_n = int((pre_df["total_pick"].astype(str) != "PASS").sum())
        open_plays = ml_n + pl_n + tot_n
        open_sweet = int(
            (pd.to_numeric(pre_df["ml_sweet"], errors="coerce").fillna(0) == 1).sum()
            + (pd.to_numeric(pre_df["pl_sweet"], errors="coerce").fillna(0) == 1).sum()
            + (pd.to_numeric(pre_df["total_sweet"], errors="coerce").fillna(0) == 1).sum()
        )
        for col in ("ml_lean", "pl_lean", "total_lean"):
            if col in pre_df.columns:
                open_leans += int(pre_df[col].apply(lambda x: bool(_clean_opt_str(x))).sum())

    b2b_n = int(
        (pd.to_numeric(proj_df["home_is_b2b"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["away_is_b2b"], errors="coerce").fillna(0) == 1).sum()
    )
    return {
        "games": len(proj_df),
        "pre": pre_n,
        "live": live_n,
        "final": final_n,
        "open_plays": open_plays,
        "open_sweet": open_sweet,
        "open_leans": open_leans,
        "b2b": b2b_n,
    }


def _compute_outright_winners(log_df: pd.DataFrame) -> Tuple[int, int, float]:
    """Calculate straight-up model winner accuracy across all completed pre-tip games."""
    if log_df is None or log_df.empty:
        return (0, 0, 0.0)
    graded = log_df[
        (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if graded.empty:
        return (0, 0, 0.0)

    w = 0
    l = 0
    for _, r in graded.iterrows():
        h_s = espn_client.safe_int(r.get("home_score"))
        a_s = espn_client.safe_int(r.get("away_score"))
        h_p = espn_client.safe_float(r.get("home_win_prob"))
        if h_s is None or a_s is None or h_p is None:
            continue
        act_winner = "home" if h_s > a_s else ("away" if a_s > h_s else "")
        mod_winner = "home" if h_p >= 0.50 else "away"
        if act_winner:
            if mod_winner == act_winner:
                w += 1
            else:
                l += 1
    decided = w + l
    pct = (100.0 * w / decided) if decided > 0 else 0.0
    return (w, l, round(pct, 1))


def _active_plays_summary(
    proj_df: pd.DataFrame,
    tomorrow_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    """Render an iPhone-scannable Action Card with exact Risk->Win units."""
    has_today_pre = (
        proj_df is not None
        and not proj_df.empty
        and (proj_df["game_state"].astype(str).str.lower() == "pre").any()
    )

    if has_today_pre:
        pool = proj_df[proj_df["game_state"].astype(str).str.lower() == "pre"]
        prefix_note = ""
    elif tomorrow_df is not None and not tomorrow_df.empty:
        pool = tomorrow_df
        prefix_note = "*(Today's games have started — showing **Tomorrow's Early Preview** edges)*\n"
    else:
        return ["- No open pre-game +EV plays remaining today."]

    plays: List[Tuple[float, float, str]] = []
    for _, r in pool.iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        tip = str(r.get("commence_time_ct") or "TBD CT")
        ag_nm = _goalie_last(r.get("away_goalie"))
        hg_nm = _goalie_last(r.get("home_goalie"))
        ag_ic = _clean_opt_str(r.get("away_goalie_icon"))
        hg_ic = _clean_opt_str(r.get("home_goalie_icon"))
        goalie_ctx = f"{ag_ic}{ag_nm}/{hg_ic}{hg_nm}"

        ml_pick = _clean_opt_str(r.get("ml_pick")) or "PASS"
        pl_pick = _clean_opt_str(r.get("pl_pick")) or "PASS"
        tot_pick = _clean_opt_str(r.get("total_pick")) or "PASS"

        if pl_pick != "PASS":
            ev = float(r.get("pl_ev") or 0.0)
            line_val = float(r.get("pl_line") or 0.0)
            cov_icon = "🛡️" if line_val > 0 else "⚔️"
            tier_icon = _ev_tier_icon(ev)
            risk_u, win_u = _ticket_risk_win(espn_client.parse_american_odds(r.get("pl_odds")))
            plays.append(
                (
                    ev,
                    risk_u,
                    f"- {cov_icon} **{pl_pick}** · **{_fmt_ev(ev)}** {tier_icon}<br>"
                    f"  *{matchup} ({tip})* · 🥅 {goalie_ctx} · `Risk {risk_u:.2f}u → +{win_u:.2f}u`",
                )
            )

        if tot_pick != "PASS":
            ev = float(r.get("total_ev") or 0.0)
            dir_icon = "🔺" if str(r.get("total_side") or "").upper() == "OVER" else "🔻"
            tier_icon = _ev_tier_icon(ev)
            risk_u, win_u = _ticket_risk_win(espn_client.parse_american_odds(r.get("total_odds")))
            plays.append(
                (
                    ev,
                    risk_u,
                    f"- {dir_icon} **{r['away_team']}/{r['home_team']} {tot_pick}** · **{_fmt_ev(ev)}** {tier_icon}<br>"
                    f"  *{matchup} ({tip})* · 🥅 {goalie_ctx} · `Risk {risk_u:.2f}u → +{win_u:.2f}u`",
                )
            )

        if ml_pick != "PASS":
            ev = float(r.get("ml_ev") or 0.0)
            odds_val = espn_client.parse_american_odds(r.get("ml_odds")) or 0
            dog_icon = "🐶" if odds_val > 0 else "👑"
            tier_icon = _ev_tier_icon(ev)
            risk_u, win_u = _ticket_risk_win(odds_val)
            plays.append(
                (
                    ev,
                    risk_u,
                    f"- {dog_icon} **{ml_pick}** · **{_fmt_ev(ev)}** {tier_icon}<br>"
                    f"  *{matchup} ({tip})* · 🥅 {goalie_ctx} · `Risk {risk_u:.2f}u → +{win_u:.2f}u`",
                )
            )

    if not plays:
        if has_today_pre:
            return ["- No open pre-game bets cleared our dual +EV gates — remaining slate is **PASS**."]
        return ["- All scheduled games today have started; no qualifying early plays for tomorrow yet."]

    plays.sort(key=lambda x: x[0], reverse=True)
    total_risk = sum(p[1] for p in plays)
    out = [prefix_note] if prefix_note else []
    out.extend(p[2] for p in plays)
    out.append(f"\n*Open Ticket Exposure: **{total_risk:.2f}u** across **{len(plays)}** qualifying play(s)*")
    return out


def _format_locked_picks_cell(
    logged_row: Optional[Dict[str, Any]],
    state: str,
) -> str:
    if logged_row is None:
        return "🔒 *Started (Unlogged)*"

    parts: List[str] = []
    for pick_c, res_c, ev_c in (
        ("pl_pick", "pl_result", "pl_ev"),
        ("total_pick", "total_result", "total_ev"),
        ("ml_pick", "ml_result", "ml_ev"),
    ):
        pick = _clean_opt_str(logged_row.get(pick_c)) or "PASS"
        if pick == "PASS":
            continue
        ev = espn_client.safe_float(logged_row.get(ev_c))
        ev_str = f" `{_fmt_ev(ev)}`" if ev is not None else ""
        if state == "post":
            res = _clean_opt_str(logged_row.get(res_c))
            icon = "✅" if res == "W" else ("❌" if res == "L" else ("➖" if res == "P" else "🔒"))
            parts.append(f"{icon} **{pick}**{ev_str}")
        else:
            parts.append(f"🔒 **{pick}**{ev_str}")

    return "<br>".join(parts) if parts else "🔒 *Pass (Locked)*"


def _mobile_slate_rows(
    proj_df: pd.DataFrame,
    log_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[str]:
    """Build a crisp 3-column mobile-friendly board: Matchup | Model vs Book | Plays & Leans."""
    if proj_df is None or proj_df.empty:
        return ["| No games scheduled | — | — |"]

    log_map = log_lookup or {}
    rows: List[str] = []

    for _, r in proj_df.iterrows():
        gid = _clean_opt_str(r.get("game_id"))
        state = str(r.get("game_state") or "pre").lower()
        is_locked = state in ("in", "post")
        logged = log_map.get(gid)

        if state == "post":
            a_sc = espn_client.safe_int(r.get("away_score"))
            h_sc = espn_client.safe_int(r.get("home_score"))
            if (espn_client.safe_int(r.get("is_so")) or 0) == 1:
                ot_str = " SO"
            elif (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1:
                ot_str = " OT"
            else:
                ot_str = ""
            status_str = f"🏁 {a_sc}–{h_sc}{ot_str}"
        elif state == "in":
            status_str = f"🔴 {r.get('status_desc') or 'LIVE'}"
        else:
            status_str = str(r.get("commence_time_ct") or "TBD CT")

        b2b_parts = []
        if int(r.get("away_is_b2b", 0)) == 1:
            b2b_parts.append(f"⚠️{r['away_team']}")
        if int(r.get("home_is_b2b", 0)) == 1:
            b2b_parts.append(f"⚠️{r['home_team']}")
        b2b_tag = f" · {' '.join(b2b_parts)} B2B" if b2b_parts else ""

        ag_icon = _clean_opt_str(r.get("away_goalie_icon"))
        hg_icon = _clean_opt_str(r.get("home_goalie_icon"))
        ag_nm = _goalie_last(r.get("away_goalie"))
        hg_nm = _goalie_last(r.get("home_goalie"))

        matchup_cell = (
            f"**{r['away_team']} @ {r['home_team']}**<br>"
            f"*{status_str}*{b2b_tag}<br>"
            f"🥅 {ag_icon}{ag_nm} / {hg_icon}{hg_nm}"
        )

        home_win_p = float(r.get("home_win_prob") or 0.50)
        away_win_p = float(r.get("away_win_prob") or 0.50)
        h_ml = espn_client.parse_american_odds(r.get("home_ml"))
        a_ml = espn_client.parse_american_odds(r.get("away_ml"))

        if home_win_p >= 0.50:
            proj_team = str(r["home_team"])
            proj_pct = round(home_win_p * 100)
            proj_odds = h_ml
        else:
            proj_team = str(r["away_team"])
            proj_pct = round(away_win_p * 100)
            proj_odds = a_ml

        proj_odds_str = project.format_american(proj_odds) if proj_odds is not None else "N/A"
        if proj_odds is None:
            proj_icon = "🏒"
        elif proj_odds < 0:
            proj_icon = "👑"
        else:
            proj_icon = "🐶"

        lam_t = float(r.get("lambda_total") or 6.0)
        book_tot = espn_client.safe_float(r.get("total_line"))
        if book_tot is not None:
            tot_line_str = f"Tot **{lam_t:.1f}** vs {book_tot:g}"
        else:
            tot_line_str = f"Tot **{lam_t:.1f}**"

        model_cell = f"{proj_icon} **{proj_team} {proj_pct}%** ({proj_odds_str})<br>{tot_line_str}"

        if is_locked:
            action_cell = _format_locked_picks_cell(logged, state)
        else:
            lines_col: List[str] = []

            pl_pick = _clean_opt_str(r.get("pl_pick")) or "PASS"
            pl_lean = _clean_opt_str(r.get("pl_lean"))
            if pl_pick != "PASS":
                ev = float(r.get("pl_ev") or 0.0)
                pl_line = float(r.get("pl_line") or 0.0)
                cov_icon = "🛡️" if pl_line > 0 else "⚔️"
                tier_icon = _ev_tier_icon(ev)
                lines_col.append(f"{cov_icon} **{pl_pick}** · `{_fmt_ev(ev)}` {tier_icon}".strip())
            elif pl_lean:
                lines_col.append(f"👀 *{pl_lean}* · `{_fmt_lean_ev(r.get('pl_lean_ev'))}`")

            tot_pick = _clean_opt_str(r.get("total_pick")) or "PASS"
            tot_lean = _clean_opt_str(r.get("total_lean"))
            if tot_pick != "PASS":
                ev = float(r.get("total_ev") or 0.0)
                dir_icon = "🔺" if str(r.get("total_side") or "").upper() == "OVER" else "🔻"
                tier_icon = _ev_tier_icon(ev)
                lines_col.append(f"{dir_icon} **{tot_pick}** · `{_fmt_ev(ev)}` {tier_icon}".strip())
            elif tot_lean:
                lines_col.append(f"👀 *{tot_lean}* · `{_fmt_lean_ev(r.get('total_lean_ev'))}`")

            ml_pick = _clean_opt_str(r.get("ml_pick")) or "PASS"
            ml_lean = _clean_opt_str(r.get("ml_lean"))
            if ml_pick != "PASS":
                ev = float(r.get("ml_ev") or 0.0)
                odds_val = espn_client.parse_american_odds(r.get("ml_odds")) or 0
                ml_icon = "🐶" if odds_val > 0 else "👑"
                tier_icon = _ev_tier_icon(ev)
                lines_col.append(f"{ml_icon} **{ml_pick}** · `{_fmt_ev(ev)}` {tier_icon}".strip())
            elif ml_lean:
                lines_col.append(f"👀 *{ml_lean}* · `{_fmt_lean_ev(r.get('ml_lean_ev'))}`")

            action_cell = "<br>".join(lines_col) if lines_col else "— *(Pass)*"

        rows.append(f"| {matchup_cell} | {model_cell} | {action_cell} |")

    return rows


def _previous_slate_mobile(log_df: pd.DataFrame, today_et: str) -> List[str]:
    lines: List[str] = []
    if log_df is None or log_df.empty:
        lines.append("### 📅 Previous Slate Results")
        lines.append("")
        lines.append("No completed prior logged slate yet.")
        return lines

    prev = log_df[
        (log_df["game_date_et"].astype(str) < str(today_et))
        & (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if prev.empty:
        lines.append("### 📅 Previous Slate Results")
        lines.append("")
        lines.append("No completed prior logged slate yet.")
        return lines

    last_date = str(prev["game_date_et"].max())
    slate = prev[prev["game_date_et"].astype(str) == last_date].copy()

    lines.append(f"### 📅 Previous Slate Results ({last_date})")
    lines.append("")
    lines.append("| Matchup | Final (Tot) | Graded Bets | Winner |")
    lines.append("| :--- | :---: | :--- | :---: |")

    slate_pnl = 0.0
    bw = bl = bp = 0
    for _, r in slate.iterrows():
        h_s = espn_client.safe_int(r.get("home_score")) or 0
        a_s = espn_client.safe_int(r.get("away_score")) or 0
        tot_g = h_s + a_s
        ot_str = " OT/SO" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
        score_str = f"{a_s}–{h_s}{ot_str} *({tot_g})*"

        bet_parts: List[str] = []
        for pick_c, res_c in (
            ("pl_pick", "pl_result"),
            ("total_pick", "total_result"),
            ("ml_pick", "ml_result"),
        ):
            pk = _clean_opt_str(r.get(pick_c)) or "PASS"
            rs = _clean_opt_str(r.get(res_c))
            if pk != "PASS" and rs in ("W", "L", "P"):
                icon = "✅" if rs == "W" else ("❌" if rs == "L" else "➖")
                bet_parts.append(f"{icon} **{pk}**")
                if rs == "W":
                    bw += 1
                elif rs == "L":
                    bl += 1
                else:
                    bp += 1
        bets_cell = "<br>".join(bet_parts) if bet_parts else "—"

        h_p = espn_client.safe_float(r.get("home_win_prob"))
        if h_p is not None and h_s != a_s:
            mod_winner = str(r["home_team"]) if h_p >= 0.50 else str(r["away_team"])
            act_winner = str(r["home_team"]) if h_s > a_s else str(r["away_team"])
            icon = "✅" if mod_winner == act_winner else "❌"
            win_cell = f"{icon} {mod_winner}"
        else:
            win_cell = "—"

        g_pnl = (
            (espn_client.safe_float(r.get("ml_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("pl_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("total_pnl")) or 0.0)
        )
        slate_pnl += g_pnl

        lines.append(f"| **{r['away_team']} @ {r['home_team']}** | {score_str} | {bets_cell} | {win_cell} |")

    pnl_sign = f"+{slate_pnl:.2f}u" if slate_pnl > 0 else f"{slate_pnl:.2f}u"
    rec_str = f"{bw}W–{bl}L" + (f"–{bp}P" if bp > 0 else "")
    lines.append("")
    lines.append(f"*(Slate Bets: **{rec_str} · {pnl_sign}** • Winner column tracks outright model picks across all games)*")
    return lines


def _format_team_injuries(
    team: str,
    rep: Dict[str, Any],
) -> Optional[str]:
    items = [
        x
        for x in (rep or {}).get("display_items", [])
        if float(x.get("total_impact", 0.0)) >= INJURY_DISPLAY_MIN
    ]
    dtd_items = (rep or {}).get("dtd_items", [])
    off_l = float((rep or {}).get("off_loss", 0.0))
    def_l = float((rep or {}).get("def_loss", 0.0))
    if not items and not dtd_items and off_l <= 0.0 and def_l <= 0.0:
        return None

    parts: List[str] = []
    for x in items:
        g_tag = " G" if str(x.get("position") or "").upper() == "G" else ""
        gp_val = x.get("games_missed")
        gp_tag = f" ({gp_val}GP)" if isinstance(gp_val, int) and gp_val < 100 else ""
        parts.append(f"{x['player_name']} (-{x['total_impact']:.2f}{g_tag}){gp_tag}")

    dtd_parts: List[str] = []
    for d in dtd_items:
        gp_val = d.get("games_missed")
        gp_tag = f" ({gp_val}GP)" if isinstance(gp_val, int) and gp_val < 100 else ""
        dtd_parts.append(f"{d['player_name']}{gp_tag}")

    cap_bits: List[str] = []
    if off_l > 0.0:
        cap_bits.append(f"-{off_l:.2f} Off")
    if def_l > 0.0:
        cap_bits.append(f"-{def_l:.2f} Def")
    cap_hdr = f" **[{', '.join(cap_bits)}]**" if cap_bits else ""

    segments: List[str] = []
    if parts:
        segments.append(", ".join(parts))
    if dtd_parts:
        segments.append(f"⚠️ *DTD Watch (unpenalized): {', '.join(dtd_parts)}*")

    body = " · ".join(segments)
    return f"**{team}**{cap_hdr}: {body}" if body else f"**{team}**{cap_hdr}"


def _injury_drawer_nba(
    proj_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
) -> List[str]:
    lines = [
        "<details>",
        "<summary><b>🚨 Active Line-Moving Injuries & DTD Watch</b></summary>",
        "",
    ]

    if proj_df is None or proj_df.empty or not inj_report:
        lines.append("No active lineup impacts.")
        lines.extend(["", "</details>"])
        return lines

    lines.append("| Matchup | Active Sidelined Impact |")
    lines.append("| :--- | :--- |")

    for _, r in proj_df.iterrows():
        a_team = str(r["away_team"])
        h_team = str(r["home_team"])
        matchup_str = f"**{a_team} @ {h_team}**"

        impact_parts: List[str] = []
        a_txt = _format_team_injuries(a_team, inj_report.get(a_team) or {})
        h_txt = _format_team_injuries(h_team, inj_report.get(h_team) or {})
        if a_txt:
            impact_parts.append(a_txt)
        if h_txt:
            impact_parts.append(h_txt)

        impact_str = "<br>".join(impact_parts) if impact_parts else "No Fresh Lineup Impacts"
        lines.append(f"| {matchup_str} | {impact_str} |")

    lines.extend(["", "</details>"])
    return lines


def _math_drawer_nba(proj_df: pd.DataFrame) -> List[str]:
    lines = [
        "<details>",
        "<summary><b>🔬 Full Model Math, Projections & Real Book Odds</b></summary>",
        "",
    ]
    if proj_df is None or proj_df.empty:
        lines.append("No matchups scheduled.")
        lines.extend(["", "</details>"])
        return lines

    lines.append(
        "| Matchup | Proj Score (Reg) | Model Total (Final) | Book Total | Total Edge | Model Spread | Book PL | Book ML (A/H) | Home Win % | Goalies (Away vs Home) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for _, r in proj_df.iterrows():
        a_team = str(r["away_team"])
        h_team = str(r["home_team"])
        lam_a = float(r["lambda_away"])
        lam_h = float(r["lambda_home"])
        lam_t = float(r["lambda_total"])
        score_str = f"{lam_a:.1f} - {lam_h:.1f}"

        book_tot = espn_client.safe_float(r.get("total_line"))
        book_tot_str = f"{book_tot:g}" if book_tot is not None else "N/A"
        if book_tot is not None:
            t_edge = lam_t - book_tot
            t_edge_str = f"**{'Over' if t_edge >= 0 else 'Under'} {t_edge:+.1f}**"
        else:
            t_edge_str = "—"

        model_home_spread = lam_a - lam_h
        model_pl_str = f"{h_team} {model_home_spread:+.1f}"

        book_spread = espn_client.safe_float(r.get("home_spread"))
        if book_spread is not None:
            book_pl_str = f"{h_team} {book_spread:+g}"
        else:
            book_pl_str = "—"

        a_ml_str = project.format_american(espn_client.parse_american_odds(r.get("away_ml")))
        h_ml_str = project.format_american(espn_client.parse_american_odds(r.get("home_ml")))
        book_ml_str = f"`{a_team} {a_ml_str} / {h_team} {h_ml_str}`"

        h_win_pct = f"{float(r['home_win_prob']) * 100:.1f}%"

        ag_str = f"{_clean_opt_str(r.get('away_goalie_icon'))}{_clean_opt_str(r.get('away_goalie'))}"
        hg_str = f"{_clean_opt_str(r.get('home_goalie_icon'))}{_clean_opt_str(r.get('home_goalie'))}"
        goalie_col = f"{ag_str} vs {hg_str}"

        lines.append(
            f"| **{a_team} @ {h_team}** | {score_str} | {lam_t:.1f} | {book_tot_str} | {t_edge_str} | {model_pl_str} | {book_pl_str} | {book_ml_str} | {h_win_pct} | {goalie_col} |"
        )

    lines.extend(["", "</details>"])
    return lines


def _validation_drawer(meta: Dict[str, Any], log_df: pd.DataFrame) -> List[str]:
    lines = [
        "<details>",
        "<summary><b>🧪 Model Validation, Calibration Audit & P&L Curve</b></summary>",
        "",
    ]

    val = meta.get("validation") or {}
    cal = meta.get("calibration") or {}

    if val:
        lines.append("### Unseen Out-of-Sample Walk-Forward Backtest (Real Historical NHL Games)")
        lines.append("")
        lines.append("| Validation Metric | Result |")
        lines.append("| :--- | :--- |")
        lines.append(f"| Unseen Holdout Sample | {val.get('oof_games', 0):,} Games ({meta.get('date_min', '')} to {meta.get('date_max', '')}) |")
        lines.append(f"| Moneyline Accuracy / Brier / LogLoss | **{val.get('ml_accuracy_pct', 0.0)}%** · Brier {val.get('ml_brier', 0.0)} · LogLoss {val.get('ml_log_loss', 0.0)} |")
        lines.append(f"| Totals (O/U 5.5) Accuracy | **{val.get('ou55_accuracy_pct', 0.0)}%** |")
        lines.append(
            f"| Goalie-Pull Calibration (τ={cal.get('tau_tie_pull', 0.0)}, ε={cal.get('eps_empty_net', 0.0)}) | "
            f"OT/SO: {cal.get('cal_ot_so_pct', 0.0)}% vs {cal.get('obs_ot_so_pct', 0.0)}% actual · "
            f"2+ Margin: {cal.get('cal_2plus_margin_pct', 0.0)}% vs {cal.get('obs_2plus_margin_pct', 0.0)}% actual |"
        )
        lines.append("")

        buckets = val.get("ml_buckets") or []
        if buckets:
            lines.append("**Home Win Probability Calibration (Unseen OOF):**")
            lines.append("")
            lines.append("| Pred Prob Bucket | Games | Model Avg Win% | Actual Win% |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for b in buckets:
                lines.append(f"| {b['bucket']} | {b['n']} | {b['pred_win_pct']}% | {b['actual_win_pct']}% |")
            lines.append("")

        ou_cal = val.get("ou_calibration") or []
        if ou_cal:
            lines.append("**Totals O/U Calibration (Unseen OOF):**")
            lines.append("")
            lines.append("| Book Line | Model Avg Over% | Actual Over% | O/U Accuracy |")
            lines.append("| :--- | :--- | :--- | :--- |")
            for o in ou_cal:
                lines.append(
                    f"| {o['line']} | {o['pred_over_pct']}% | {o['actual_over_pct']}% | {o['acc_pct']}% |"
                )
            lines.append("")

    pnl_series = forward_log.compute_daily_pnl_series(log_df)
    if len(pnl_series) >= 2:
        x_labels = ", ".join(f'"{p["date_et"][5:]}"' for p in pnl_series[-20:])
        y_vals = ", ".join(f"{p['cum_pnl']:.2f}" for p in pnl_series[-20:])
        lines.extend(
            [
                "### Cumulative Live Unit P&L Curve",
                "",
                "```mermaid",
                "xychart-beta",
                '    title "Cumulative Net Units (Pre-Game Logged Plays)"',
                f"    x-axis [{x_labels}]",
                '    y-axis "Units"',
                f"    line [{y_vals}]",
                "```",
                "",
            ]
        )

    lines.append("</details>")
    return lines


def _system_audit_drawer(
    meta: Dict[str, Any],
    proj_df: pd.DataFrame,
    log_df: pd.DataFrame,
    today_et: str,
) -> List[str]:
    """Glass-box engineering & risk audit drawer (collapsed by default)."""
    lines = [
        "<details>",
        "<summary><b>🛠️ System Health & Quant Audit (Telemetry, Goalies & Log Integrity)</b></summary>",
        "",
    ]

    cal = meta.get("calibration") or {}
    hm = meta.get("home_model") or {}
    mlm = meta.get("ml_model") or {}
    tm = meta.get("total_model") or {}

    lines.append("### 1. Model & Calibration Telemetry")
    lines.append("")
    lines.append("| Parameter | Value |")
    lines.append("| :--- | :--- |")
    lines.append(f"| Cal Version / Trained UTC | `v{cal.get('cal_version', '?')}` · `{meta.get('trained_utc', 'N/A')[:19]}Z` |")
    lines.append(f"| Training Window | `{meta.get('date_min', '?')}` → `{meta.get('date_max', '?')}` ({meta.get('n_games', 0):,} games) |")
    lines.append(f"| Reg Hyperparams | Goal α=`{hm.get('alpha', '?')}` · ML C=`{mlm.get('c', '?')}` · Total α=`{tm.get('alpha', '?')}` |")
    lines.append(f"| Walk-Forward CV MAE | Side `{hm.get('cv_mae', '?')}` · Total `{tm.get('cv_mae', '?')}` |")
    lines.append(
        f"| ML Blend & Temp | `w_logit={cal.get('w_logit_ml', '?')}` · `temp=({cal.get('temp_a', '?')}, {cal.get('temp_b', '?')})` · "
        f"`margin=({cal.get('margin_intercept', '?')}, {cal.get('margin_slope', '?')})` |"
    )
    lines.append(
        f"| Totals Blend & NB | `w_sum={cal.get('tot_w_sum', 0.0)}` · `disp={cal.get('tot_disp', 1.0)}` · "
        f"`shift={cal.get('tot_mean_shift', '?')}` · `platt=({cal.get('tot_platt_a', '?')}, {cal.get('tot_platt_b', '?')})` |"
    )
    lines.append("")

    if log_df is not None and not log_df.empty:
        total_rows = int(len(log_df))
        open_pre = int((log_df["final_state"].astype(str).str.lower() == "pre").sum())
        in_play = int((log_df["final_state"].astype(str).str.lower() == "in").sum())
        graded_post = int((log_df["final_state"].astype(str).str.lower() == "post").sum())
        stale_past = int(
            (
                (log_df["game_date_et"].astype(str) < str(today_et))
                & (log_df["final_state"].astype(str).str.lower() != "post")
            ).sum()
        )
    else:
        total_rows = open_pre = in_play = graded_post = stale_past = 0

    lines.append(
        f"**Forward Log Integrity:** `{total_rows}` pre-tip rows "
        f"(`{open_pre}` pending · `{in_play}` live · `{graded_post}` graded · `{stale_past}` stale past ungraded)"
    )
    lines.append("")

    if proj_df is not None and not proj_df.empty:
        lines.append("### 2. Per-Game Feature, Goalie & Injury Attribution")
        lines.append("")
        lines.append("| Matchup | Book | 5v5 xG% (A/H) | Goalie SV% / GSAx / Adj (A vs H) | Inj Off/Def (A vs H) | Raw λ → Final λ |")
        lines.append("| :--- | :---: | :---: | :--- | :---: | :---: |")
        for _, r in proj_df.iterrows():
            prov = _clean_opt_str(r.get("odds_provider")) or "N/A"
            axg = float(r.get("away_xg_pct_5v5", 0.5)) * 100.0
            hxg = float(r.get("home_xg_pct_5v5", 0.5)) * 100.0
            asv = float(r.get("away_goalie_sv", 0.902))
            hsv = float(r.get("home_goalie_sv", 0.902))
            ags = float(r.get("away_goalie_gsax", 0.0))
            hgs = float(r.get("home_goalie_gsax", 0.0))
            aadj = float(r.get("away_goalie_adj", 0.0))
            hadj = float(r.get("home_goalie_adj", 0.0))
            ainj_o = float(r.get("away_inj_off", 0.0))
            ainj_d = float(r.get("away_inj_def", 0.0))
            hinj_o = float(r.get("home_inj_off", 0.0))
            hinj_d = float(r.get("home_inj_def", 0.0))
            rl_a = float(r.get("raw_lambda_away", r["lambda_away"]))
            rl_h = float(r.get("raw_lambda_home", r["lambda_home"]))
            rl_t = float(r.get("raw_lambda_total", r["lambda_total"]))
            fl_a = float(r["lambda_away"])
            fl_h = float(r["lambda_home"])
            fl_t = float(r["lambda_total"])

            g_cell = (
                f"{_goalie_last(r.get('away_goalie'))} ({asv:.3f}, {ags:+.2f}, {aadj:+.2f}) vs "
                f"{_goalie_last(r.get('home_goalie'))} ({hsv:.3f}, {hgs:+.2f}, {hadj:+.2f})"
            )
            inj_cell = f"`-{ainj_o:.2f}/-{ainj_d:.2f}` vs `-{hinj_o:.2f}/-{hinj_d:.2f}`"
            lam_cell = f"`{rl_a:.1f}-{rl_h:.1f}` ({rl_t:.1f}) → `{fl_a:.1f}-{fl_h:.1f}` ({fl_t:.1f})"
            lines.append(
                f"| **{r['away_team']} @ {r['home_team']}** | {prov} | {axg:.1f}% / {hxg:.1f}% | {g_cell} | {inj_cell} | {lam_cell} |"
            )
        lines.append("")

    lines.append("</details>")
    return lines


def render_dashboard(
    proj_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
    today_et: str,
    tomorrow_df: Optional[pd.DataFrame] = None,
    tomorrow_et: Optional[str] = None,
    tomorrow_inj: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    _ = tomorrow_inj
    config.ensure_directories()
    dt_now = datetime.now(CT_ZONE)
    time_str = dt_now.strftime("%b %d, %Y · %I:%M %p CT").replace(" 0", " ")
    meta = _load_model_meta()
    perf = forward_log.compute_performance_summary(log_df)
    pulse = _count_slate_signals(proj_df)
    log_lookup = _build_log_lookup(log_df)

    n_train = meta.get("n_games", 0)
    oof_ml_acc = float((meta.get("validation") or {}).get("ml_accuracy_pct", 0.0))
    net_u = perf["combined"]["pnl"]
    pnl_color = "brightgreen" if net_u > 0.01 else ("red" if net_u < -0.01 else "475569")

    ow_w, ow_l, ow_pct = _compute_outright_winners(log_df)
    total_completed_games = ow_w + ow_l

    side_mae_str = f"Live {perf['live_side_mae']:.2f}" if perf["live_side_mae"] is not None else "—"
    tot_mae_str = f"Live {perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"

    badges_row = " ".join(
        [
            _badge("Status", "LIVE", "16a34a"),
            _badge("Slate ET", today_et, "0284c7"),
            _badge("Live P&L", f"{net_u:+.2f}u" if abs(net_u) >= 0.005 else "0.00u", pnl_color),
            _badge("OOF ML Acc", f"{oof_ml_acc:.1f}%" if oof_ml_acc > 0 else "Pending", "7c3aed"),
            _badge("Sample", f"{n_train:,} Games", "334155"),
        ]
    )

    state_parts = [f"{pulse['pre']} Open Pre-Game"]
    if pulse["live"] > 0:
        state_parts.append(f"{pulse['live']} Live")
    if pulse["final"] > 0:
        state_parts.append(f"{pulse['final']} Final")
    slate_status_str = " · ".join(state_parts)

    lines: List[str] = [
        "# 🏒 NHL Quantitative Betting Dashboard",
        "",
        badges_row,
        "",
        f"**Last Sync:** {time_str} | **Engine:** Coherent Calibrated 11×11 Poisson Grid · MoneyPuck xG/HD-xG & GSAx/60 · Live Goalies (DFO + ESPN) · Single-Best-Side · Strict `.shift(1)`",
        "",
        f"⚡ **Slate Pulse:** {pulse['games']} Games ({slate_status_str}) · 🎯 **{pulse['open_plays']} Open +EV Plays** ({pulse['open_sweet']} ⭐ Sweet Spot) · 👀 {pulse['open_leans']} Leans · ⚠️ {pulse['b2b']} B2B",
        "",
        "---",
        "",
        "### 🎯 Active +EV Action Card (Open Pre-Game)",
    ]

    lines.extend(_active_plays_summary(proj_df, tomorrow_df=tomorrow_df))

    lines.extend(
        [
            "",
            "---",
            "",
            "### 📈 Live Model Performance & P&L",
            "",
            "| Model Segment | Record | Win % | Profit (ROI) |",
            "| :--- | :---: | :---: | :---: |",
            f"| ⭐ **Sweet Spot (EV ≥ 8%)** | {_fmt_record_nba(perf['sweet'])} | {_fmt_pct(perf['sweet']['win_pct'])} | {_fmt_pnl_and_roi(perf['sweet']['pnl'], perf['sweet']['roi'])} |",
            f"| 🛡️ **Puck Lines (-1.5/+1.5)** | {_fmt_record_nba(perf['pl'])} | {_fmt_pct(perf['pl']['win_pct'])} | {_fmt_pnl_and_roi(perf['pl']['pnl'], perf['pl']['roi'])} |",
            f"| 🔺 **Totals (Over/Under)** | {_fmt_record_nba(perf['total'])} | {_fmt_pct(perf['total']['win_pct'])} | {_fmt_pnl_and_roi(perf['total']['pnl'], perf['total']['roi'])} |",
            f"| 🐶 **+EV Moneylines** | {_fmt_record_nba(perf['ml'])} | {_fmt_pct(perf['ml']['win_pct'])} | {_fmt_pnl_and_roi(perf['ml']['pnl'], perf['ml']['roi'])} |",
            f"| 🏆 **All Pre-Tip Combined** | {_fmt_record_nba(perf['combined'])} | {_fmt_pct(perf['combined']['win_pct'])} | {_fmt_pnl_and_roi(perf['combined']['pnl'], perf['combined']['roi'])} |",
            "",
            f"*(Audited: {total_completed_games} games · Outright Winners: {ow_w}W–{ow_l}L [{ow_pct:.1f}%] · Goal MAE: Side {side_mae_str} / Total {tot_mae_str})*",
            "",
            "---",
            "",
            "### 📋 Today's Slate Board",
            "",
            "| Matchup (CT) | Model vs Book | Plays & Leans |",
            "| :--- | :---: | :--- |",
        ]
    )
    lines.extend(_mobile_slate_rows(proj_df, log_lookup=log_lookup))
    lines.extend(
        [
            "",
            "> **Legend:** 💎 Diamond (≥11% EV) • ⭐ Sweet Spot (≥8% EV) • 🔥 Strong (≥5% EV) • 👀 Watchlist Lean *(unbet/chalk-capped)* • 🔒 Locked/Started • 🛡️ Dog Cover • ⚔️ Fav Cover • 🔺 Over • 🔻 Under • 👑 Fav • 🐶 Dog • 🥅 Goalies (✅Conf 🟡Prob 🔄Proj)",
            "",
            "---",
            "",
        ]
    )

    lines.extend(_previous_slate_mobile(log_df, today_et))
    lines.append("")
    lines.append("---")
    lines.append("")

    lines.extend(_injury_drawer_nba(proj_df, inj_report))
    lines.append("")

    if tomorrow_df is not None and not tomorrow_df.empty:
        t_label = tomorrow_et or "Tomorrow"
        lines.append("<details>")
        lines.append(f"<summary><b>📅 Tomorrow's Early Look ({t_label} · Preview Only) — {len(tomorrow_df)} Games</b></summary>")
        lines.append("")
        lines.append("| Matchup (CT) | Model vs Book | Plays & Leans |")
        lines.append("| :--- | :---: | :--- |")
        lines.extend(_mobile_slate_rows(tomorrow_df))
        lines.append("")
        lines.append("</details>")
        lines.append("")

    lines.extend(_math_drawer_nba(proj_df))
    lines.append("")
    lines.extend(_validation_drawer(meta, log_df))
    lines.append("")
    lines.extend(_system_audit_drawer(meta, proj_df, log_df, today_et))
    lines.append("")

    markdown = "\n".join(lines)
    config.SIGNALS_MD.write_text(markdown, encoding="utf-8")
    config.README_MD.write_text(markdown, encoding="utf-8")
    print(f"[signals] Synced dashboard to {config.SIGNALS_MD} and {config.README_MD}.")
    return markdown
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
```


================================================================================
FILE: main.py
================================================================================

```python
from __future__ import annotations

import argparse
import json

import pandas as pd

import bundle_code
import config
import features
import forward_log
import ingest
import model
import moneypuck_client
import project
import signals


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

        # Exact parity with model.py training row filter (prevents infinite retrains on NaN rows)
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
    print(f"[main] Starting NHL Quant Pipeline for ET slate date: {slate_date_et}")

    # 1. Ingest real ESPN historical (2023-present) + live games, boxscores, player/goalie logs, & odds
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

    # 4. Train or refresh Time-Decayed Unified Ridge + Logistic ML models
    if _needs_training(feat_df, force_retrain=force_retrain):
        model.train_models(feat_df)
    else:
        print("[main] Models up-to-date; loading persisted artifacts.")

    # 5. Run live Poisson Score Grid + Logistic ML projections with live starting goalies & injuries
    proj_df, inj_report = project.project_slate(feat_df, slate_date_et, use_dailyfaceoff=(not is_historical_override))
    tomorrow_df, tomorrow_inj = project.project_slate(feat_df, tomorrow_et, use_dailyfaceoff=False)
    print(
        f"[main] Projected {len(proj_df)} game(s) for {slate_date_et} "
        f"(+{len(tomorrow_df)} early-look games for {tomorrow_et})."
    )

    if is_historical_override:
        print(f"[main] Historical --date ({slate_date_et}) run complete; skipping live forward_log & README overwrite.")
        return

    # 6. Update forward_log.csv (strict pre-tip logging & overwrite) + grade finished games
    log_df = forward_log.update_forward_log(proj_df, games_df)

    # 7. Sync visual executive dashboard to reports/nhl_signals.md & README.md
    signals.render_dashboard(
        proj_df,
        log_df,
        inj_report,
        slate_date_et,
        tomorrow_df=tomorrow_df,
        tomorrow_et=tomorrow_et,
        tomorrow_inj=tomorrow_inj,
    )

    # 8. Export complete, zero-bloat source codebase dossier to reports/CODEBASE_EXPORT.md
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
