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
