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


def get_session() -> requests.Session:
    """Return a thread-local pooled requests.Session without spoofed browser UA."""
    session = getattr(_thread_local, "session", None)
    if session is None:
        session = requests.Session()
        # Use clean JSON accept header without browser User-Agent (avoids ESPN CDN 403)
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
    """Fetch ESPN NHL game summary (boxscore, pickcenter, injuries) by event ID."""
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
def safe_float(val: Any) -> Optional[float]:
    """Convert value to finite float, or return None."""
    if val is None or isinstance(val, bool):
        return None
    try:
        s = str(val).strip()
        if not s or s.lower() in {"nan", "none", "null", "n/a", "-", "--"}:
            return None
        num = float(s)
        return num if math.isfinite(num) else None
    except Exception:
        return None


def safe_int(val: Any) -> Optional[int]:
    """Convert value to int safely, or return None."""
    num = safe_float(val)
    return int(round(num)) if num is not None else None


def parse_american_odds(val: Any) -> Optional[int]:
    """
    Validate and parse American odds strictly requiring abs(val) >= 100.
    Prevents ESPN percentage trend splits (e.g., 49.07%) or spreads (-1.5)
    from ever being mistaken for American betting odds.
    """
    if val is None or isinstance(val, bool):
        return None
    raw = str(val).strip().upper()
    if not raw or raw in {"NAN", "NONE", "NULL", "N/A", "-", "--"}:
        return None
    if raw in {"EVEN", "EV", "PK", "PICK"}:
        return 100

    # Reject explicit decimal percentages or non-integer spread lines like -1.5
    cleaned = raw.replace("+", "")
    num = safe_float(cleaned)
    if num is None:
        return None
    # American odds are integers (allow .0 floats from JSON/pandas); reject fractional values like 49.07 or 1.5
    if abs(num - round(num)) > 1e-6:
        return None

    odds_int = int(round(num))
    if abs(odds_int) < config.MIN_AMERICAN_ODDS_ABS or abs(odds_int) > 10000:
        return None
    return odds_int


def parse_line_number(val: Any) -> Optional[float]:
    """Parse spread or total line strings such as '-1.5', '+1.5', 'o6.5', 'u5.5'."""
    if val is None or isinstance(val, bool):
        return None
    raw = str(val).strip().lower()
    if not raw or raw in {"nan", "none", "null", "n/a", "-", "--"}:
        return None
    if raw[0] in {"o", "u"} and len(raw) > 1:
        raw = raw[1:].strip()
    if raw in {"pk", "pick", "even"}:
        return 0.0
    return safe_float(raw)


def parse_toi_minutes(val: Any) -> float:
    """Parse ESPN time-on-ice ('18:42' or numeric seconds) into float minutes."""
    if val is None:
        return 0.0
    s = str(val).strip()
    if not s or s in {"-", "--", "nan", "None"}:
        return 0.0
    if ":" in s:
        parts = s.split(":")
        try:
            if len(parts) == 2:
                mins = int(parts[0])
                secs = int(parts[1])
                return round(mins + secs / 60.0, 3)
            if len(parts) == 3:
                hrs = int(parts[0])
                mins = int(parts[1])
                secs = int(parts[2])
                return round(hrs * 60.0 + mins + secs / 60.0, 3)
        except Exception:
            return 0.0
    num = safe_float(s)
    if num is None or num <= 0:
        return 0.0
    # Raw numeric TOI from ESPN summary payloads is in seconds
    return round(num / 60.0, 3)


# =============================================================================
# ODDS EXTRACTION & STICKY ODDS CACHE
# =============================================================================
def _extract_nested_odds_val(node: Any, *keys: str) -> Any:
    """Safely traverse nested dicts with None guards."""
    cur = node
    for k in keys:
        if not isinstance(cur, dict):
            return None
        cur = cur.get(k)
    return cur


def _provider_rank(odd_entry: Dict[str, Any]) -> Tuple[int, str]:
    provider = odd_entry.get("provider") or {}
    name = str(provider.get("name") or "").strip()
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
    """Extract Moneyline, Puck Line, and Total + real juice from one ESPN odd/pickcenter dict."""
    if not isinstance(odd, dict):
        return {}

    home_obj = odd.get("homeTeamOdds") or {}
    away_obj = odd.get("awayTeamOdds") or {}

    # 1. Moneyline (strictly abs >= 100)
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
    home_ml = next((parse_american_odds(c) for c in home_ml_candidates if parse_american_odds(c) is not None), None)
    away_ml = next((parse_american_odds(c) for c in away_ml_candidates if parse_american_odds(c) is not None), None)

    # 2. Puck Line Spread value
    home_spread_candidates = [
        _extract_nested_odds_val(home_obj, "current", "pointSpread", "american"),
        _extract_nested_odds_val(home_obj, "current", "pointSpread", "alternateDisplayValue"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "close", "line"),
        _extract_nested_odds_val(odd, "pointSpread", "home", "open", "line"),
        odd.get("spread"),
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

    # Cross-check spread sign against details string e.g. 'EDM -1.5' if available
    details = str(odd.get("details") or "").strip().upper()
    if details and home_spread is not None:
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

    # 3. Puck Line Spread Juice (strictly abs >= 100)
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

    # 4. Game Total Line (3.5 to 10.5 NHL bounds)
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

    # 5. Over / Under Juice (strictly abs >= 100)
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

    provider_name = str((odd.get("provider") or {}).get("name") or "").strip()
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


def extract_best_odds(
    odds_list: Optional[List[Dict[str, Any]]],
    home_abbr: str,
    away_abbr: str,
) -> Dict[str, Any]:
    """Merge best valid sportsbook odds across providers (excluding blocked model feeds)."""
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
    for entry in ranked:
        rank, _ = _provider_rank(entry)
        if rank >= 999:
            continue
        parsed = _extract_odds_from_entry(entry, home_abbr, away_abbr)
        if not parsed:
            continue
        if not merged["odds_provider"] and parsed.get("odds_provider"):
            if any(
                parsed.get(k) is not None
                for k in ("home_ml", "away_ml", "home_spread", "total_line")
            ):
                merged["odds_provider"] = parsed["odds_provider"]
        for field in (
            "home_ml",
            "away_ml",
            "home_spread",
            "away_spread",
            "home_spread_odds",
            "away_spread_odds",
            "total_line",
            "over_odds",
            "under_odds",
        ):
            if merged[field] is None and parsed.get(field) is not None:
                merged[field] = parsed[field]

    return merged


def merge_odds_dicts(primary: Dict[str, Any], fallback: Dict[str, Any]) -> Dict[str, Any]:
    """Fill missing fields in primary odds dict from fallback dict."""
    out = dict(primary or {})
    for field in (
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
    ):
        cur = out.get(field)
        fb = (fallback or {}).get(field)
        if (cur is None or cur == "" or (isinstance(cur, float) and math.isnan(cur))) and fb is not None:
            out[field] = fb
    return out


def odds_incomplete(odds: Dict[str, Any]) -> bool:
    """Return True if key Moneyline, Puck Line, or Total fields are missing."""
    required = ("home_ml", "away_ml", "home_spread", "total_line")
    return any(odds.get(k) is None for k in required)


def load_odds_cache() -> Dict[str, Dict[str, Any]]:
    """Load sticky pre-game odds cache keyed by game_id."""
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
        gid = str(row.get("game_id") or "").strip()
        if not gid:
            continue
        cache[gid] = {
            "odds_provider": "" if pd.isna(row.get("odds_provider")) else str(row.get("odds_provider")),
            "home_ml": parse_american_odds(row.get("home_ml")),
            "away_ml": parse_american_odds(row.get("away_ml")),
            "home_spread": safe_float(row.get("home_spread")),
            "away_spread": safe_float(row.get("away_spread")),
            "home_spread_odds": parse_american_odds(row.get("home_spread_odds")),
            "away_spread_odds": parse_american_odds(row.get("away_spread_odds")),
            "total_line": safe_float(row.get("total_line")),
            "over_odds": parse_american_odds(row.get("over_odds")),
            "under_odds": parse_american_odds(row.get("under_odds")),
        }
    return cache


def update_odds_cache(
    cache: Dict[str, Dict[str, Any]],
    game_id: str,
    game_state: str,
    fresh_odds: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Maintain sticky pre-game odds:
    - During 'pre', update cache with any new valid odds while preserving prior valid fields if partial.
    - During 'in' or 'post', NEVER overwrite cached pre-game lines with None/N/A; only backfill missing fields.
    """
    gid = str(game_id)
    cached = cache.get(gid, {})
    if game_state == "pre":
        # Fresh pre-game values take priority when non-None; keep cached for any partial None
        combined = merge_odds_dicts(fresh_odds, cached)
    else:
        # Once puck has dropped, preserve pre-game lines strictly
        combined = merge_odds_dicts(cached, fresh_odds)

    if any(
        combined.get(k) is not None
        for k in ("home_ml", "away_ml", "home_spread", "total_line")
    ):
        cache[gid] = combined
    return combined


def save_odds_cache(cache: Dict[str, Dict[str, Any]]) -> None:
    """Persist sticky odds cache to disk."""
    config.ensure_directories()
    if not cache:
        return
    rows = []
    for gid, rec in sorted(cache.items()):
        row = {"game_id": gid}
        row.update(rec)
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(config.ODDS_CACHE_CSV, index=False)


# =============================================================================
# SCOREBOARD & SUMMARY PARSERS (REGULATION / OT / SHOOTOUT NORMALIZATION)
# =============================================================================
def utc_iso_to_et_date(iso_str: str) -> str:
    """Convert UTC ISO timestamp to YYYY-MM-DD in America/New_York."""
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
    """Convert UTC ISO timestamp to readable Central Time string (e.g. '7:00 PM CT')."""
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
    """
    Parse one ESPN NHL scoreboard event into a normalized game dict.
    Excludes preseason (season.type == 1) and non-NHL exhibition/All-Star teams.
    """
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

    # Filter out All-Star / international / exhibition teams
    if not home_abbr or not away_abbr or home_abbr == away_abbr:
        return None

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

    # Scores & Shootout / OT classification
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

    # Extract 60-min Regulation Goals directly from period 1..3 linescores
    home_reg_goals = None
    away_reg_goals = None
    if game_state == "post" and home_score is not None and away_score is not None:
        h_ls = home_comp.get("linescores") or []
        a_ls = away_comp.get("linescores") or []
        h_p13 = [safe_int(x.get("value")) for x in h_ls if safe_int(x.get("period")) in (1, 2, 3)]
        a_p13 = [safe_int(x.get("value")) for x in a_ls if safe_int(x.get("period")) in (1, 2, 3)]
        if len(h_p13) == 3 and len(a_p13) == 3 and all(v is not None for v in h_p13 + a_p13):
            home_reg_goals = sum(h_p13)  # type: ignore[arg-type]
            away_reg_goals = sum(a_p13)  # type: ignore[arg-type]
        elif is_ot_so == 1:
            # In NHL, regulation must be tied before OT or SO
            tie_score = min(home_score, away_score)
            home_reg_goals = tie_score
            away_reg_goals = tie_score
        else:
            home_reg_goals = home_score
            away_reg_goals = away_score

    # Strip the +1 shootout ghost goal for true on-ice hockey goals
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
    """
    Extract team boxscore stats, pickcenter fallback odds, and player gamelog rows
    from an ESPN NHL summary payload.
    """
    home_abbr = str(game_row["home_team"])
    away_abbr = str(game_row["away_team"])
    game_id = str(game_row["game_id"])
    season = safe_int(game_row.get("season")) or config.CURRENT_SEASON
    game_date_et = str(game_row.get("game_date_et") or "")

    # 1. Pickcenter / odds fallback
    pickcenter = summary.get("pickcenter") or []
    pick_odds = extract_best_odds(pickcenter, home_abbr, away_abbr)
    if odds_incomplete(pick_odds) and isinstance(summary.get("odds"), list):
        pick_odds = merge_odds_dicts(
            pick_odds, extract_best_odds(summary.get("odds"), home_abbr, away_abbr)
        )

    # 2. Check header competitions for authoritative status/shootout if needed
    header = summary.get("header") or {}
    h_comps = header.get("competitions") or []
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

            sog = (
                safe_float(stat_map.get("shotstotal"))
                or safe_float(stat_map.get("shotsongoal"))
                or safe_float(stat_map.get("shots"))
            )
            ppg = safe_float(stat_map.get("powerplaygoals"))
            ppo = safe_float(stat_map.get("powerplayopportunities"))
            # Handle combined "1/3" or "1-3" string if ESPN omits separate fields
            if (ppg is None or ppo is None) and stat_map.get("powerplay"):
                pp_raw = stat_map["powerplay"].replace("-", "/")
                if "/" in pp_raw:
                    parts = pp_raw.split("/")
                    if len(parts) == 2:
                        ppg = ppg if ppg is not None else safe_float(parts[0])
                        ppo = ppo if ppo is not None else safe_float(parts[1])

            shg = safe_float(stat_map.get("shorthandedgoals")) or 0.0
            so_goals = safe_float(stat_map.get("shootoutgoals")) or 0.0
            if so_goals > 0:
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

    # Extra SO confirmation from shootout boxscore or header if status lacked /SO
    if (
        game_row.get("game_state") == "post"
        and has_shootout_stat
        and game_row.get("is_so", 0) == 0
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

    # 3. Parse player boxscores (skaters & goalies)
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

                # Choose best aligned column key list
                col_keys = keys if keys else (names if names else labels)
                if not col_keys:
                    continue

                is_goalie_group = 1 if "goalie" in stat_group else 0

                for ath_entry in group.get("athletes") or []:
                    if not isinstance(ath_entry, dict):
                        continue
                    did_not_play = bool(ath_entry.get("didNotPlay", False))
                    if did_not_play:
                        continue

                    ath = ath_entry.get("athlete") or {}
                    ath_id = str(ath.get("id") or "").strip()
                    player_name = str(ath.get("displayName") or ath.get("shortName") or "").strip()
                    if not ath_id or not player_name:
                        continue
                    pos_obj = ath.get("position") or {}
                    pos_abbr = str(pos_obj.get("abbreviation") or "").strip().upper()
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
                    # Skip dressed players who never stepped onto the ice (e.g. backup goalies)
                    if toi_min <= 0.0:
                        continue

                    is_goalie = 1 if (is_goalie_group == 1 or pos_abbr == "G") else 0
                    starter = 1 if ath_entry.get("starter") is True else 0

                    if is_goalie == 1:
                        ga = safe_float(
                            val_by_key.get("goalsagainst")
                            or val_by_key.get("lbl_ga")
                        ) or 0.0
                        sa = safe_float(
                            val_by_key.get("shotsagainst")
                            or val_by_key.get("lbl_sa")
                        ) or 0.0
                        saves = safe_float(
                            val_by_key.get("saves")
                            or val_by_key.get("lbl_sv")
                        )
                        if saves is None and sa >= ga:
                            saves = sa - ga
                        saves = saves or 0.0
                        sv_pct = safe_float(
                            val_by_key.get("savepct")
                            or val_by_key.get("lbl_sv%")
                        )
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

    return {"odds": pick_odds, "stats": team_stats_out}, player_rows


def date_range_yyyymmdd(start_date: str, end_date: str) -> List[str]:
    """Generate inclusive list of YYYYMMDD strings between YYYY-MM-DD bounds."""
    d0 = datetime.strptime(start_date, "%Y-%m-%d").date()
    d1 = datetime.strptime(end_date, "%Y-%m-%d").date()
    out: List[str] = []
    cur = d0
    while cur <= d1:
        out.append(cur.strftime("%Y%m%d"))
        cur += timedelta(days=1)
    return out
