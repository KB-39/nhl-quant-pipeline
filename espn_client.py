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
