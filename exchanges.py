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
