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
