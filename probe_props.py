from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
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
    "KXNHLOT", "KXNHL1P", "KXNHL1PTOTAL", "KXNHLTEAMTOTAL",
    "KXNHLPP", "KXNHLWIN",
]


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
            vol24 = _fp(mk.get("volume_24h_fp"))
            vol_tot = _fp(mk.get("volume_fp"))
            oi = _fp(mk.get("open_interest_fp"))
            bid_sz = _fp(mk.get("yes_bid_size_fp"))
            ask_sz = _fp(mk.get("yes_ask_size_fp"))
            ft = str(mk.get("fee_type") or "?")
            fee_types.add(ft)

            markets_rows.append({
                "series": tk,
                "event": ev_tk,
                "ev_title": ev_title,
                "ticker": str(mk.get("ticker") or ""),
                "label": str(mk.get("yes_sub_title") or mk.get("title") or "").strip(),
                "strike": str(mk.get("floor_strike") or ""),
                "yb": yb,
                "ya": ya,
                "spread_c": sp_c,
                "bid_sz": bid_sz,
                "ask_sz": ask_sz,
                "vol24": vol24,
                "vol_tot": vol_tot,
                "oi": oi,
                "fee_type": ft,
            })

    if not markets_rows:
        return None

    df = pd.DataFrame(markets_rows)
    quoted = df[pd.to_numeric(df["spread_c"], errors="coerce").notna()].copy()
    tight_4 = int((quoted["spread_c"] <= 4.0).sum()) if not quoted.empty else 0
    tight_6 = int((quoted["spread_c"] <= 6.0).sum()) if not quoted.empty else 0
    med_sp = round(float(quoted["spread_c"].median()), 1) if not quoted.empty else None
    p25_sp = round(float(quoted["spread_c"].quantile(0.25)), 1) if not quoted.empty else None
    med_sz = round(float(np.minimum(quoted["bid_sz"], quoted["ask_sz"]).median()), 0) if not quoted.empty else 0.0

    top_samples = df.sort_values(
        by=["vol24", "oi", "spread_c"],
        ascending=[False, False, True],
        na_position="last",
    ).head(6).to_dict("records")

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


def _probe_pmus_prop_types() -> List[str]:
    out_lines: List[str] = []
    listing = _get_json(f"{config.PMUS_API_BASE}/v2/leagues/nhl/events", params={"limit": 50, "active": "true", "closed": "false"})
    if not listing:
        return ["*PMUS `/v2/leagues/nhl/events` returned empty.*"]
    raw_evs = listing.get("events") or listing.get("data") or []
    sample_slugs = [str(e.get("slug") or "") for e in raw_evs[:4] if isinstance(e, dict) and e.get("slug")]
    if not sample_slugs:
        return [f"*PMUS returned {len(raw_evs)} raw events, 0 slugs.*"]

    by_prefix: Dict[str, int] = {}
    sample_q: Dict[str, str] = {}
    for ev_sl in sample_slugs:
        ev_d = _get_json(f"{config.PMUS_API_BASE}/v1/events/slug/{ev_sl}", params={"groups": "true"})
        if not ev_d:
            continue
        for mk in exchanges._pmus_collect_markets(ev_d):
            sl = str(mk.get("slug") or "")
            pfx = sl.split("-", 1)[0] if "-" in sl else sl
            smt = str(mk.get("sportsMarketType") or mk.get("sportsMarketTypeV2") or mk.get("marketType") or "?")
            by_prefix[pfx] = by_prefix.get(pfx, 0) + 1
            sample_q.setdefault(f"{pfx}:{smt}", f"{sl} | {str(mk.get('question') or mk.get('title') or '')[:65]}")

    out_lines.append(f"Sampled **{len(sample_slugs)}** active PMUS NHL games ({len(raw_evs)} active total):")
    out_lines.append("")
    out_lines.append("| Market Prefix / Type | Count | Sample Market |")
    out_lines.append("| :--- | :---: | :--- |")
    for k, v in sorted(sample_q.items()):
        pfx = k.split(":", 1)[0]
        cnt = by_prefix.get(pfx, 0)
        out_lines.append(f"| `{k}` | {cnt} | `{v}` |")
    return out_lines


def main() -> None:
    config.ensure_directories()
    now_utc = datetime.now(timezone.utc).isoformat()[:19]
    now_et = datetime.now(ET_ZONE).strftime("%Y-%m-%d %H:%M ET")
    print(f"[probe] Discovering NHL series on Kalshi ({now_et})...")

    series_list = _discover_nhl_series()
    results: List[Dict[str, Any]] = []
    for sm in series_list:
        res = _analyze_kalshi_series(sm)
        if res:
            results.append(res)

    results.sort(key=lambda x: (x["vol24_sum"], x["tight_6"], x["n_markets"]), reverse=True)

    lines = [
        "# 🔎 NHL Props Liquidity & Spread Probe (Kalshi + PMUS)",
        "",
        f"**Run Time:** `{now_et}` (`{now_utc}Z`) | **Active Kalshi NHL Series Found:** `{len(results)}` (scanned `{len(series_list)}` series)",
        "",
        "## 1. Kalshi Active NHL Series Summary",
        "",
        "| Series | Title | Events | Mkts | Quoted | ≤4¢ | ≤6¢ | Med Spread (p25) | Med Top Sz | 24h Vol | OI | Fee Type |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in results:
        sp_s = f"{r['med_spread_c']}¢ ({r['p25_spread_c']}¢)" if r["med_spread_c"] is not None else "—"
        t_clean = str(r["title"])[:28]
        lines.append(
            f"| `{r['ticker']}` | {t_clean} | {r['n_events']} | {r['n_markets']} | {r['n_quoted']} | "
            f"**{r['tight_4']}** | {r['tight_6']} | {sp_s} | {r['med_top_sz']} | {r['vol24_sum']:,} | {r['oi_sum']:,} | `{r['fee_types']}` |"
        )

    prop_results = [r for r in results if r["ticker"] not in ("KXNHLGAME", "KXNHLSPREAD", "KXNHLTOTAL")]
    if prop_results:
        lines.extend(["", "## 2. Sample Prop Contracts (Sorted by 24h Volume / Tightest Spread)", ""])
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
                lbl_s = f"{str(s.get('label') or '')[:36]}{stk}"
                lines.append(f"| `{s['ticker']}` | {lbl_s} | `{yb_s}/{ya_s}` | {sp_s} | `{bsz}/{asz}` | {v24:,} | {oiv:,} |")
            lines.append("")

    lines.extend(["## 3. Polymarket US Active NHL Market Schema Check", ""])
    lines.extend(_probe_pmus_prop_types())

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[probe] Saved liquidity report to {OUT_PATH}.")


if __name__ == "__main__":
    main()
