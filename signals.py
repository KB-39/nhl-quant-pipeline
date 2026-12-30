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
