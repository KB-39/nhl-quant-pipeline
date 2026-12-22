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


def _fmt_record(s: Dict[str, Any]) -> str:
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
    if ev >= project.STRONG_TRUE_EV_MIN:
        return "🔥"
    return ""


def _ticket_risk_win(odds: Optional[int], stake: Any = None) -> Tuple[float, float]:
    parsed = espn_client.parse_american_odds(odds)
    b = (100.0 / abs(parsed)) if (parsed is not None and parsed < 0) else ((parsed / 100.0) if parsed is not None else (100.0 / 110.0))
    st_val = espn_client.safe_float(stake)
    if st_val is not None and st_val > 0.0:
        return (round(st_val, 2), round(st_val * b, 2))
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
        return {"games": 0, "pre": 0, "live": 0, "final": 0, "open_plays": 0, "open_sweet": 0, "open_leans": 0, "b2b": 0}
    states = proj_df["game_state"].astype(str).str.lower()
    pre_df = proj_df[states == "pre"]
    open_plays = open_sweet = open_leans = 0
    if not pre_df.empty:
        open_plays = int(
            (pre_df["ml_pick"].astype(str) != "PASS").sum()
            + (pre_df["pl_pick"].astype(str) != "PASS").sum()
            + (pre_df["total_pick"].astype(str) != "PASS").sum()
        )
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
        "pre": int(len(pre_df)),
        "live": int((states == "in").sum()),
        "final": int((states == "post").sum()),
        "open_plays": open_plays,
        "open_sweet": open_sweet,
        "open_leans": open_leans,
        "b2b": b2b_n,
    }


def _compute_outright_winners(log_df: pd.DataFrame) -> Tuple[int, int, float]:
    if log_df is None or log_df.empty:
        return (0, 0, 0.0)
    graded = log_df[
        (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if graded.empty:
        return (0, 0, 0.0)
    w = l = 0
    for _, r in graded.iterrows():
        h_s = espn_client.safe_int(r.get("home_score"))
        a_s = espn_client.safe_int(r.get("away_score"))
        h_p = espn_client.safe_float(r.get("home_win_prob"))
        if h_s is None or a_s is None or h_p is None or h_s == a_s:
            continue
        if (h_p >= 0.50) == (h_s > a_s):
            w += 1
        else:
            l += 1
    dec = w + l
    return (w, l, round((100.0 * w / dec) if dec > 0 else 0.0, 1))


def _active_plays_summary(
    proj_df: pd.DataFrame,
    tomorrow_df: Optional[pd.DataFrame] = None,
) -> List[str]:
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

    plays: List[Tuple[float, float, int, str]] = []
    for _, r in pool.iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        tip = str(r.get("commence_time_ct") or "TBD CT")
        ag_nm = _goalie_last(r.get("away_goalie"))
        hg_nm = _goalie_last(r.get("home_goalie"))
        ag_ic = _clean_opt_str(r.get("away_goalie_icon"))
        hg_ic = _clean_opt_str(r.get("home_goalie_icon"))
        goalie_ctx = f"{ag_ic}{ag_nm}/{hg_ic}{hg_nm}"
        g_ready = int(espn_client.safe_int(r.get("goalies_ready")) or 0)
        exec_tag = "🟢 Ready" if g_ready == 1 else "🟡 Wait Goalie"

        ml_pick = _clean_opt_str(r.get("ml_pick")) or "PASS"
        pl_pick = _clean_opt_str(r.get("pl_pick")) or "PASS"
        tot_pick = _clean_opt_str(r.get("total_pick")) or "PASS"

        if pl_pick != "PASS":
            ev = float(r.get("pl_ev") or 0.0)
            cov_icon = "🛡️" if float(r.get("pl_line") or 0.0) > 0 else "⚔️"
            risk_u, win_u = _ticket_risk_win(espn_client.parse_american_odds(r.get("pl_odds")), r.get("pl_stake"))
            plays.append((
                ev, risk_u, g_ready,
                f"- {cov_icon} **{pl_pick}** · **{_fmt_ev(ev)}** {_ev_tier_icon(ev)} · {exec_tag}<br>"
                f"  *{matchup} ({tip})* · 🥅 {goalie_ctx} · `Risk {risk_u:.2f}u → +{win_u:.2f}u`",
            ))

        if tot_pick != "PASS":
            ev = float(r.get("total_ev") or 0.0)
            dir_icon = "🔺" if str(r.get("total_side") or "").upper() == "OVER" else "🔻"
            risk_u, win_u = _ticket_risk_win(espn_client.parse_american_odds(r.get("total_odds")), r.get("total_stake"))
            plays.append((
                ev, risk_u, g_ready,
                f"- {dir_icon} **{r['away_team']}/{r['home_team']} {tot_pick}** · **{_fmt_ev(ev)}** {_ev_tier_icon(ev)} · {exec_tag}<br>"
                f"  *{matchup} ({tip})* · 🥅 {goalie_ctx} · `Risk {risk_u:.2f}u → +{win_u:.2f}u`",
            ))

        if ml_pick != "PASS":
            ev = float(r.get("ml_ev") or 0.0)
            odds_val = espn_client.parse_american_odds(r.get("ml_odds")) or 0
            ml_icon = "🐶" if odds_val > 0 else "👑"
            risk_u, win_u = _ticket_risk_win(odds_val, r.get("ml_stake"))
            plays.append((
                ev, risk_u, g_ready,
                f"- {ml_icon} **{ml_pick}** · **{_fmt_ev(ev)}** {_ev_tier_icon(ev)} · {exec_tag}<br>"
                f"  *{matchup} ({tip})* · 🥅 {goalie_ctx} · `Risk {risk_u:.2f}u → +{win_u:.2f}u`",
            ))

    if not plays:
        if has_today_pre:
            return ["- No open pre-game bets cleared v19 Bayesian-shrunk +EV gates — remaining slate is **PASS**."]
        return ["- All scheduled games today have started; no qualifying early plays for tomorrow yet."]

    plays.sort(key=lambda x: x[0], reverse=True)
    total_risk = sum(p[1] for p in plays)
    ready_risk = sum(p[1] for p in plays if p[2] == 1)
    wait_risk = total_risk - ready_risk
    out = [prefix_note] if prefix_note else []
    out.extend(p[3] for p in plays)
    out.append(
        f"\n*Slate Kelly Heat: **{total_risk:.2f}u / {config.MAX_DAILY_EXPOSURE_UNITS:.2f}u** cap "
        f"(🟢 {ready_risk:.2f}u Ready · 🟡 {wait_risk:.2f}u Wait Goalie) across **{len(plays)}** play(s)*"
    )
    return out


def _format_locked_picks_cell(logged_row: Optional[Dict[str, Any]], state: str) -> str:
    if logged_row is None:
        return "🔒 *Started (Unlogged)*"
    parts: List[str] = []
    for pick_c, res_c, ev_c, st_c in (
        ("pl_pick", "pl_result", "pl_ev", "pl_stake"),
        ("total_pick", "total_result", "total_ev", "total_stake"),
        ("ml_pick", "ml_result", "ml_ev", "ml_stake"),
    ):
        pick = _clean_opt_str(logged_row.get(pick_c)) or "PASS"
        if pick == "PASS":
            continue
        ev = espn_client.safe_float(logged_row.get(ev_c))
        st = espn_client.safe_float(logged_row.get(st_c))
        tag = f" `{st:.2f}u`" if (st is not None and st > 0.0) else (f" `{_fmt_ev(ev)}`" if ev is not None else "")
        if state == "post":
            res = _clean_opt_str(logged_row.get(res_c))
            icon = "✅" if res == "W" else ("❌" if res == "L" else ("➖" if res == "P" else "🔒"))
            parts.append(f"{icon} **{pick}**{tag}")
        else:
            parts.append(f"🔒 **{pick}**{tag}")
    return "<br>".join(parts) if parts else "🔒 *Pass (Locked)*"


def _mobile_slate_rows(
    proj_df: pd.DataFrame,
    log_lookup: Optional[Dict[str, Dict[str, Any]]] = None,
) -> List[str]:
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
            ot_str = " SO" if (espn_client.safe_int(r.get("is_so")) or 0) == 1 else (" OT" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else "")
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

        matchup_cell = (
            f"**{r['away_team']} @ {r['home_team']}**<br>"
            f"*{status_str}*{b2b_tag}<br>"
            f"🥅 {_clean_opt_str(r.get('away_goalie_icon'))}{_goalie_last(r.get('away_goalie'))} / "
            f"{_clean_opt_str(r.get('home_goalie_icon'))}{_goalie_last(r.get('home_goalie'))}"
        )

        h_win_p = float(r.get("home_win_prob") or 0.50)
        a_win_p = float(r.get("away_win_prob") or 0.50)
        if h_win_p >= 0.50:
            proj_team, proj_pct, proj_odds = str(r["home_team"]), round(h_win_p * 100), espn_client.parse_american_odds(r.get("home_ml"))
        else:
            proj_team, proj_pct, proj_odds = str(r["away_team"]), round(a_win_p * 100), espn_client.parse_american_odds(r.get("away_ml"))

        proj_odds_str = project.format_american(proj_odds) if proj_odds is not None else "N/A"
        proj_icon = "🏒" if proj_odds is None else ("👑" if proj_odds < 0 else "🐶")
        lam_t = float(r.get("lambda_total") or 6.0)
        book_tot = espn_client.safe_float(r.get("total_line"))
        tot_line_str = f"Tot **{lam_t:.1f}** vs {book_tot:g}" if book_tot is not None else f"Tot **{lam_t:.1f}**"
        model_cell = f"{proj_icon} **{proj_team} {proj_pct}%** ({proj_odds_str})<br>{tot_line_str}"

        if is_locked:
            action_cell = _format_locked_picks_cell(logged, state)
        else:
            lines_col: List[str] = []
            for pick_c, lean_c, ev_c, lean_ev_c, st_c, kind in (
                ("pl_pick", "pl_lean", "pl_ev", "pl_lean_ev", "pl_stake", "pl"),
                ("total_pick", "total_lean", "total_ev", "total_lean_ev", "total_stake", "tot"),
                ("ml_pick", "ml_lean", "ml_ev", "ml_lean_ev", "ml_stake", "ml"),
            ):
                pick = _clean_opt_str(r.get(pick_c)) or "PASS"
                lean = _clean_opt_str(r.get(lean_c))
                if pick != "PASS":
                    ev = float(r.get(ev_c) or 0.0)
                    st = espn_client.safe_float(r.get(st_c)) or 0.0
                    if kind == "pl":
                        ic = "🛡️" if float(r.get("pl_line") or 0.0) > 0 else "⚔️"
                    elif kind == "tot":
                        ic = "🔺" if str(r.get("total_side") or "").upper() == "OVER" else "🔻"
                    else:
                        ic = "🐶" if (espn_client.parse_american_odds(r.get("ml_odds")) or 0) > 0 else "👑"
                    st_str = f" `{st:.2f}u`" if st > 0.0 else ""
                    lines_col.append(f"{ic} **{pick}**{st_str} · `{_fmt_ev(ev)}` {_ev_tier_icon(ev)}".strip())
                elif lean:
                    lines_col.append(f"👀 *{lean}* · `{_fmt_lean_ev(r.get(lean_ev_c))}`")
            action_cell = "<br>".join(lines_col) if lines_col else "— *(Pass)*"

        rows.append(f"| {matchup_cell} | {model_cell} | {action_cell} |")
    return rows


def _previous_slate_mobile(log_df: pd.DataFrame, today_et: str) -> List[str]:
    lines: List[str] = []
    if log_df is None or log_df.empty:
        return ["### 📅 Previous Slate Results", "", "No completed prior logged slate yet."]
    prev = log_df[
        (log_df["game_date_et"].astype(str) < str(today_et))
        & (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if prev.empty:
        return ["### 📅 Previous Slate Results", "", "No completed prior logged slate yet."]

    last_date = str(prev["game_date_et"].max())
    slate = prev[prev["game_date_et"].astype(str) == last_date].copy()
    lines.extend([
        f"### 📅 Previous Slate Results ({last_date})",
        "",
        "| Matchup | Final (Tot) | Graded Bets | Winner |",
        "| :--- | :---: | :--- | :---: |",
    ])

    slate_pnl = 0.0
    bw = bl = bp = 0
    for _, r in slate.iterrows():
        h_s = espn_client.safe_int(r.get("home_score")) or 0
        a_s = espn_client.safe_int(r.get("away_score")) or 0
        ot_str = " OT/SO" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
        score_str = f"{a_s}–{h_s}{ot_str} *({h_s + a_s})*"

        bet_parts: List[str] = []
        for pick_c, res_c in (("pl_pick", "pl_result"), ("total_pick", "total_result"), ("ml_pick", "ml_result")):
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
            mod_w = str(r["home_team"]) if h_p >= 0.50 else str(r["away_team"])
            act_w = str(r["home_team"]) if h_s > a_s else str(r["away_team"])
            win_cell = f"{'✅' if mod_w == act_w else '❌'} {mod_w}"
        else:
            win_cell = "—"

        slate_pnl += (
            (espn_client.safe_float(r.get("ml_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("pl_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("total_pnl")) or 0.0)
        )
        lines.append(f"| **{r['away_team']} @ {r['home_team']}** | {score_str} | {bets_cell} | {win_cell} |")

    pnl_sign = f"+{slate_pnl:.2f}u" if slate_pnl > 0 else f"{slate_pnl:.2f}u"
    rec_str = f"{bw}W–{bl}L" + (f"–{bp}P" if bp > 0 else "")
    lines.extend(["", f"*(Slate Bets: **{rec_str} · {pnl_sign}** • Winner column tracks outright model picks across all games)*"])
    return lines


def _format_team_injuries(team: str, rep: Dict[str, Any]) -> Optional[str]:
    items = [x for x in (rep or {}).get("display_items", []) if float(x.get("total_impact", 0.0)) >= INJURY_DISPLAY_MIN]
    dtd_items = (rep or {}).get("dtd_items", [])
    off_l, def_l = float((rep or {}).get("off_loss", 0.0)), float((rep or {}).get("def_loss", 0.0))
    if not items and not dtd_items and off_l <= 0.0 and def_l <= 0.0:
        return None
    parts = [
        f"{x['player_name']} (-{x['total_impact']:.2f}{' G' if str(x.get('position') or '').upper() == 'G' else ''})"
        + (f" ({x['games_missed']}GP)" if isinstance(x.get("games_missed"), int) and x["games_missed"] < 100 else "")
        for x in items
    ]
    dtd_parts = [
        f"{d['player_name']}" + (f" ({d['games_missed']}GP)" if isinstance(d.get("games_missed"), int) and d["games_missed"] < 100 else "")
        for d in dtd_items
    ]
    cap_bits = ([f"-{off_l:.2f} Off"] if off_l > 0 else []) + ([f"-{def_l:.2f} Def"] if def_l > 0 else [])
    cap_hdr = f" **[{', '.join(cap_bits)}]**" if cap_bits else ""
    segs = ([", ".join(parts)] if parts else []) + ([f"⚠️ *DTD Watch (unpenalized): {', '.join(dtd_parts)}*"] if dtd_parts else [])
    return f"**{team}**{cap_hdr}: {' · '.join(segs)}" if segs else f"**{team}**{cap_hdr}"


def _injury_drawer(proj_df: pd.DataFrame, inj_report: Dict[str, Dict[str, Any]]) -> List[str]:
    lines = ["<details>", "<summary><b>🚨 Active Line-Moving Injuries & DTD Watch</b></summary>", ""]
    if proj_df is None or proj_df.empty or not inj_report:
        return lines + ["No active lineup impacts.", "", "</details>"]
    lines.extend(["| Matchup | Active Sidelined Impact |", "| :--- | :--- |"])
    for _, r in proj_df.iterrows():
        a_t, h_t = str(r["away_team"]), str(r["home_team"])
        imp = [x for x in (_format_team_injuries(a_t, inj_report.get(a_t) or {}), _format_team_injuries(h_t, inj_report.get(h_t) or {})) if x]
        lines.append(f"| **{a_t} @ {h_t}** | {'<br>'.join(imp) if imp else 'No Fresh Lineup Impacts'} |")
    return lines + ["", "</details>"]


def _math_drawer(proj_df: pd.DataFrame) -> List[str]:
    lines = ["<details>", "<summary><b>🔬 Full Model Math, Projections & Real Book Odds</b></summary>", ""]
    if proj_df is None or proj_df.empty:
        return lines + ["No matchups scheduled.", "", "</details>"]
    lines.extend([
        "| Matchup | Proj Score (Reg) | Model Total | Book Total | Total Edge | Raw→Shrunk Home% | Book PL | Book ML (A/H) | Goalies |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for _, r in proj_df.iterrows():
        a_t, h_t = str(r["away_team"]), str(r["home_team"])
        lam_a, lam_h, lam_t = float(r["lambda_away"]), float(r["lambda_home"]), float(r["lambda_total"])
        book_tot = espn_client.safe_float(r.get("total_line"))
        t_edge_str = f"**{'Over' if lam_t >= book_tot else 'Under'} {lam_t - book_tot:+.1f}**" if book_tot is not None else "—"
        raw_h = espn_client.safe_float(r.get("raw_home_win_prob"))
        shr_h = float(r["home_win_prob"]) * 100.0
        hp_str = f"{raw_h * 100:.1f}%→**{shr_h:.1f}%**" if raw_h is not None else f"**{shr_h:.1f}%**"
        book_sp = espn_client.safe_float(r.get("home_spread"))
        book_pl = f"{h_t} {book_sp:+g}" if book_sp is not None else "—"
        ml_str = f"`{a_t} {project.format_american(espn_client.parse_american_odds(r.get('away_ml')))} / {h_t} {project.format_american(espn_client.parse_american_odds(r.get('home_ml')))}`"
        g_col = f"{_clean_opt_str(r.get('away_goalie_icon'))}{_clean_opt_str(r.get('away_goalie'))} vs {_clean_opt_str(r.get('home_goalie_icon'))}{_clean_opt_str(r.get('home_goalie'))}"
        lines.append(f"| **{a_t} @ {h_t}** | {lam_a:.1f}–{lam_h:.1f} | {lam_t:.1f} | {f'{book_tot:g}' if book_tot is not None else 'N/A'} | {t_edge_str} | {hp_str} | {book_pl} | {ml_str} | {g_col} |")
    return lines + ["", "</details>"]


def _validation_drawer(meta: Dict[str, Any], log_df: pd.DataFrame) -> List[str]:
    lines = ["<details>", "<summary><b>🧪 Model Validation, Calibration Audit & P&L Curve</b></summary>", ""]
    val, cal = meta.get("validation") or {}, meta.get("calibration") or {}
    if val:
        lines.extend([
            "### Unseen Out-of-Sample Walk-Forward Backtest (Real Historical NHL Games)",
            "",
            "| Validation Metric | Result |",
            "| :--- | :--- |",
            f"| Unseen Holdout Sample | {val.get('oof_games', 0):,} Games ({meta.get('date_min', '')} to {meta.get('date_max', '')}) |",
            f"| Moneyline Acc / Brier / LogLoss | **{val.get('ml_accuracy_pct', 0.0)}%** · Brier {val.get('ml_brier', 0.0)} · LogLoss {val.get('ml_log_loss', 0.0)} |",
            f"| OOS Bias (Home / Total) | Home `{val.get('home_bias_pp', 0.0):+.2f}pp` · Total `{val.get('total_bias_goals', 0.0):+.3f}g` |",
            f"| Totals (O/U 5.5) Accuracy | **{val.get('ou55_accuracy_pct', 0.0)}%** |",
            f"| Goalie-Pull Cal (τ={cal.get('tau_tie_pull', 0.0)}, ε={cal.get('eps_empty_net', 0.0)}) | OT/SO: {cal.get('cal_ot_so_pct', 0.0)}% vs {cal.get('obs_ot_so_pct', 0.0)}% · 2+: {cal.get('cal_2plus_margin_pct', 0.0)}% vs {cal.get('obs_2plus_margin_pct', 0.0)}% |",
            "",
        ])
        if val.get("ml_buckets"):
            lines.extend(["**Home Win Probability Calibration (Unseen OOF):**", "", "| Pred Bucket | Games | Model% | Actual% |", "| :--- | :---: | :---: | :---: |"])
            for b in val["ml_buckets"]:
                lines.append(f"| {b['bucket']} | {b['n']} | {b['pred_win_pct']}% | {b['actual_win_pct']}% |")
            lines.append("")
        if val.get("ou_calibration"):
            lines.extend(["**Totals O/U Calibration (Unseen OOF):**", "", "| Line | Model Over% | Actual Over% | Acc% |", "| :--- | :---: | :---: | :---: |"])
            for o in val["ou_calibration"]:
                lines.append(f"| {o['line']} | {o['pred_over_pct']}% | {o['actual_over_pct']}% | {o['acc_pct']}% |")
            lines.append("")

    pnl_series = forward_log.compute_daily_pnl_series(log_df)
    if len(pnl_series) >= 2:
        x_labels = ", ".join(f'"{p["date_et"][5:]}"' for p in pnl_series[-20:])
        y_vals = ", ".join(f"{p['cum_pnl']:.2f}" for p in pnl_series[-20:])
        lines.extend(["### Cumulative Live Unit P&L Curve", "", "```mermaid", "xychart-beta", '    title "Cumulative Net Units (Pre-Game Logged Plays)"', f"    x-axis [{x_labels}]", '    y-axis "Units"', f"    line [{y_vals}]", "```", ""])
    lines.append("</details>")
    return lines


def _system_audit_drawer(
    meta: Dict[str, Any],
    proj_df: pd.DataFrame,
    log_df: pd.DataFrame,
    cl_audit: Dict[str, Any],
    today_et: str,
) -> List[str]:
    lines = ["<details>", "<summary><b>🛠️ System Health & Quant Audit (CLV, Market LogLoss & Goalies)</b></summary>", ""]
    cal, hm, mlm, tm = meta.get("calibration") or {}, meta.get("home_model") or {}, meta.get("ml_model") or {}, meta.get("total_model") or {}

    lines.extend([
        "### 1. Model, Shrinkage & Risk Telemetry",
        "",
        "| Parameter | Value |",
        "| :--- | :--- |",
        f"| Regime / Cal / Trained UTC | `{config.REGIME_VERSION}` · `v{cal.get('cal_version', '?')}` · `{meta.get('trained_utc', 'N/A')[:19]}Z` |",
        f"| Training Window | `{meta.get('date_min', '?')}` → `{meta.get('date_max', '?')}` ({meta.get('n_games', 0):,} games) |",
        f"| Market Shrinkage Priors | `W_MKT_SIDE={config.W_MKT_SIDE:.2f}` · `W_MKT_TOTAL={config.W_MKT_TOTAL:.2f}` |",
        f"| Kelly Risk Controls | `{config.KELLY_FRACTION:.2f}× Kelly` · `[{config.KELLY_MIN_RISK_UNITS:.2f}u, {config.KELLY_MAX_RISK_UNITS:.2f}u]` · Cap `{config.MAX_DAILY_EXPOSURE_UNITS:.2f}u` |",
        f"| Reg Hyperparams & CV MAE | Goal α=`{hm.get('alpha', '?')}` ({hm.get('cv_mae', '?')}) · ML C=`{mlm.get('c', '?')}` · Tot α=`{tm.get('alpha', '?')}` ({tm.get('cv_mae', '?')}) |",
        f"| Calibration Params | `w_logit={cal.get('w_logit_ml', '?')}` · `margin=({cal.get('margin_intercept', '?')},{cal.get('margin_slope', '?')})` · `temp=({cal.get('temp_a', '?')},{cal.get('temp_b', '?')})` |",
        f"| Totals NB Params | `w_sum={cal.get('tot_w_sum', 0.0)}` · `shift={cal.get('tot_mean_shift', '?')}` · `disp={cal.get('tot_disp', 1.0)}` · `platt=({cal.get('tot_platt_a', '?')},{cal.get('tot_platt_b', '?')})` |",
        "",
        "### 2. Closing-Line Benchmark & CLV (Lower LogLoss = Better)",
        "",
        "| Market | Graded | DK No-Vig LL | Posted Shrunk LL | Raw Model LL (n) |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Moneyline | {cl_audit['ml_n']} | `{cl_audit['ml_market_ll'] if cl_audit['ml_market_ll'] is not None else '—'}` | `{cl_audit['ml_posted_ll'] if cl_audit['ml_posted_ll'] is not None else '—'}` | `{cl_audit['ml_raw_ll'] if cl_audit['ml_raw_ll'] is not None else '—'}` ({cl_audit['ml_raw_n']}) |",
        f"| Totals (O/U) | {cl_audit['tot_n']} | `{cl_audit['tot_market_ll'] if cl_audit['tot_market_ll'] is not None else '—'}` | `{cl_audit['tot_posted_ll'] if cl_audit['tot_posted_ll'] is not None else '—'}` | `{cl_audit['tot_raw_ll'] if cl_audit['tot_raw_ll'] is not None else '—'}` ({cl_audit['tot_raw_n']}) |",
        "",
    ])

    if cl_audit["clv_n"] > 0:
        lines.append(f"**Entry-vs-Close CLV:** `{cl_audit['clv_n']}` tracked tickets · Avg CLV **`{cl_audit['avg_clv_pp']:+.2f}pp`** · Beat Close **`{cl_audit['beat_close_pct']:.1f}%`**")
    else:
        lines.append("**Entry-vs-Close CLV:** *Collecting v19 intraday snapshots — populates automatically after tonight's locks.*")
    lines.append("")

    if log_df is not None and not log_df.empty:
        total_rows = int(len(log_df))
        open_pre = int((log_df["final_state"].astype(str).str.lower() == "pre").sum())
        graded_post = int((log_df["final_state"].astype(str).str.lower() == "post").sum())
        stale_past = int(((log_df["game_date_et"].astype(str) < str(today_et)) & (log_df["final_state"].astype(str).str.lower() != "post")).sum())
    else:
        total_rows = open_pre = graded_post = stale_past = 0
    lines.extend([f"**Forward Log Integrity:** `{total_rows}` pre-tip rows (`{open_pre}` pending · `{graded_post}` graded · `{stale_past}` stale ungraded)", ""])

    if proj_df is not None and not proj_df.empty:
        lines.extend(["### 3. Per-Game Feature, Goalie & Injury Attribution", "", "| Matchup | Book | 5v5 xG% (A/H) | Goalie SV% / GSAx / Adj (A vs H) | Inj Off/Def (A vs H) | Raw λ → Final λ |", "| :--- | :---: | :---: | :--- | :---: | :---: |"])
        for _, r in proj_df.iterrows():
            g_cell = (
                f"{_goalie_last(r.get('away_goalie'))} ({float(r.get('away_goalie_sv', 0.902)):.3f}, {float(r.get('away_goalie_gsax', 0.0)):+.2f}, {float(r.get('away_goalie_adj', 0.0)):+.2f}) vs "
                f"{_goalie_last(r.get('home_goalie'))} ({float(r.get('home_goalie_sv', 0.902)):.3f}, {float(r.get('home_goalie_gsax', 0.0)):+.2f}, {float(r.get('home_goalie_adj', 0.0)):+.2f})"
            )
            inj_cell = f"`-{float(r.get('away_inj_off', 0.0)):.2f}/-{float(r.get('away_inj_def', 0.0)):.2f}` vs `-{float(r.get('home_inj_off', 0.0)):.2f}/-{float(r.get('home_inj_def', 0.0)):.2f}`"
            lam_cell = f"`{float(r.get('raw_lambda_away', r['lambda_away'])):.1f}-{float(r.get('raw_lambda_home', r['lambda_home'])):.1f}` ({float(r.get('raw_lambda_total', r['lambda_total'])):.1f}) → `{float(r['lambda_away']):.1f}-{float(r['lambda_home']):.1f}` ({float(r['lambda_total']):.1f})"
            lines.append(f"| **{r['away_team']} @ {r['home_team']}** | {_clean_opt_str(r.get('odds_provider')) or 'N/A'} | {float(r.get('away_xg_pct_5v5', 0.5))*100:.1f}% / {float(r.get('home_xg_pct_5v5', 0.5))*100:.1f}% | {g_cell} | {inj_cell} | {lam_cell} |")
        lines.append("")

    return lines + ["</details>"]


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
    time_str = datetime.now(CT_ZONE).strftime("%b %d, %Y · %I:%M %p CT").replace(" 0", " ")
    meta = _load_model_meta()
    perf = forward_log.compute_performance_summary(log_df)
    perf_v19 = forward_log.compute_performance_summary(log_df, regime=config.REGIME_VERSION)
    cl_audit = forward_log.compute_closing_line_audit(log_df)
    pulse = _count_slate_signals(proj_df)
    log_lookup = _build_log_lookup(log_df)

    n_train = meta.get("n_games", 0)
    oof_ml_acc = float((meta.get("validation") or {}).get("ml_accuracy_pct", 0.0))
    net_u = perf["combined"]["pnl"]
    pnl_color = "brightgreen" if net_u > 0.01 else ("red" if net_u < -0.01 else "475569")
    ow_w, ow_l, ow_pct = _compute_outright_winners(log_df)
    side_mae_str = f"{perf['live_side_mae']:.2f}" if perf["live_side_mae"] is not None else "—"
    tot_mae_str = f"{perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"

    badges_row = " ".join([
        _badge("Engine", f"{config.REGIME_VERSION} Kelly", "16a34a"),
        _badge("Slate ET", today_et, "0284c7"),
        _badge("All-Time P&L", f"{net_u:+.2f}u" if abs(net_u) >= 0.005 else "0.00u", pnl_color),
        _badge("OOF ML Acc", f"{oof_ml_acc:.1f}%" if oof_ml_acc > 0 else "Pending", "7c3aed"),
        _badge("Sample", f"{n_train:,} Games", "334155"),
    ])

    state_parts = [f"{pulse['pre']} Open"]
    if pulse["live"] > 0:
        state_parts.append(f"{pulse['live']} Live")
    if pulse["final"] > 0:
        state_parts.append(f"{pulse['final']} Final")

    v19_note = (
        f"v19 Kelly Cohort: **{perf_v19['combined']['w']}W–{perf_v19['combined']['l']}L ({perf_v19['combined']['p']}P)** · "
        f"{_fmt_pnl_and_roi(perf_v19['combined']['pnl'], perf_v19['combined']['roi'])} ({perf_v19['n_graded_games']} games)"
    )
    ll_note = (
        f"ML LogLoss vs DK No-Vig: `{cl_audit['ml_posted_ll']}` vs `{cl_audit['ml_market_ll']}` ({cl_audit['ml_n']}g)"
        if cl_audit["ml_posted_ll"] is not None and cl_audit["ml_market_ll"] is not None
        else "ML LogLoss Benchmark: pending"
    )
    clv_note = (
        f"CLV: **`{cl_audit['avg_clv_pp']:+.2f}pp`** ({cl_audit['beat_close_pct']:.0f}% beat close, n={cl_audit['clv_n']})"
        if cl_audit["clv_n"] > 0
        else "CLV: tracking live"
    )

    lines: List[str] = [
        "# 🏒 NHL Quantitative Betting Dashboard",
        "",
        badges_row,
        "",
        f"**Last Sync:** {time_str} | **Risk:** {config.KELLY_FRACTION:.2f}× Kelly (`{config.KELLY_MIN_RISK_UNITS:.2f}u–{config.KELLY_MAX_RISK_UNITS:.2f}u`, {config.MAX_DAILY_EXPOSURE_UNITS:.1f}u cap) | **Shrink:** Side {int(config.W_MKT_SIDE*100)}% / Tot {int(config.W_MKT_TOTAL*100)}% Mkt Prior",
        "",
        f"⚡ **Slate Pulse:** {pulse['games']} Games ({' · '.join(state_parts)}) · 🎯 **{pulse['open_plays']} Open +EV Plays** ({pulse['open_sweet']} ⭐) · 👀 {pulse['open_leans']} Leans · ⚠️ {pulse['b2b']} B2B",
        "",
        "---",
        "",
        "### 🎯 Active +EV Action Card (Open Pre-Game · Capped Kelly)",
    ]
    lines.extend(_active_plays_summary(proj_df, tomorrow_df=tomorrow_df))

    lines.extend([
        "",
        "---",
        "",
        "### 📈 Live Model Performance & P&L (All-Time Pre-Tip)",
        "",
        "| Model Segment | Record | Win % | Profit (ROI) |",
        "| :--- | :---: | :---: | :---: |",
        f"| ⭐ **Sweet Spot (EV ≥ {int(config.SWEET_SPOT_TRUE_EV_MIN*100)}%)** | {_fmt_record(perf['sweet'])} | {_fmt_pct(perf['sweet']['win_pct'])} | {_fmt_pnl_and_roi(perf['sweet']['pnl'], perf['sweet']['roi'])} |",
        f"| 🛡️ **Puck Lines (-1.5/+1.5)** | {_fmt_record(perf['pl'])} | {_fmt_pct(perf['pl']['win_pct'])} | {_fmt_pnl_and_roi(perf['pl']['pnl'], perf['pl']['roi'])} |",
        f"| 🔺 **Totals (Over/Under)** | {_fmt_record(perf['total'])} | {_fmt_pct(perf['total']['win_pct'])} | {_fmt_pnl_and_roi(perf['total']['pnl'], perf['total']['roi'])} |",
        f"| 🐶 **+EV Moneylines** | {_fmt_record(perf['ml'])} | {_fmt_pct(perf['ml']['win_pct'])} | {_fmt_pnl_and_roi(perf['ml']['pnl'], perf['ml']['roi'])} |",
        f"| 🏆 **All Pre-Tip Combined** | {_fmt_record(perf['combined'])} | {_fmt_pct(perf['combined']['win_pct'])} | {_fmt_pnl_and_roi(perf['combined']['pnl'], perf['combined']['roi'])} |",
        "",
        f"*{v19_note}*",
        f"*(Audited: {ow_w + ow_l}g · Outright: {ow_w}W–{ow_l}L [{ow_pct:.1f}%] · MAE: Side {side_mae_str} / Tot {tot_mae_str} · {ll_note} · {clv_note})*",
        "",
        "---",
        "",
        "### 📋 Today's Slate Board",
        "",
        "| Matchup (CT) | Model vs Book | Plays & Leans |",
        "| :--- | :---: | :--- |",
    ])
    lines.extend(_mobile_slate_rows(proj_df, log_lookup=log_lookup))
    lines.extend([
        "",
        "> **Legend:** 💎 ≥8.5% EV • ⭐ ≥6.0% EV • 🔥 ≥4.0% EV • 🟢 Ready (Goalies Conf/Likely) • 🟡 Wait Goalie • 👀 Lean • 🔒 Locked • 🛡️ Dog Cover • ⚔️ Fav Cover • 🔺 Over • 🔻 Under • 👑 Fav • 🐶 Dog • 🥅 (✅Conf 🟡Prob 🔄Proj)",
        "",
        "---",
        "",
    ])
    lines.extend(_previous_slate_mobile(log_df, today_et))
    lines.extend(["", "---", ""])
    lines.extend(_injury_drawer(proj_df, inj_report))
    lines.append("")

    if tomorrow_df is not None and not tomorrow_df.empty:
        lines.extend([
            "<details>",
            f"<summary><b>📅 Tomorrow's Early Look ({tomorrow_et or 'Tomorrow'} · Preview Only) — {len(tomorrow_df)} Games</b></summary>",
            "",
            "| Matchup (CT) | Model vs Book | Plays & Leans |",
            "| :--- | :---: | :--- |",
        ])
        lines.extend(_mobile_slate_rows(tomorrow_df))
        lines.extend(["", "</details>", ""])

    lines.extend(_math_drawer(proj_df))
    lines.append("")
    lines.extend(_validation_drawer(meta, log_df))
    lines.append("")
    lines.extend(_system_audit_drawer(meta, proj_df, log_df, cl_audit, today_et))
    lines.append("")

    markdown = "\n".join(lines)
    config.SIGNALS_MD.write_text(markdown, encoding="utf-8")
    config.README_MD.write_text(markdown, encoding="utf-8")
    print(f"[signals] Synced v19 dashboard to {config.SIGNALS_MD} and {config.README_MD}.")
    return markdown
