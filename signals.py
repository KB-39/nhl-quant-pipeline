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
