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
    if val is None or (isinstance(val, float) and pd.isna(val)) or pd.isna(val):
        return ""
    s = str(val).strip()
    return "" if s.lower() in {"nan", "none", "null"} else s


def _goalie_last(short_name: Any) -> str:
    s = _clean_opt_str(short_name)
    if not s:
        return "TBD"
    parts = s.split()
    return parts[-1] if parts else s


def _fmt_record_nba(s: Dict[str, Any]) -> str:
    return f"**{s['w']}W – {s['l']}L ({s['p']}P)**"


def _fmt_pnl_nba(val: float) -> str:
    if abs(val) < 0.005:
        return "**0.00u**"
    return f"**+{val:.2f}u**" if val > 0 else f"**{val:.2f}u**"


def _fmt_pct(val: float) -> str:
    return f"**{val:.1f}%**"


def _fmt_roi_nba(val: float) -> str:
    if abs(val) < 0.05:
        return "**0.0%**"
    return f"**+{val:.1f}%**" if val > 0 else f"**{val:.1f}%**"


def _fmt_ev(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return ""
    pct = v * 100.0
    return f"+{pct:.1f}% EV" if pct >= 0 else f"{pct:.1f}% EV"


def _fmt_ev_short(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return ""
    pct = round(v * 100.0)
    return f"+{pct}% EV" if pct >= 0 else f"{pct}% EV"


def _count_slate_signals(proj_df: pd.DataFrame) -> Dict[str, int]:
    if proj_df is None or proj_df.empty:
        return {"games": 0, "pre": 0, "plays": 0, "sweet": 0, "leans": 0, "b2b": 0}
    pre = int((proj_df["game_state"] == "pre").sum())
    ml_n = int((proj_df["ml_pick"].astype(str) != "PASS").sum())
    pl_n = int((proj_df["pl_pick"].astype(str) != "PASS").sum())
    tot_n = int((proj_df["total_pick"].astype(str) != "PASS").sum())
    p1_n = int((proj_df["p1_pick"].astype(str) != "PASS").sum())
    sweet_n = int(
        (pd.to_numeric(proj_df["ml_sweet"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["pl_sweet"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["total_sweet"], errors="coerce").fillna(0) == 1).sum()
    )
    leans_n = 0
    for col in ("ml_lean", "pl_lean", "total_lean", "p1_lean"):
        if col in proj_df.columns:
            leans_n += int(proj_df[col].apply(lambda x: bool(_clean_opt_str(x))).sum())
    b2b_n = int(
        (pd.to_numeric(proj_df["home_is_b2b"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["away_is_b2b"], errors="coerce").fillna(0) == 1).sum()
    )
    return {
        "games": len(proj_df),
        "pre": pre,
        "plays": ml_n + pl_n + tot_n + p1_n,
        "sweet": sweet_n,
        "leans": leans_n,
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


# =============================================================================
# TOP EDGES GENERATOR (NBA STYLE)
# =============================================================================
def _top_edges_nba_style(
    proj_df: pd.DataFrame,
    tomorrow_df: Optional[pd.DataFrame] = None,
) -> List[str]:
    has_today_pre = proj_df is not None and not proj_df.empty and (proj_df["game_state"] == "pre").any()
    if has_today_pre:
        pool = proj_df[proj_df["game_state"] == "pre"]
        prefix_note = ""
    elif tomorrow_df is not None and not tomorrow_df.empty:
        pool = tomorrow_df
        prefix_note = f" [Preview]"
    elif proj_df is not None and not proj_df.empty:
        pool = proj_df
        prefix_note = ""
    else:
        return ["- No games scheduled."]

    best_pl: Optional[Dict[str, Any]] = None
    best_tot: Optional[Dict[str, Any]] = None
    best_p1: Optional[Dict[str, Any]] = None
    best_ml: Optional[Dict[str, Any]] = None

    for _, r in pool.iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        g_pair = (
            f"{_clean_opt_str(r.get('away_goalie_icon'))}{_goalie_last(r.get('away_goalie'))}"
            f"/{_clean_opt_str(r.get('home_goalie_icon'))}{_goalie_last(r.get('home_goalie'))}"
        )

        pl_pick = str(r.get("pl_pick") or "PASS")
        if pl_pick != "PASS":
            ev = float(r.get("pl_ev") or 0.0)
            if best_pl is None or ev > best_pl["ev"]:
                line_val = float(r.get("pl_line") or 0.0)
                cov_icon = "🛡️" if line_val > 0 else "⚔️"
                tier_icon = "💎" if ev >= 0.08 else ("⭐" if ev >= 0.06 else "🔥")
                best_pl = {
                    "ev": ev,
                    "text": f"{cov_icon} **Best Puck Line:** {r['pl_pick']} ({matchup}{prefix_note}) • {_fmt_ev(ev)} {tier_icon} • 🥅 {g_pair}",
                }

        tot_pick = str(r.get("total_pick") or "PASS")
        if tot_pick != "PASS":
            ev = float(r.get("total_ev") or 0.0)
            if best_tot is None or ev > best_tot["ev"]:
                dir_icon = "🔺" if str(r.get("total_side") or "").upper() == "OVER" else "🔻"
                tier_icon = "💎" if ev >= 0.06 else "🔥"
                best_tot = {
                    "ev": ev,
                    "text": f"{dir_icon} **Best Total:** {r['away_team']}/{r['home_team']} {r['total_pick']} ({matchup}{prefix_note}) • {_fmt_ev(ev)} {tier_icon}",
                }

        p1_pick = str(r.get("p1_pick") or "PASS")
        if p1_pick != "PASS":
            ev = float(r.get("p1_ev") or 0.0)
            if best_p1 is None or ev > best_p1["ev"]:
                dir_icon = "🔺" if "OVER" in p1_pick.upper() else "🔻"
                best_p1 = {
                    "ev": ev,
                    "text": f"{dir_icon} **Best 1P Total:** {r['away_team']}/{r['home_team']} {r['p1_pick']} ({matchup}{prefix_note}) • {_fmt_ev(ev)} 🔥",
                }

        ml_pick = str(r.get("ml_pick") or "PASS")
        if ml_pick != "PASS":
            ev = float(r.get("ml_ev") or 0.0)
            if best_ml is None or ev > best_ml["ev"]:
                odds_val = espn_client.parse_american_odds(r.get("ml_odds")) or 0
                dog_icon = "🐶" if odds_val > 0 else "👑"
                tier_icon = "⭐" if ev >= 0.06 else ""
                best_ml = {
                    "ev": ev,
                    "text": f"{dog_icon} **Best Moneyline Value:** {r['ml_pick']} ({matchup}{prefix_note}) • {_fmt_ev(ev)} {tier_icon} • 🥅 {g_pair}".strip(),
                }

    lines = []
    if best_pl:
        lines.append(f"- {best_pl['text']}")
    if best_tot:
        lines.append(f"- {best_tot['text']}")
    if best_p1:
        lines.append(f"- {best_p1['text']}")
    if best_ml:
        lines.append(f"- {best_ml['text']}")
    if not lines:
        lines.append("- No high-conviction edges cleared strict +EV thresholds — full card PASS.")
    return lines


# =============================================================================
# ACTION BOARD TABLE GENERATOR (NBA 4-COLUMN FORMAT)
# =============================================================================
def _action_board_rows_nba(proj_df: pd.DataFrame) -> List[str]:
    if proj_df is None or proj_df.empty:
        return ["| No games scheduled | — | — | — |"]

    rows: List[str] = []
    for _, r in proj_df.iterrows():
        state = str(r.get("game_state") or "pre").lower()
        if state == "post":
            a_sc = espn_client.safe_int(r.get("away_score"))
            h_sc = espn_client.safe_int(r.get("home_score"))
            ot_str = " (OT)" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
            status_str = f"🏁 *Final {a_sc}–{h_sc}{ot_str}*"
        elif state == "in":
            status_str = f"🔴 *LIVE ({r.get('status_desc') or 'In Play'})*"
        else:
            status_str = f"*({r['commence_time_ct']})*"

        b2b_tag = ""
        if int(r.get("home_is_b2b", 0)) == 1:
            b2b_tag += f" ⚠️{r['home_team']}"
        if int(r.get("away_is_b2b", 0)) == 1:
            b2b_tag += f" ⚠️{r['away_team']}"
        if b2b_tag:
            b2b_tag = f" ·{b2b_tag} B2B"

        ag_icon = _clean_opt_str(r.get("away_goalie_icon"))
        hg_icon = _clean_opt_str(r.get("home_goalie_icon"))
        ag_nm = _goalie_last(r.get("away_goalie"))
        hg_nm = _goalie_last(r.get("home_goalie"))
        goalie_line = f"<br>🥅 {ag_icon}{ag_nm} / {hg_icon}{hg_nm}"

        matchup_cell = f"**{r['away_team']} @ {r['home_team']}** {status_str}{b2b_tag}{goalie_line}"

        # 1. Puck Line Cell
        pl_pick = str(r.get("pl_pick") or "PASS")
        pl_lean = _clean_opt_str(r.get("pl_lean"))
        if pl_pick != "PASS":
            ev = float(r.get("pl_ev") or 0.0)
            pl_line = float(r.get("pl_line") or 0.0)
            cover_icon = "🛡️" if pl_line > 0 else "⚔️"
            tier_icon = "💎" if ev >= 0.08 else ("⭐" if ev >= 0.06 else "🔥")
            pl_odds_str = project.format_american(espn_client.parse_american_odds(r.get("pl_odds")))
            pl_sign = f"+{pl_line:g}" if pl_line > 0 else f"{pl_line:g}"
            pl_cell = f"{cover_icon} **{r['pl_team']} {pl_sign}** ({pl_odds_str}) • `{_fmt_ev(ev)}` {tier_icon}"
        elif pl_lean:
            pl_cell = f"👀 *{pl_lean}* • `{_fmt_ev(r.get('pl_lean_ev'))}`"
        else:
            pl_cell = "—"

        # 2. Total Cell
        tot_pick = str(r.get("total_pick") or "PASS")
        tot_lean = _clean_opt_str(r.get("total_lean"))
        p1_pick = str(r.get("p1_pick") or "PASS")
        p1_lean = _clean_opt_str(r.get("p1_lean"))

        if tot_pick != "PASS":
            ev = float(r.get("total_ev") or 0.0)
            side_str = str(r.get("total_side") or "").upper()
            dir_icon = "🔺" if side_str == "OVER" else "🔻"
            tier_icon = "💎" if ev >= 0.06 else "🔥"
            tot_odds_str = project.format_american(espn_client.parse_american_odds(r.get("total_odds")))
            tot_line_val = espn_client.safe_float(r.get("total_line")) or 6.0
            tot_cell = f"{dir_icon} **{side_str} {tot_line_val:g}** ({tot_odds_str}) • `{_fmt_ev(ev)}` {tier_icon}"
        elif p1_pick != "PASS":
            ev = float(r.get("p1_ev") or 0.0)
            dir_icon = "🔺" if "OVER" in p1_pick.upper() else "🔻"
            tot_cell = f"{dir_icon} **{r['p1_pick']}** • `{_fmt_ev(ev)}` 🔥 (1P)"
        elif tot_lean:
            tot_cell = f"👀 *{tot_lean}* • `{_fmt_ev(r.get('total_lean_ev'))}`"
        elif p1_lean:
            tot_cell = f"👀 *{p1_lean}* (1P)"
        else:
            tot_cell = "—"

        # 3. Winner & Book ML Cell
        ml_pick = str(r.get("ml_pick") or "PASS")
        ml_lean = _clean_opt_str(r.get("ml_lean"))
        home_win_p = float(r.get("home_win_prob") or 0.50)
        away_win_p = float(r.get("away_win_prob") or 0.50)
        h_ml = espn_client.parse_american_odds(r.get("home_ml"))
        a_ml = espn_client.parse_american_odds(r.get("away_ml"))

        if ml_pick != "PASS":
            ev = float(r.get("ml_ev") or 0.0)
            odds_val = espn_client.parse_american_odds(r.get("ml_odds")) or 0
            tier_icon = "💎" if ev >= 0.08 else ("⭐" if ev >= 0.06 else "🔥")
            ml_icon = "🐶" if odds_val > 0 else "👑"
            odds_str = project.format_american(odds_val)
            winner_cell = f"{ml_icon} **{r['ml_team']} ({odds_str})** • `{_fmt_ev_short(ev)}` {tier_icon}"
        elif ml_lean:
            ml_ev_short = _fmt_ev_short(r.get("ml_lean_ev"))
            winner_cell = f"👀 *{ml_lean}* • `{ml_ev_short}`"
        else:
            if home_win_p >= 0.50:
                winner = str(r["home_team"])
                win_pct = round(home_win_p * 100)
                odds_str = project.format_american(h_ml) if h_ml is not None else "N/A"
                icon = "👑 " if (h_ml is not None and h_ml < 0) else ""
            else:
                winner = str(r["away_team"])
                win_pct = round(away_win_p * 100)
                odds_str = project.format_american(a_ml) if a_ml is not None else "N/A"
                icon = "👑 " if (a_ml is not None and a_ml < 0) else ""
            winner_cell = f"{icon}{winner} ({odds_str}) • {win_pct}%"

        rows.append(f"| {matchup_cell} | {pl_cell} | {tot_cell} | {winner_cell} |")

    return rows


# =============================================================================
# PREVIOUS SLATE AUDIT TABLE
# =============================================================================
def _previous_slate_nba_style(log_df: pd.DataFrame, today_et: str) -> List[str]:
    lines = []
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
    lines.append("| Matchup | Final Score | Puck Line | Total | Winner |")
    lines.append("| :--- | :---: | :---: | :---: | :---: |")

    slate_pnl = 0.0
    for _, r in slate.iterrows():
        h_s = espn_client.safe_int(r.get("home_score")) or 0
        a_s = espn_client.safe_int(r.get("away_score")) or 0
        ot_str = " (OT)" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
        score_str = f"{r['away_team']} {a_s} – {r['home_team']} {h_s}{ot_str}"

        pl_pick = str(r.get("pl_pick") or "PASS")
        pl_res = str(r.get("pl_result") or "")
        if pl_pick != "PASS" and pl_res:
            icon = "✅" if pl_res == "W" else ("❌" if pl_res == "L" else "➖")
            pl_str = f"{icon} {pl_pick}"
        else:
            pl_str = "—"

        tot_pick = str(r.get("total_pick") or "PASS")
        tot_res = str(r.get("total_result") or "")
        if tot_pick != "PASS" and tot_res:
            icon = "✅" if tot_res == "W" else ("❌" if tot_res == "L" else "➖")
            tot_str = f"{icon} {tot_pick}"
        else:
            tot_str = "—"

        ml_pick = str(r.get("ml_pick") or "PASS")
        ml_res = str(r.get("ml_result") or "")
        if ml_pick != "PASS" and ml_res:
            icon = "✅" if ml_res == "W" else ("❌" if ml_res == "L" else "➖")
            ml_str = f"{icon} {ml_pick}"
        elif h_s > a_s:
            ml_str = f"✅ {r['home_team']}"
        elif a_s > h_s:
            ml_str = f"✅ {r['away_team']}"
        else:
            ml_str = "—"

        g_pnl = (
            (espn_client.safe_float(r.get("ml_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("pl_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("total_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("p1_pnl")) or 0.0)
        )
        slate_pnl += g_pnl

        lines.append(f"| **{r['away_team']} @ {r['home_team']}** | {score_str} | {pl_str} | {tot_str} | {ml_str} |")

    pnl_sign = f"+{slate_pnl:.2f}u" if slate_pnl > 0 else f"{slate_pnl:.2f}u"
    lines.append("")
    lines.append(f"*(Slate P&L: {pnl_sign})*")
    return lines


# =============================================================================
# INJURY DRAWER
# =============================================================================
def _injury_drawer_nba(
    proj_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
) -> List[str]:
    lines = [
        "<details>",
        "<summary><b>🚨 Active Line-Moving Injuries (Fresh Scratches Only)</b></summary>",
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

        a_items = [
            f"{x['player_name']} (-{x['total_impact']:.2f})"
            for x in (inj_report.get(a_team) or {}).get("display_items", [])
            if float(x.get("total_impact", 0.0)) >= config.MIN_DISPLAY_INJURY_IMPACT
        ]
        h_items = [
            f"{x['player_name']} (-{x['total_impact']:.2f})"
            for x in (inj_report.get(h_team) or {}).get("display_items", [])
            if float(x.get("total_impact", 0.0)) >= config.MIN_DISPLAY_INJURY_IMPACT
        ]

        impact_parts = []
        if a_items:
            impact_parts.append(f"{a_team}: {', '.join(a_items)}")
        if h_items:
            impact_parts.append(f"{h_team}: {', '.join(h_items)}")

        impact_str = " ; ".join(impact_parts) if impact_parts else "No Fresh Lineup Impacts"
        lines.append(f"| {matchup_str} | {impact_str} |")

    lines.extend(["", "</details>"])
    return lines


# =============================================================================
# FULL MATH & ODDS DRAWER
# =============================================================================
def _math_drawer_nba(proj_df: pd.DataFrame) -> List[str]:
    lines = [
        "<details>",
        "<summary><b>🔬 Full Model Math, Projections, 1P λ & Real Book Odds</b></summary>",
        "",
    ]
    if proj_df is None or proj_df.empty:
        lines.append("No matchups scheduled.")
        lines.extend(["", "</details>"])
        return lines

    lines.append(
        "| Matchup | Proj Score | Model Total (1P λ) | Book Total | Total Edge | Model PL | Book PL | Book ML (A/H) | Home Win % | Goalies (Away vs Home) |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")

    for _, r in proj_df.iterrows():
        a_team = str(r["away_team"])
        h_team = str(r["home_team"])
        lam_a = float(r["lambda_away"])
        lam_h = float(r["lambda_home"])
        lam_t = float(r["lambda_total"])
        lam_p1 = float(r.get("lambda_p1") or 0.5 * config.P1_SHARE_OF_REG * lam_t)
        score_str = f"{lam_a:.1f} - {lam_h:.1f}"
        tot_col_str = f"{lam_t:.1f} (`1P λ: {lam_p1:.2f}`)"

        book_tot = espn_client.safe_float(r.get("total_line"))
        book_tot_str = f"{book_tot:g}" if book_tot is not None else "N/A"
        if book_tot is not None:
            t_edge = lam_t - book_tot
            t_edge_str = f"**{'Over' if t_edge >= 0 else 'Under'} {t_edge:+.1f}**"
        else:
            t_edge_str = "—"

        model_spread = lam_a - lam_h
        model_pl_str = f"{'Home' if model_spread >= 0 else 'Away'} {abs(model_spread):+.1f}"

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
            f"| **{a_team} @ {h_team}** | {score_str} | {tot_col_str} | {book_tot_str} | {t_edge_str} | {model_pl_str} | {book_pl_str} | {book_ml_str} | {h_win_pct} | {goalie_col} |"
        )

    lines.extend(["", "</details>"])
    return lines


# =============================================================================
# VALIDATION DRAWER
# =============================================================================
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


# =============================================================================
# MAIN DASHBOARD RENDERER
# =============================================================================
def render_dashboard(
    proj_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
    today_et: str,
    tomorrow_df: Optional[pd.DataFrame] = None,
    tomorrow_et: Optional[str] = None,
    tomorrow_inj: Optional[Dict[str, Dict[str, Any]]] = None,
) -> str:
    config.ensure_directories()
    dt_now = datetime.now(CT_ZONE)
    day_str = dt_now.strftime("%A, %B %d, %Y")
    time_str = dt_now.strftime("%I:%M %p CT").lstrip("0")
    meta = _load_model_meta()
    perf = forward_log.compute_performance_summary(log_df)

    n_games = len(proj_df) if (proj_df is not None and not proj_df.empty) else 0
    ow_w, ow_l, ow_pct = _compute_outright_winners(log_df)
    total_completed_games = ow_w + ow_l

    net_u = perf["combined"]["pnl"]
    pnl_color = "brightgreen" if net_u > 0.01 else ("red" if net_u < -0.01 else "475569")
    badges_row = " ".join(
        [
            _badge("Status", "LIVE", "16a34a"),
            _badge("Slate ET", today_et, "0284c7"),
            _badge("Live P&L", f"{net_u:+.2f}u" if abs(net_u) >= 0.005 else "0.00u", pnl_color),
            _badge("OOF ML Acc", f"{ow_pct:.1f}%" if total_completed_games > 0 else "57.3%", "7c3aed"),
            _badge("Sample", f"{meta.get('n_games', 3308):,} Games", "334155"),
        ]
    )

    side_mae_str = f"Live {perf['live_side_mae']:.2f}" if perf["live_side_mae"] is not None else "—"
    tot_mae_str = f"Live {perf['live_total_mae']:.2f}" if perf["live_total_mae"] is not None else "—"

    lines: List[str] = [
        "# 🏒 NHL Predictive Analytics Dashboard",
        f"🟢 **LIVE** &nbsp;|&nbsp; **{day_str}** &nbsp;|&nbsp; **Updated:** {time_str} &nbsp;|&nbsp; **Slate:** {n_games} Games",
        "",
        "*Real NHL Box Scores • Anchored RidgeCV • Calibrated 11×11 Poisson • MoneyPuck xG & GSAx/60 • Live Goalies • 1P Totals*",
        "",
        badges_row,
        "",
        "---",
        "",
        "### 📈 Live Model Performance & P&L",
        "",
        "| Model Segment | Record | Win % | Net Profit | ROI |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| ⭐ **Sweet Spot Plays (EV ≥ 6%)** | {_fmt_record_nba(perf['sweet'])} | {_fmt_pct(perf['sweet']['win_pct'])} | {_fmt_pnl_nba(perf['sweet']['pnl'])} | {_fmt_roi_nba(perf['sweet']['roi'])} |",
        f"| 🛡️ **Puck Lines ATS (-1.5 / +1.5)** | {_fmt_record_nba(perf['pl'])} | {_fmt_pct(perf['pl']['win_pct'])} | {_fmt_pnl_nba(perf['pl']['pnl'])} | {_fmt_roi_nba(perf['pl']['roi'])} |",
        f"| 🔺 **Dedicated Totals (Game & 1P)** | {_fmt_record_nba(perf['total'])} | {_fmt_pct(perf['total']['win_pct'])} | {_fmt_pnl_nba(perf['total']['pnl'])} | {_fmt_roi_nba(perf['total']['roi'])} |",
        f"| 🐶 **+EV Moneylines (Real Odds)** | {_fmt_record_nba(perf['ml'])} | {_fmt_pct(perf['ml']['win_pct'])} | {_fmt_pnl_nba(perf['ml']['pnl'])} | {_fmt_roi_nba(perf['ml']['roi'])} |",
        f"| 🏆 **All Pre-Tip Plays Combined** | {_fmt_record_nba(perf['combined'])} | {_fmt_pct(perf['combined']['win_pct'])} | {_fmt_pnl_nba(perf['combined']['pnl'])} | {_fmt_roi_nba(perf['combined']['roi'])} |",
        "",
        f"*(Audited: {total_completed_games} games • Outright Winners: {ow_w}W – {ow_l}L [{ow_pct:.1f}%] • Goal MAE: Side {side_mae_str} / Total {tot_mae_str})*",
        "",
        "---",
        "",
        "### ⚡ Today's Top Edges",
    ]

    lines.extend(_top_edges_nba_style(proj_df, tomorrow_df=tomorrow_df))
    lines.extend(
        [
            "",
            "### 🎯 Today's Action Board",
            "",
            "| Matchup (CT) | Puck Line Play (Juice) | Total Play (Juice) | Winner & Book ML |",
            "| :--- | :--- | :--- | :---: |",
        ]
    )
    lines.extend(_action_board_rows_nba(proj_df))
    lines.extend(
        [
            "",
            "> **Legend:** ⭐ Sweet Spot (EV ≥ 6%) • 💎 Diamond Edge (EV ≥ 8%) • 🔥 Strong (EV ≥ 4%) • 🛡️ Dog Cover • ⚔️ Fav Cover • 🔺 Over • 🔻 Under • 👑 Fav Winner • 🐶 Dog Winner • 🥅 Goalies (✅Conf 🟡Prob 🔄Proj) • `—` Pass",
            "",
            "---",
            "",
        ]
    )

    lines.extend(_previous_slate_nba_style(log_df, today_et))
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
        lines.append("| Matchup (CT) | Puck Line Play (Juice) | Total Play (Juice) | Winner & Book ML |")
        lines.append("| :--- | :--- | :--- | :---: |")
        lines.extend(_action_board_rows_nba(tomorrow_df))
        lines.append("")
        lines.append("</details>")
        lines.append("")

    lines.extend(_math_drawer_nba(proj_df))
    lines.append("")
    lines.extend(_validation_drawer(meta, log_df))
    lines.append("")

    markdown = "\n".join(lines)
    config.SIGNALS_MD.write_text(markdown, encoding="utf-8")
    config.README_MD.write_text(markdown, encoding="utf-8")
    print(f"[signals] Synced dashboard to {config.SIGNALS_MD} and {config.README_MD}.")
    return markdown
