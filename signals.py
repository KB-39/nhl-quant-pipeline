from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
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

    edges: List[Dict[str, Any]] = []
    leans: List[Dict[str, Any]] = []

    for _, r in pool.iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        lam_pair = f"{float(r['lambda_away']):.2f}–{float(r['lambda_home']):.2f}"
        tag = prefix_note if r["game_state"] == "pre" else f" [{str(r['game_state']).upper()}]"
        g_pair = (
            f"{_clean_opt_str(r.get('away_goalie_icon'))}{_goalie_last(r.get('away_goalie'))}"
            f"/{_clean_opt_str(r.get('home_goalie_icon'))}{_goalie_last(r.get('home_goalie'))}"
        )

        for pick_col, ev_col, prob_col, imp_col in [
            ("ml_pick", "ml_ev", "ml_prob", "ml_imp_prob"),
            ("pl_pick", "pl_ev", "pl_prob", "pl_imp_prob"),
            ("total_pick", "total_ev", "total_prob", "total_imp_prob"),
            ("p1_pick", "p1_ev", "p1_prob", "p1_imp_prob"),
        ]:
            p_val = str(r.get(pick_col) or "PASS")
            if p_val != "PASS":
                ev = float(r.get(ev_col) or 0.0)
                is_sweet = int(r.get(pick_col.replace("pick", "sweet"), 0) or 0) == 1
                icon = "🔥" if is_sweet else "🟢"
                edges.append(
                    {
                        "ev": ev,
                        "line": (
                            f"- {icon} **{p_val}** ({matchup}{tag}) — "
                            f"Model {float(r.get(prob_col, 0.5)) * 100:.1f}% vs Book {float(r.get(imp_col, 0.5)) * 100:.1f}% "
                            f"(**+{ev * 100:.1f}% EV**) · 🥅 {g_pair}"
                        ),
                    }
                )

        for lean_col, le_ev_col in [("ml_lean", "ml_lean_ev"), ("pl_lean", "pl_lean_ev"), ("total_lean", "total_lean_ev"), ("p1_lean", "p1_lean_ev")]:
            l_val = _clean_opt_str(r.get(lean_col))
            if l_val:
                ev = float(r.get(le_ev_col) or 0.0)
                leans.append(
                    {
                        "ev": ev,
                        "line": f"- 👀 *Lean:* **{l_val}** ({matchup}{tag}) · **+{ev * 100:.1f}% EV** · 🥅 {g_pair}",
                    }
                )

    if edges:
        edges.sort(key=lambda x: x["ev"], reverse=True)
        return [item["line"] for item in edges[:3]]
    if leans:
        leans.sort(key=lambda x: x["ev"], reverse=True)
        return [item["line"] for item in leans[:3]]
    return ["- ⚪ No high-conviction edges found — full card PASS."]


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
            p1_odds = espn_client.parse_american_odds(r.get("p1_odds"))
            if p1_odds == -110 or p1_odds is None:
                tot_cell = f"🔺 **{p1_pick}** • `{int(float(r['p1_prob'])*100)}% Prob` (1P)"
            else:
                tot_cell = f"🔺 **{p1_pick}** • `{_fmt_ev(r.get('p1_ev'))}` (1P)"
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


# [Note: Keep _previous_slate_nba_style, _injury_drawer_nba, _math_drawer_nba, _validation_drawer as in previous turn]
# ... [These sections of the file remain identical to previous response] ...
