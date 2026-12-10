from __future__ import annotations

import json
from datetime import datetime
from typing import Any, Dict, List, Optional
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


def _fmt_record(s: Dict[str, Any]) -> str:
    if s["p"] > 0:
        return f"{s['w']}-{s['l']}-{s['p']}"
    return f"{s['w']}-{s['l']}"


def _fmt_units(val: float) -> str:
    if abs(val) < 0.005:
        return "0.00u"
    return f"+{val:.2f}u" if val > 0 else f"{val:.2f}u"


def _fmt_pct(val: float) -> str:
    return f"{val:.1f}%"


def _fmt_roi(val: float) -> str:
    if abs(val) < 0.05:
        return "0.0%"
    return f"+{val:.1f}%" if val > 0 else f"{val:.1f}%"


def _fmt_ev(ev: Any) -> str:
    v = espn_client.safe_float(ev)
    if v is None:
        return ""
    pct = v * 100.0
    return f"+{pct:.1f}% EV" if pct >= 0 else f"{pct:.1f}% EV"


def _top_edges_lines(proj_df: pd.DataFrame) -> List[str]:
    """Build concise 3-line Today's Top Edges summary ranked by EV_Edge%."""
    if proj_df is None or proj_df.empty:
        return ["- No NHL games scheduled on today's slate."]

    edges: List[Dict[str, Any]] = []
    for _, r in proj_df.iterrows():
        matchup = f"{r['away_team']} @ {r['home_team']}"
        lam_pair = f"{float(r['lambda_away']):.2f}–{float(r['lambda_home']):.2f}"

        if str(r.get("ml_pick") or "PASS") != "PASS":
            ev = float(r["ml_ev"])
            edges.append(
                {
                    "ev": ev,
                    "sweet": int(r.get("ml_sweet", 0)) == 1,
                    "line": (
                        f"- **{r['ml_pick']}** ({matchup}) — "
                        f"Model {float(r['ml_prob']) * 100:.1f}% vs Book {float(r['ml_imp_prob']) * 100:.1f}% "
                        f"(**+{ev * 100:.1f}% EV**) · λ {lam_pair}"
                    ),
                }
            )
        if str(r.get("pl_pick") or "PASS") != "PASS":
            ev = float(r["pl_ev"])
            edges.append(
                {
                    "ev": ev,
                    "sweet": int(r.get("pl_sweet", 0)) == 1,
                    "line": (
                        f"- **{r['pl_pick']}** ({matchup}) — "
                        f"Model {float(r['pl_prob']) * 100:.1f}% vs Book {float(r['pl_imp_prob']) * 100:.1f}% "
                        f"(**+{ev * 100:.1f}% EV**) · λ {lam_pair}"
                    ),
                }
            )
        if str(r.get("total_pick") or "PASS") != "PASS":
            ev = float(r["total_ev"])
            edges.append(
                {
                    "ev": ev,
                    "sweet": int(r.get("total_sweet", 0)) == 1,
                    "line": (
                        f"- **{r['total_pick']}** ({matchup}) — "
                        f"Model {float(r['total_prob']) * 100:.1f}% vs Book {float(r['total_imp_prob']) * 100:.1f}% "
                        f"(**+{ev * 100:.1f}% EV**) · λ_tot {float(r['lambda_total']):.2f}"
                    ),
                }
            )

    if not edges:
        return ["- No plays cleared today's strict +EV% and probability thresholds — full slate PASS."]

    edges.sort(key=lambda x: x["ev"], reverse=True)
    out: List[str] = []
    for item in edges[:3]:
        tag = " [Sweet Spot]" if item["sweet"] else ""
        out.append(f"{item['line']}{tag}")
    return out


def _action_board_rows(proj_df: pd.DataFrame) -> List[str]:
    """Build clean 4-column Action Board rows using '—' for passes."""
    if proj_df is None or proj_df.empty:
        return ["| No games scheduled | — | — | — |"]

    rows: List[str] = []
    for _, r in proj_df.iterrows():
        m_str = f"**{r['away_team']} @ {r['home_team']}** ({r['commence_time_ct']})"

        # Puck Line column
        pl_pick = str(r.get("pl_pick") or "PASS")
        if pl_pick != "PASS":
            pl_col = f"**{pl_pick}** ({_fmt_ev(r.get('pl_ev'))})"
        else:
            pl_col = "—"

        # Total column
        tot_pick = str(r.get("total_pick") or "PASS")
        if tot_pick != "PASS":
            tot_col = f"**{tot_pick}** ({_fmt_ev(r.get('total_ev'))})"
        else:
            tot_col = "—"

        # Moneyline & Book Odds column
        ml_pick = str(r.get("ml_pick") or "PASS")
        a_ml = project.format_american(espn_client.parse_american_odds(r.get("away_ml")))
        h_ml = project.format_american(espn_client.parse_american_odds(r.get("home_ml")))
        t_line = espn_client.safe_float(r.get("total_line"))
        t_str = f"O/U {t_line:g}" if t_line is not None else "O/U N/A"

        if ml_pick != "PASS":
            ml_col = f"**{ml_pick}** ({_fmt_ev(r.get('ml_ev'))}) · {t_str}"
        elif a_ml != "N/A" and h_ml != "N/A":
            ml_col = f"— · {r['away_team']} {a_ml} / {r['home_team']} {h_ml} · {t_str}"
        else:
            ml_col = f"— · {t_str}"

        rows.append(f"| {m_str} | {pl_col} | {tot_col} | {ml_col} |")

    return rows


def _previous_slate_section(log_df: pd.DataFrame, today_et: str) -> List[str]:
    """Render Previous Slate Results audit from forward_log.csv."""
    lines = ["## Previous Slate Results", ""]
    if log_df is None or log_df.empty:
        lines.append("No prior logged slate available yet — tracking begins with today's card.")
        return lines

    prev = log_df[
        (log_df["game_date_et"].astype(str) < str(today_et))
        & (log_df["final_state"] == "post")
    ].copy()
    if prev.empty:
        lines.append("No completed prior logged slate yet — awaiting final scores.")
        return lines

    last_date = str(prev["game_date_et"].max())
    slate = prev[prev["game_date_et"].astype(str) == last_date].copy()
    lines.append(f"**Audited Date (ET):** {last_date} ({len(slate)} Games)")
    lines.append("")
    lines.append("| Matchup | Final | Moneyline | Puck Line | Total | Game P&L |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    def fmt_leg(pick: Any, res: Any, pnl: Any) -> str:
        p_str = str(pick or "PASS")
        if p_str == "PASS":
            return "—"
        r_str = str(res or "")
        val = espn_client.safe_float(pnl) or 0.0
        return f"{p_str} · **{r_str}** ({_fmt_units(val)})"

    slate_pnl = 0.0
    for _, r in slate.iterrows():
        h_s = espn_client.safe_int(r.get("home_score"))
        a_s = espn_client.safe_int(r.get("away_score"))
        ot_tag = " (OT/SO)" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
        score_str = f"{r['away_team']} {a_s} – {r['home_team']} {h_s}{ot_tag}"

        ml_str = fmt_leg(r.get("ml_pick"), r.get("ml_result"), r.get("ml_pnl"))
        pl_str = fmt_leg(r.get("pl_pick"), r.get("pl_result"), r.get("pl_pnl"))
        tot_str = fmt_leg(r.get("total_pick"), r.get("total_result"), r.get("total_pnl"))

        g_pnl = (
            (espn_client.safe_float(r.get("ml_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("pl_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("total_pnl")) or 0.0)
        )
        slate_pnl += g_pnl
        pnl_str = "—" if (ml_str == "—" and pl_str == "—" and tot_str == "—") else _fmt_units(g_pnl)

        lines.append(
            f"| {r['away_team']} @ {r['home_team']} | {score_str} | {ml_str} | {pl_str} | {tot_str} | {pnl_str} |"
        )

    lines.append("")
    lines.append(f"**Previous Slate Net P&L:** **{_fmt_units(slate_pnl)}**")
    return lines


def _injury_drawer(
    proj_df: pd.DataFrame, inj_report: Dict[str, Dict[str, Any]]
) -> List[str]:
    """Collapsible drawer displaying only real >= 0.10G injuries & B2B goalie risks."""
    lines = [
        "<details>",
        "<summary>Active Injuries & B2B Goalie Adjustments (Impact >= 0.10G)</summary>",
        "",
    ]

    if proj_df is None or proj_df.empty or not inj_report:
        lines.append("No active slate injury adjustments to display.")
        lines.append("")
        lines.append("</details>")
        return lines

    slate_teams: List[str] = []
    for _, r in proj_df.iterrows():
        for t in (str(r["away_team"]), str(r["home_team"])):
            if t not in slate_teams:
                slate_teams.append(t)

    rows: List[str] = []
    for team in slate_teams:
        rep = inj_report.get(team) or {}
        for item in rep.get("display_items") or []:
            imp = float(item.get("total_impact", 0.0))
            if imp < config.MIN_DISPLAY_INJURY_IMPACT:
                continue
            rows.append(
                f"| {team} | {item['player_name']} ({item['position']}) | "
                f"{item['status']} | -{imp:.2f}G | {item.get('note', '')} |"
            )

    if not rows:
        lines.append(
            "No high-impact (>= 0.10G) absences or B2B goalie cliffs flagged on today's slate. "
            "(Long-term >14d IR players are baked into team baselines and suppressed.)"
        )
    else:
        lines.append("| Team | Player | Status | Goal Impact | Context |")
        lines.append("| :--- | :--- | :--- | :--- | :--- |")
        lines.extend(rows)

    lines.append("")
    lines.append("</details>")
    return lines


def _math_drawer(proj_df: pd.DataFrame) -> List[str]:
    """Collapsible drawer with full Poisson lambdas & exact win/cover/total probabilities."""
    lines = [
        "<details>",
        "<summary>Full Matchup Math & Exact Poisson Probabilities</summary>",
        "",
    ]
    if proj_df is None or proj_df.empty:
        lines.append("No matchups on today's slate.")
        lines.append("")
        lines.append("</details>")
        return lines

    lines.append(
        "| Matchup | λ Away / λ Home | λ Total | Win% (A / H) | PL -1.5% (A / H) | "
        "O/U% (Over / Under) | Reg Tie% | B2B |"
    )
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

    for _, r in proj_df.iterrows():
        a_team = str(r["away_team"])
        h_team = str(r["home_team"])
        lam_str = f"{float(r['lambda_away']):.2f} / {float(r['lambda_home']):.2f}"
        tot_str = f"{float(r['lambda_total']):.2f}"
        win_str = f"{float(r['away_win_prob']) * 100:.1f}% / {float(r['home_win_prob']) * 100:.1f}%"

        # Show -1.5 probabilities via exact grid margin logic for transparency
        grid_info = project.build_poisson_grid(float(r["lambda_home"]), float(r["lambda_away"]))
        pl_str = (
            f"{grid_info['p_away_minus_1_5'] * 100:.1f}% / "
            f"{grid_info['p_home_minus_1_5'] * 100:.1f}%"
        )
        ou_str = f"{float(r['over_prob']) * 100:.1f}% / {float(r['under_prob']) * 100:.1f}%"
        tie_str = f"{float(r['reg_tie_prob']) * 100:.1f}%"

        b2b_flags = []
        if int(r.get("away_is_b2b", 0)) == 1:
            b2b_flags.append(a_team)
        if int(r.get("home_is_b2b", 0)) == 1:
            b2b_flags.append(h_team)
        b2b_str = ", ".join(b2b_flags) if b2b_flags else "—"

        lines.append(
            f"| {a_team} @ {h_team} | {lam_str} | {tot_str} | {win_str} | "
            f"{pl_str} | {ou_str} | {tie_str} | {b2b_str} |"
        )

    lines.append("")
    lines.append("</details>")
    return lines


def render_dashboard(
    proj_df: pd.DataFrame,
    log_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
    today_et: str,
) -> str:
    """
    Generate minimalist, mobile-first executive dashboard and write
    simultaneously to reports/nhl_signals.md and root README.md.
    """
    config.ensure_directories()
    now_ct = datetime.now(CT_ZONE).strftime("%b %d, %Y · %I:%M %p CT").replace(" 0", " ")
    meta = _load_model_meta()
    perf = forward_log.compute_performance_summary(log_df)

    n_train = meta.get("n_games", 0)
    cv_side = (
        0.5
        * (
            float((meta.get("home_model") or {}).get("cv_mae", 0.0))
            + float((meta.get("away_model") or {}).get("cv_mae", 0.0))
        )
    )
    cv_tot = float((meta.get("total_model") or {}).get("cv_mae", 0.0))

    side_mae_str = (
        f"Live {perf['live_side_mae']:.2f}"
        if perf["live_side_mae"] is not None
        else (f"CV {cv_side:.2f}" if cv_side > 0 else "—")
    )
    tot_mae_str = (
        f"Live {perf['live_total_mae']:.2f}"
        if perf["live_total_mae"] is not None
        else (f"CV {cv_tot:.2f}" if cv_tot > 0 else "—")
    )

    lines: List[str] = [
        "# NHL Quantitative Betting Dashboard",
        "",
        f"**Status:** LIVE | **Slate Date (ET):** {today_et} | **Last Sync:** {now_ct} | **Sample:** {n_train:,} Real NHL Games",
        "",
        "Joint Poisson Score Grid (11x11) · Shootout-Normalized RidgeCV · Strict `.shift(1)` + Two-Pass SOS · `+EV%` Filtered",
        "",
        "## Live Model Performance & P&L",
        "",
        "| Market Tier | Record (W-L-P) | Win % | Net Units | ROI % | Goal MAE |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| Moneyline (+EV) | {_fmt_record(perf['ml'])} | {_fmt_pct(perf['ml']['win_pct'])} | {_fmt_units(perf['ml']['pnl'])} | {_fmt_roi(perf['ml']['roi'])} | Side: {side_mae_str} |",
        f"| Puck Line (ATS) | {_fmt_record(perf['pl'])} | {_fmt_pct(perf['pl']['win_pct'])} | {_fmt_units(perf['pl']['pnl'])} | {_fmt_roi(perf['pl']['roi'])} | — |",
        f"| Dedicated Totals | {_fmt_record(perf['total'])} | {_fmt_pct(perf['total']['win_pct'])} | {_fmt_units(perf['total']['pnl'])} | {_fmt_roi(perf['total']['roi'])} | Total: {tot_mae_str} |",
        f"| Sweet Spot (EV >= 6%) | {_fmt_record(perf['sweet'])} | {_fmt_pct(perf['sweet']['win_pct'])} | {_fmt_units(perf['sweet']['pnl'])} | {_fmt_roi(perf['sweet']['roi'])} | — |",
        f"| **All Graded Plays** | **{_fmt_record(perf['combined'])}** | **{_fmt_pct(perf['combined']['win_pct'])}** | **{_fmt_units(perf['combined']['pnl'])}** | **{_fmt_roi(perf['combined']['roi'])}** | — |",
        "",
        "## Today's Top Edges",
        "",
    ]

    lines.extend(_top_edges_lines(proj_df))
    lines.extend(
        [
            "",
            "## Today's Action Board",
            "",
            "| Matchup (CT) | Puck Line Play (Juice) | Total Play (Juice) | Moneyline & Book Odds |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    lines.extend(_action_board_rows(proj_df))
    lines.append("")

    lines.extend(_previous_slate_section(log_df, today_et))
    lines.append("")
    lines.extend(_injury_drawer(proj_df, inj_report))
    lines.append("")
    lines.extend(_math_drawer(proj_df))
    lines.append("")

    markdown = "\n".join(lines)
    config.SIGNALS_MD.write_text(markdown, encoding="utf-8")
    config.README_MD.write_text(markdown, encoding="utf-8")
    print(f"[signals] Synced dashboard to {config.SIGNALS_MD} and {config.README_MD}.")
    return markdown
