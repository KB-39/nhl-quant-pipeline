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


def _prob_meter(away_prob: float, home_prob: float, blocks: int = 8) -> str:
    h_blocks = int(round(max(0.0, min(1.0, home_prob)) * blocks))
    a_blocks = blocks - h_blocks
    return f"{'🟦' * a_blocks}{'🟧' * h_blocks}"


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


def _count_slate_signals(proj_df: pd.DataFrame) -> Dict[str, int]:
    if proj_df is None or proj_df.empty:
        return {"games": 0, "pre": 0, "plays": 0, "sweet": 0, "leans": 0, "b2b": 0}
    pre = int((proj_df["game_state"] == "pre").sum())
    ml_n = int((proj_df["ml_pick"].astype(str) != "PASS").sum())
    pl_n = int((proj_df["pl_pick"].astype(str) != "PASS").sum())
    tot_n = int((proj_df["total_pick"].astype(str) != "PASS").sum())
    sweet_n = int(
        (pd.to_numeric(proj_df["ml_sweet"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["pl_sweet"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["total_sweet"], errors="coerce").fillna(0) == 1).sum()
    )
    leans_n = 0
    for col in ("ml_lean", "pl_lean", "total_lean"):
        if col in proj_df.columns:
            leans_n += int(proj_df[col].apply(lambda x: bool(_clean_opt_str(x))).sum())
    b2b_n = int(
        (pd.to_numeric(proj_df["home_is_b2b"], errors="coerce").fillna(0) == 1).sum()
        + (pd.to_numeric(proj_df["away_is_b2b"], errors="coerce").fillna(0) == 1).sum()
    )
    return {
        "games": len(proj_df),
        "pre": pre,
        "plays": ml_n + pl_n + tot_n,
        "sweet": sweet_n,
        "leans": leans_n,
        "b2b": b2b_n,
    }


def _top_edges_lines(
    proj_df: pd.DataFrame,
    tomorrow_df: Optional[pd.DataFrame] = None,
    tomorrow_et: Optional[str] = None,
) -> List[str]:
    has_today_pre = proj_df is not None and not proj_df.empty and (proj_df["game_state"] == "pre").any()
    if has_today_pre:
        pool = proj_df[proj_df["game_state"] == "pre"]
        prefix_note = ""
    elif tomorrow_df is not None and not tomorrow_df.empty:
        pool = tomorrow_df
        prefix_note = f" [Preview {tomorrow_et}]"
    elif proj_df is not None and not proj_df.empty:
        pool = proj_df
        prefix_note = ""
    else:
        return ["- ⚪ No NHL games scheduled on today's slate."]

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

        if str(r.get("ml_pick") or "PASS") != "PASS":
            ev = float(r["ml_ev"])
            icon = "🔥" if int(r.get("ml_sweet", 0)) == 1 else "🟢"
            edges.append(
                {
                    "ev": ev,
                    "line": (
                        f"- {icon} **{r['ml_pick']}** ({matchup}{tag}) — "
                        f"Model {float(r['ml_prob']) * 100:.1f}% vs Book {float(r['ml_imp_prob']) * 100:.1f}% "
                        f"(**+{ev * 100:.1f}% EV**) · λ {lam_pair} · 🥅 {g_pair}"
                    ),
                }
            )
        elif _clean_opt_str(r.get("ml_lean")):
            ev = float(r["ml_lean_ev"])
            guard_note = " [<45% Prob]" if ev >= config.EV_EDGE_ML_MIN else ""
            leans.append(
                {
                    "ev": ev,
                    "line": f"- 👀 *Lean:* **{r['ml_lean']}** ({matchup}{tag}) · **+{ev * 100:.1f}% EV**{guard_note} · 🥅 {g_pair}",
                }
            )

        if str(r.get("pl_pick") or "PASS") != "PASS":
            ev = float(r["pl_ev"])
            icon = "🔥" if int(r.get("pl_sweet", 0)) == 1 else "🟢"
            edges.append(
                {
                    "ev": ev,
                    "line": (
                        f"- {icon} **{r['pl_pick']}** ({matchup}{tag}) — "
                        f"Model {float(r['pl_prob']) * 100:.1f}% vs Book {float(r['pl_imp_prob']) * 100:.1f}% "
                        f"(**+{ev * 100:.1f}% EV**) · λ {lam_pair} · 🥅 {g_pair}"
                    ),
                }
            )
        elif _clean_opt_str(r.get("pl_lean")):
            ev = float(r["pl_lean_ev"])
            leans.append(
                {
                    "ev": ev,
                    "line": f"- 👀 *Lean:* **{r['pl_lean']}** ({matchup}{tag}) · **+{ev * 100:.1f}% EV** · 🥅 {g_pair}",
                }
            )

        if str(r.get("total_pick") or "PASS") != "PASS":
            ev = float(r["total_ev"])
            icon = "🔥" if int(r.get("total_sweet", 0)) == 1 else "🟢"
            edges.append(
                {
                    "ev": ev,
                    "line": (
                        f"- {icon} **{r['total_pick']}** ({matchup}{tag}) — "
                        f"Model {float(r['total_prob']) * 100:.1f}% vs Book {float(r['total_imp_prob']) * 100:.1f}% "
                        f"(**+{ev * 100:.1f}% EV**) · λ_tot {float(r['lambda_total']):.2f} · 🥅 {g_pair}"
                    ),
                }
            )
        elif _clean_opt_str(r.get("total_lean")):
            ev = float(r["total_lean_ev"])
            leans.append(
                {
                    "ev": ev,
                    "line": f"- 👀 *Lean:* **{r['total_lean']}** ({matchup}{tag}) · **+{ev * 100:.1f}% EV** · λ_tot {float(r['lambda_total']):.2f}",
                }
            )

    if edges:
        edges.sort(key=lambda x: x["ev"], reverse=True)
        return [item["line"] for item in edges[:3]]
    if leans:
        leans.sort(key=lambda x: x["ev"], reverse=True)
        return [item["line"] for item in leans[:3]]
    return ["- ⚪ No plays or leans cleared calibrated `+EV%` thresholds — full card **PASS**."]


def _action_board_rows(proj_df: pd.DataFrame) -> List[str]:
    if proj_df is None or proj_df.empty:
        return ["| No games scheduled | — | — | — |"]

    rows: List[str] = []
    for _, r in proj_df.iterrows():
        state = str(r.get("game_state") or "pre").lower()
        if state == "post":
            a_sc = espn_client.safe_int(r.get("away_score"))
            h_sc = espn_client.safe_int(r.get("home_score"))
            ot_str = " OT/SO" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
            status_str = f"🏁 Final {a_sc}–{h_sc}{ot_str}"
        elif state == "in":
            status_str = f"🔴 LIVE ({r.get('status_desc') or 'In Play'})"
        else:
            status_str = f"⏳ {r['commence_time_ct']}"

        b2b_flag = ""
        if int(r.get("away_is_b2b", 0)) == 1:
            b2b_flag += f" ⚠️{r['away_team']} B2B"
        if int(r.get("home_is_b2b", 0)) == 1:
            b2b_flag += f" ⚠️{r['home_team']} B2B"

        ag = f"{_clean_opt_str(r.get('away_goalie_icon'))}{_goalie_last(r.get('away_goalie'))}"
        hg = f"{_clean_opt_str(r.get('home_goalie_icon'))}{_goalie_last(r.get('home_goalie'))}"
        goalie_tag = f" · 🥅 {ag} vs {hg}" if state == "pre" else ""

        m_str = f"**{r['away_team']} @ {r['home_team']}** · {status_str}{b2b_flag}{goalie_tag}"

        pl_pick = str(r.get("pl_pick") or "PASS")
        pl_lean = _clean_opt_str(r.get("pl_lean"))
        if pl_pick != "PASS":
            icon = "🔥" if int(r.get("pl_sweet", 0)) == 1 else "🟢"
            pl_col = f"{icon} **{pl_pick}** ({_fmt_ev(r.get('pl_ev'))})"
        elif pl_lean:
            pl_col = f"👀 *{pl_lean}* ({_fmt_ev(r.get('pl_lean_ev'))})"
        else:
            pl_col = "—"

        tot_pick = str(r.get("total_pick") or "PASS")
        tot_lean = _clean_opt_str(r.get("total_lean"))
        if tot_pick != "PASS":
            icon = "🔥" if int(r.get("total_sweet", 0)) == 1 else "🟢"
            tot_col = f"{icon} **{tot_pick}** ({_fmt_ev(r.get('total_ev'))})"
        elif tot_lean:
            tot_col = f"👀 *{tot_lean}* ({_fmt_ev(r.get('total_lean_ev'))})"
        else:
            tot_col = "—"

        ml_pick = str(r.get("ml_pick") or "PASS")
        ml_lean = _clean_opt_str(r.get("ml_lean"))
        a_ml = project.format_american(espn_client.parse_american_odds(r.get("away_ml")))
        h_ml = project.format_american(espn_client.parse_american_odds(r.get("home_ml")))
        t_line = espn_client.safe_float(r.get("total_line"))
        t_str = f"O/U {t_line:g}" if t_line is not None else "O/U N/A"
        aw_pct = round(float(r.get("away_win_prob", 0.5)) * 100)
        hm_pct = round(float(r.get("home_win_prob", 0.5)) * 100)
        fair_str = f"Model {aw_pct}/{hm_pct}%"

        if ml_pick != "PASS":
            icon = "🔥" if int(r.get("ml_sweet", 0)) == 1 else "🟢"
            ml_col = f"{icon} **{ml_pick}** ({_fmt_ev(r.get('ml_ev'))}) · {t_str}"
        elif ml_lean:
            ml_lean_ev_val = espn_client.safe_float(r.get("ml_lean_ev")) or 0.0
            prob_tag = " [<45%]" if ml_lean_ev_val >= config.EV_EDGE_ML_MIN else ""
            ml_col = f"👀 *{ml_lean}* ({_fmt_ev(ml_lean_ev_val)}){prob_tag} · {t_str}"
        elif a_ml != "N/A" and h_ml != "N/A":
            ml_col = f"— · {fair_str} · {r['away_team']} {a_ml} / {r['home_team']} {h_ml} · {t_str}"
        else:
            ml_col = f"— · {fair_str} · {t_str}"

        rows.append(f"| {m_str} | {pl_col} | {tot_col} | {ml_col} |")

    return rows


def _tomorrow_preview_section(
    tomorrow_df: Optional[pd.DataFrame],
    tomorrow_et: Optional[str],
    promote_open: bool,
) -> List[str]:
    if tomorrow_df is None or tomorrow_df.empty or not tomorrow_et:
        return []

    t_pulse = _count_slate_signals(tomorrow_df)
    header_title = f"📅 Tomorrow's Early Look ({tomorrow_et} ET · Preview Only — Logged at 8 AM / 5 PM CT)"
    lines: List[str] = []
    if promote_open:
        lines.append(f"## {header_title}")
        lines.append("")
        lines.append(
            f"⚡ **Early Pulse:** {t_pulse['games']} Games · 🎯 **{t_pulse['plays']} +EV Plays** "
            f"({t_pulse['sweet']} 🔥 Sweet Spot) · 👀 {t_pulse['leans']} Leans · ⚠️ {t_pulse['b2b']} B2B"
        )
        lines.append("")
    else:
        lines.extend(["<details>", f"<summary>{header_title} — {len(tomorrow_df)} Games</summary>", ""])

    lines.append("| Matchup (CT) | Puck Line Play (Juice) | Total Play (Juice) | Moneyline & Book Odds |")
    lines.append("| :--- | :--- | :--- | :--- |")
    lines.extend(_action_board_rows(tomorrow_df))

    if not promote_open:
        lines.extend(["", "</details>"])
    return lines


def _previous_slate_section(log_df: pd.DataFrame, today_et: str) -> List[str]:
    lines = ["## 🧾 Previous Slate Results", ""]
    if log_df is None or log_df.empty:
        lines.append("⏳ No prior pre-game logged slate completed yet — forward audit begins with upcoming pre-game picks.")
        return lines

    prev = log_df[
        (log_df["game_date_et"].astype(str) < str(today_et))
        & (log_df["logged_game_state"].astype(str).str.lower() == "pre")
        & (log_df["final_state"] == "post")
    ].copy()
    if prev.empty:
        lines.append("⏳ No prior pre-game logged slate completed yet — forward audit begins with upcoming pre-game picks.")
        return lines

    last_date = str(prev["game_date_et"].max())
    slate = prev[prev["game_date_et"].astype(str) == last_date].copy()
    lines.append(f"**Audited Date (ET):** {last_date} ({len(slate)} Pre-Tip Games)")
    lines.append("")
    lines.append("| Matchup | Final | Moneyline | Puck Line | Total | Game P&L |")
    lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")

    def fmt_leg(pick: Any, res: Any, pnl: Any) -> str:
        p_str = str(pick or "PASS")
        if p_str == "PASS":
            return "—"
        r_str = str(res or "")
        badge = "✅" if r_str == "W" else ("❌" if r_str == "L" else "➖")
        val = espn_client.safe_float(pnl) or 0.0
        return f"{badge} {p_str} ({_fmt_units(val)})"

    slate_pnl = 0.0
    for _, r in slate.iterrows():
        h_s = espn_client.safe_int(r.get("home_score"))
        a_s = espn_client.safe_int(r.get("away_score"))
        ot_tag = " (OT/SO)" if (espn_client.safe_int(r.get("is_ot_so")) or 0) == 1 else ""
        score_str = f"{r['away_team']} {a_s}–{h_s} {r['home_team']}{ot_tag}"

        ml_str = fmt_leg(r.get("ml_pick"), r.get("ml_result"), r.get("ml_pnl"))
        pl_str = fmt_leg(r.get("pl_pick"), r.get("pl_result"), r.get("pl_pnl"))
        tot_str = fmt_leg(r.get("total_pick"), r.get("total_result"), r.get("total_pnl"))

        g_pnl = (
            (espn_client.safe_float(r.get("ml_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("pl_pnl")) or 0.0)
            + (espn_client.safe_float(r.get("total_pnl")) or 0.0)
        )
        slate_pnl += g_pnl
        pnl_str = "—" if (ml_str == "—" and pl_str == "—" and tot_str == "—") else f"**{_fmt_units(g_pnl)}**"

        lines.append(
            f"| {r['away_team']} @ {r['home_team']} | {score_str} | {ml_str} | {pl_str} | {tot_str} | {pnl_str} |"
        )

    lines.append("")
    lines.append(f"**Previous Slate Net P&L:** **{_fmt_units(slate_pnl)}**")
    return lines


def _injury_drawer(
    proj_df: pd.DataFrame,
    inj_report: Dict[str, Dict[str, Any]],
    tomorrow_df: Optional[pd.DataFrame] = None,
    tomorrow_inj: Optional[Dict[str, Dict[str, Any]]] = None,
    today_et: str = "",
    tomorrow_et: Optional[str] = None,
) -> List[str]:
    lines = [
        "<details>",
        "<summary>🚑 Active Injuries & Goalie Adjustments (Impact >= 0.10G)</summary>",
        "",
    ]

    def build_rows(df: Optional[pd.DataFrame], rep_map: Optional[Dict[str, Dict[str, Any]]], tag: str) -> List[str]:
        if df is None or df.empty or not rep_map:
            return []
        teams: List[str] = []
        for _, r in df.iterrows():
            for t in (str(r["away_team"]), str(r["home_team"])):
                if t not in teams:
                    teams.append(t)
        out_rows: List[str] = []
        for team in teams:
            rep = rep_map.get(team) or {}
            for item in rep.get("display_items") or []:
                imp = float(item.get("total_impact", 0.0))
                if imp < config.MIN_DISPLAY_INJURY_IMPACT:
                    continue
                out_rows.append(
                    f"| {tag} | {team} | {item['player_name']} ({item['position']}) | "
                    f"{item['status']} | -{imp:.2f}G | {item.get('note', '')} |"
                )
        return out_rows

    rows = build_rows(proj_df, inj_report, today_et or "Today")
    if tomorrow_df is not None and not tomorrow_df.empty and tomorrow_inj:
        rows.extend(build_rows(tomorrow_df, tomorrow_inj, tomorrow_et or "Tomorrow"))

    if not rows:
        lines.append(
            "No high-impact (>= 0.10G) skater absences flagged. "
            "(Long-term >14d IR players are baked into team baselines and suppressed.)"
        )
    else:
        lines.append("| Slate | Team | Player | Status | Goal Impact | Context |")
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
        lines.extend(rows)

    lines.extend(["", "</details>"])
    return lines


def _math_drawer(
    proj_df: pd.DataFrame,
    tomorrow_df: Optional[pd.DataFrame] = None,
    today_et: str = "",
    tomorrow_et: Optional[str] = None,
) -> List[str]:
    lines = [
        "<details>",
        "<summary>📊 Full Matchup Math, Starting Goalies, 5v5 xG% & Exact Probabilities</summary>",
        "",
    ]

    def append_table(df: Optional[pd.DataFrame], title: str) -> None:
        if df is None or df.empty:
            return
        lines.append(f"**{title}**")
        lines.append("")
        lines.append(
            "| Matchup | Goalies (Away vs Home) | λ A / λ H | λ Tot | 5v5 xG% (A/H) | "
            "Win% Split (🟦 A / 🟧 H) | PL -1.5% (A/H) | O/U% (O/U) |"
        )
        lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        for _, r in df.iterrows():
            a_team = str(r["away_team"])
            h_team = str(r["home_team"])
            ag_str = (
                f"{_clean_opt_str(r.get('away_goalie_icon'))}{_clean_opt_str(r.get('away_goalie'))} "
                f"({float(r.get('away_goalie_gsax', 0.0)):+.2f})"
            )
            hg_str = (
                f"{_clean_opt_str(r.get('home_goalie_icon'))}{_clean_opt_str(r.get('home_goalie'))} "
                f"({float(r.get('home_goalie_gsax', 0.0)):+.2f})"
            )
            g_str = f"{ag_str} vs {hg_str}"

            lam_str = f"{float(r['lambda_away']):.2f} / {float(r['lambda_home']):.2f}"
            tot_str = f"{float(r['lambda_total']):.2f}"
            xg_str = f"{float(r.get('away_xg_pct_5v5', 0.5)) * 100:.1f}% / {float(r.get('home_xg_pct_5v5', 0.5)) * 100:.1f}%"

            aw_p = float(r["away_win_prob"])
            hm_p = float(r["home_win_prob"])
            meter = _prob_meter(aw_p, hm_p, blocks=8)
            win_str = f"{aw_p * 100:.1f}% {meter} {hm_p * 100:.1f}%"

            p_a_m15 = espn_client.safe_float(r.get("p_away_minus_1_5"))
            p_h_m15 = espn_client.safe_float(r.get("p_home_minus_1_5"))
            if p_a_m15 is None or p_h_m15 is None:
                g_info = project.build_poisson_grid(float(r["lambda_home"]), float(r["lambda_away"]))
                p_a_m15 = g_info["p_away_minus_1_5"]
                p_h_m15 = g_info["p_home_minus_1_5"]
            pl_str = f"{p_a_m15 * 100:.1f}% / {p_h_m15 * 100:.1f}%"
            ou_str = f"{float(r['over_prob']) * 100:.1f}% / {float(r['under_prob']) * 100:.1f}%"

            lines.append(
                f"| {a_team} @ {h_team} | {g_str} | {lam_str} | {tot_str} | {xg_str} | "
                f"{win_str} | {pl_str} | {ou_str} |"
            )
        lines.append("")

    append_table(proj_df, f"Today ({today_et})")
    append_table(tomorrow_df, f"Tomorrow Preview ({tomorrow_et})")
    lines.append("</details>")
    return lines


def _validation_and_chart_drawer(
    meta: Dict[str, Any], log_df: pd.DataFrame
) -> List[str]:
    lines = [
        "<details>",
        "<summary>🧪 Model Validation, Feature Weights & Calibration Audit</summary>",
        "",
    ]

    val = meta.get("validation") or {}
    cal = meta.get("calibration") or {}

    if val:
        lines.append("### Unseen Out-of-Sample Walk-Forward Backtest (Real Historical NHL Games)")
        lines.append("")
        lines.append("| Validation Metric | Result |")
        lines.append("| :--- | :--- |")
        lines.append(f"| Unseen Holdout OOF Sample | {val.get('oof_games', 0):,} Games ({meta.get('date_min', '')} to {meta.get('date_max', '')}) |")
        lines.append(f"| Moneyline Accuracy / Brier / LogLoss | **{val.get('ml_accuracy_pct', 0.0)}%** · Brier {val.get('ml_brier', 0.0)} · LogLoss {val.get('ml_log_loss', 0.0)} |")
        lines.append(f"| Totals (O/U 5.5) Accuracy | **{val.get('ou55_accuracy_pct', 0.0)}%** |")
        lines.append(
            f"| Spread & Totals Platt Calibration | Margin `({cal.get('margin_intercept', 0.0):+g}, {cal.get('margin_slope', 1.0)})` · "
            f"Tot Shift `{cal.get('tot_mean_shift', 0.0):+g}` · Platt `({cal.get('tot_platt_a', 0.0):+g}, {cal.get('tot_platt_b', 1.0)})` |"
        )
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
                lines.append(
                    f"| {b['bucket']} | {b['n']} | {b['pred_win_pct']}% | {b['actual_win_pct']}% |"
                )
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

        h_w = (meta.get("home_model") or {}).get("weights") or {}
        a_w = (meta.get("away_model") or {}).get("weights") or {}
        t_w = (meta.get("total_model") or {}).get("weights") or {}
        if h_w or t_w:
            lines.append(
                "**Top Standardized Ridge Feature Weights (α Home="
                f"{(meta.get('home_model') or {}).get('alpha')}, "
                f"Away={(meta.get('away_model') or {}).get('alpha')}, "
                f"Total={(meta.get('total_model') or {}).get('alpha')}):**"
            )
            lines.append("")
            lines.append("| Home Model Feature | Weight | Away Model Feature | Weight | Total Model Feature | Weight |")
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- |")
            h_items = list(h_w.items())[:8]
            a_items = list(a_w.items())[:8]
            t_items = list(t_w.items())[:8]
            for i in range(max(len(h_items), len(a_items), len(t_items))):
                hk, hv = h_items[i] if i < len(h_items) else ("—", 0.0)
                ak, av = a_items[i] if i < len(a_items) else ("—", 0.0)
                tk, tv = t_items[i] if i < len(t_items) else ("—", 0.0)
                lines.append(
                    f"| `{hk}` | {hv:+.4f} | `{ak}` | {av:+.4f} | `{tk}` | {tv:+.4f} |"
                )
            lines.append("")
    else:
        lines.append("Model validation metrics will appear after next retrain.")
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
    now_ct = datetime.now(CT_ZONE).strftime("%b %d, %Y · %I:%M %p CT").replace(" 0", " ")
    meta = _load_model_meta()
    perf = forward_log.compute_performance_summary(log_df)

    n_train = meta.get("n_games", 0)
    cv_side = 0.5 * (
        float((meta.get("home_model") or {}).get("cv_mae", 0.0))
        + float((meta.get("away_model") or {}).get("cv_mae", 0.0))
    )
    cv_tot = float((meta.get("total_model") or {}).get("cv_mae", 0.0))
    oof_ml_acc = float((meta.get("validation") or {}).get("ml_accuracy_pct", 0.0))

    side_mae_str = (
        f"Live {perf['live_side_mae']:.2f} (CV {cv_side:.2f})"
        if perf["live_side_mae"] is not None
        else (f"CV {cv_side:.2f}" if cv_side > 0 else "—")
    )
    tot_mae_str = (
        f"Live {perf['live_total_mae']:.2f} (CV {cv_tot:.2f})"
        if perf["live_total_mae"] is not None
        else (f"CV {cv_tot:.2f}" if cv_tot > 0 else "—")
    )

    net_u = perf["combined"]["pnl"]
    pnl_color = "brightgreen" if net_u > 0.01 else ("red" if net_u < -0.01 else "475569")
    badges_row = " ".join(
        [
            _badge("Status", "LIVE", "16a34a"),
            _badge("Slate ET", today_et, "0284c7"),
            _badge("Live P&L", _fmt_units(net_u), pnl_color),
            _badge("OOF ML Acc", f"{oof_ml_acc:.1f}%" if oof_ml_acc > 0 else "Pending", "7c3aed"),
            _badge("Sample", f"{n_train:,} Games", "334155"),
        ]
    )

    pulse = _count_slate_signals(proj_df)
    all_started = (proj_df is None) or proj_df.empty or (pulse["pre"] == 0)

    lines: List[str] = [
        "# 🏒 NHL Quantitative Betting Dashboard",
        "",
        badges_row,
        "",
        f"**Last Sync:** {now_ct} | **Engine:** Calibrated 11×11 Poisson Grid · MoneyPuck xG & GSAx/60 · Live Goalies (DFO + ESPN) · Strict `.shift(1)` + Two-Pass SOS",
        "",
        f"⚡ **Slate Pulse:** {pulse['games']} Games ({pulse['pre']} Pre-Game) · 🎯 **{pulse['plays']} +EV Plays** ({pulse['sweet']} 🔥 Sweet Spot) · 👀 {pulse['leans']} Leans · ⚠️ {pulse['b2b']} B2B",
        "",
        "## 📈 Live Model Performance & P&L",
        "",
        "| Market Tier | Record (W-L-P) | Win % | Net Units | ROI % | Goal MAE |",
        "| :--- | :--- | :--- | :--- | :--- | :--- |",
        f"| Moneyline (+EV) | {_fmt_record(perf['ml'])} | {_fmt_pct(perf['ml']['win_pct'])} | {_fmt_units(perf['ml']['pnl'])} | {_fmt_roi(perf['ml']['roi'])} | Side: {side_mae_str} |",
        f"| Puck Line (ATS) | {_fmt_record(perf['pl'])} | {_fmt_pct(perf['pl']['win_pct'])} | {_fmt_units(perf['pl']['pnl'])} | {_fmt_roi(perf['pl']['roi'])} | — |",
        f"| Dedicated Totals | {_fmt_record(perf['total'])} | {_fmt_pct(perf['total']['win_pct'])} | {_fmt_units(perf['total']['pnl'])} | {_fmt_roi(perf['total']['roi'])} | Total: {tot_mae_str} |",
        f"| 🔥 Sweet Spot (EV ≥ 6%) | {_fmt_record(perf['sweet'])} | {_fmt_pct(perf['sweet']['win_pct'])} | {_fmt_units(perf['sweet']['pnl'])} | {_fmt_roi(perf['sweet']['roi'])} | — |",
        f"| **All Pre-Tip Plays** | **{_fmt_record(perf['combined'])}** | **{_fmt_pct(perf['combined']['win_pct'])}** | **{_fmt_units(perf['combined']['pnl'])}** | **{_fmt_roi(perf['combined']['roi'])}** | — |",
        "",
        "## 🎯 Top Upcoming Edges",
        "",
    ]

    lines.extend(_top_edges_lines(proj_df, tomorrow_df=tomorrow_df, tomorrow_et=tomorrow_et))
    lines.extend(
        [
            "",
            "## 📋 Today's Action Board",
            "",
            "🔥 Sweet Spot (≥6% EV) · 🟢 Official +EV · 👀 Lean (+0.5–3% EV, ungraded) · 🥅 Goalies (✅Conf 🟡Prob 🔄Proj) · ⚠️ B2B · — Pass",
            "",
            "| Matchup (CT) | Puck Line Play (Juice) | Total Play (Juice) | Moneyline & Book Odds |",
            "| :--- | :--- | :--- | :--- |",
        ]
    )
    lines.extend(_action_board_rows(proj_df))
    lines.append("")

    tomorrow_lines = _tomorrow_preview_section(tomorrow_df, tomorrow_et, promote_open=all_started)
    if tomorrow_lines:
        lines.extend(tomorrow_lines)
        lines.append("")

    lines.extend(_previous_slate_section(log_df, today_et))
    lines.append("")
    lines.extend(
        _injury_drawer(
            proj_df,
            inj_report,
            tomorrow_df=tomorrow_df if all_started else None,
            tomorrow_inj=tomorrow_inj if all_started else None,
            today_et=today_et,
            tomorrow_et=tomorrow_et,
        )
    )
    lines.append("")
    lines.extend(
        _math_drawer(
            proj_df,
            tomorrow_df=tomorrow_df if all_started else None,
            today_et=today_et,
            tomorrow_et=tomorrow_et,
        )
    )
    lines.append("")
    lines.extend(_validation_and_chart_drawer(meta, log_df))
    lines.append("")

    markdown = "\n".join(lines)
    config.SIGNALS_MD.write_text(markdown, encoding="utf-8")
    config.README_MD.write_text(markdown, encoding="utf-8")
    print(f"[signals] Synced dashboard to {config.SIGNALS_MD} and {config.README_MD}.")
    return markdown
