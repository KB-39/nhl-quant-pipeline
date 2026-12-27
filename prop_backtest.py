from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import backtest_audit
import config
import features
import model

OUT_PATH = config.REPORTS_DIR / "PROP_BACKTEST.md"


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 0.005, 0.995)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _calib_a_b(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    if len(y) < 30 or len(np.unique(y)) < 2:
        return (0.0, 1.0)
    clf = LogisticRegression(C=1e5, max_iter=500)
    clf.fit(logit(np.clip(p, 0.005, 0.995)).reshape(-1, 1), y.astype(int))
    return (round(float(clf.intercept_[0]), 3), round(float(clf.coef_[0][0]), 3))


def _ece(y: np.ndarray, p: np.ndarray, edges: List[float]) -> float:
    n_tot = len(y)
    if n_tot == 0:
        return 0.0
    err = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < len(edges) - 2 else (p >= lo) & (p <= hi)
        if m.any():
            err += (float(m.sum()) / n_tot) * abs(float(p[m].mean()) - float(y[m].mean()))
    return round(err, 4)


def _bin_rows(y: np.ndarray, p: np.ndarray, edges: List[float], labels: List[str]) -> List[str]:
    rows = []
    for i, lbl in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < len(labels) - 1 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        pm, ym = float(p[m].mean()) * 100.0, float(y[m].mean()) * 100.0
        rows.append(f"| {lbl} | {n:,} | {pm:.1f}% | {ym:.1f}% | {pm - ym:+.1f}pp |")
    return rows


def _build_skater_dataset(feat_df: pd.DataFrame) -> pd.DataFrame:
    if not config.PLAYER_LOGS_CSV.exists():
        return pd.DataFrame()
    pl = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str})
    if pl.empty:
        return pd.DataFrame()

    pl = pl[pd.to_numeric(pl["is_goalie"], errors="coerce").fillna(0) == 0].copy()
    for c in ("toi_min", "pp_toi_min", "goals", "assists", "points", "sog"):
        pl[c] = pd.to_numeric(pl[c], errors="coerce").fillna(0.0)
    pl = pl[pl["toi_min"] > 0.5].copy()
    pl["pos_is_d"] = (pl["position"].astype(str).str.upper() == "D").astype(float)
    pl["is_home"] = (pl["home_away"].astype(str).str.lower() == "home").astype(float)
    pl["game_date_et"] = pl["game_date_et"].astype(str)
    pl = pl.sort_values(["athlete_id", "game_date_et", "game_id"]).reset_index(drop=True)

    # Strictly causal .shift(1) player rolling & EWMA histories across all logged games
    g = pl.groupby("athlete_id", sort=False)
    pl["gp_prior"] = g.cumcount()

    # Position-level league priors (computed strictly causally from earlier season average constants)
    pl["g_prior_rate"] = np.where(pl["pos_is_d"] > 0.5, 0.08, 0.22)
    pl["a_prior_rate"] = np.where(pl["pos_is_d"] > 0.5, 0.22, 0.30)
    pl["p_prior_rate"] = np.where(pl["pos_is_d"] > 0.5, 0.30, 0.52)

    for col, short, k_eb, pri_c in (
        ("goals", "g", 20.0, "g_prior_rate"),
        ("assists", "a", 16.0, "a_prior_rate"),
        ("points", "p", 12.0, "p_prior_rate"),
    ):
        s_cum = g[col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        pl[f"{short}_rate_eb"] = (k_eb * pl[pri_c] + s_cum) / (k_eb + pl["gp_prior"])
        ewm_s = g[col].transform(lambda s: s.shift(1).ewm(halflife=18.0, min_periods=1).mean())
        pl[f"{short}_rate_ewm"] = ewm_s.fillna(pl[pri_c])
        r10 = g[col].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean())
        pl[f"{short}_rate_10g"] = r10.fillna(pl[f"{short}_rate_eb"])
        # Blend shrunk career + EWMA for smooth baseline rate
        w_e = (pl["gp_prior"] / (pl["gp_prior"] + k_eb)).clip(0.0, 0.70)
        pl[f"{short}_rate_mix"] = (1.0 - w_e) * pl[f"{short}_rate_eb"] + w_e * pl[f"{short}_rate_ewm"]
        pl[f"y_{short}_1p"] = (pl[col] >= 1.0).astype(int)

    pl["sog_eb"] = (10.0 * 1.5 + g["sog"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())) / (10.0 + pl["gp_prior"])
    pl["sog_10g"] = g["sog"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(pl["sog_eb"])
    pl["toi_szn"] = g["toi_min"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean()).fillna(14.0)
    pl["toi_10g"] = g["toi_min"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(pl["toi_szn"])
    pl["toi_3g"] = g["toi_min"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(pl["toi_10g"])
    pl["toi_trend"] = (pl["toi_3g"] - pl["toi_szn"]).clip(-8.0, 8.0)

    pl["pp_szn"] = g["pp_toi_min"].transform(lambda s: s.shift(1).expanding(min_periods=1).mean()).fillna(0.5)
    pl["pp_10g"] = g["pp_toi_min"].transform(lambda s: s.shift(1).rolling(10, min_periods=1).mean()).fillna(pl["pp_szn"])
    pl["pp_3g"] = g["pp_toi_min"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).mean()).fillna(pl["pp_10g"])
    pl["pp_trend"] = (pl["pp_3g"] - pl["pp_szn"]).clip(-4.0, 4.0)

    g_cum = g["goals"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    sog_cum = g["sog"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    pl["sh_pct_eb"] = ((120.0 * 0.10) + g_cum) / (120.0 + sog_cum)

    # Merge strictly causal pre-game team/opponent context from features.py
    ctx_cols = [
        "game_id", "h_att_sos_xgf_side", "h_def_sos_xga_side", "h_att_pp_pct_side", "h_def_pk_pct_side",
        "h_att_is_b2b", "h_def_is_b2b", "a_att_sos_xgf_side", "a_def_sos_xga_side", "a_att_pp_pct_side",
        "a_def_pk_pct_side", "a_att_is_b2b", "a_def_is_b2b", "h_def_sos_ga_side", "a_def_sos_ga_side",
    ]
    ctx = feat_df[[c for c in ctx_cols if c in feat_df.columns]].drop_duplicates(subset=["game_id"], keep="last").copy()
    pl = pl.merge(ctx, on="game_id", how="inner")

    is_h = pl["is_home"] > 0.5
    pl["team_xgf"] = np.where(is_h, pl["h_att_sos_xgf_side"], pl["a_att_sos_xgf_side"])
    pl["opp_xga"] = np.where(is_h, pl["h_def_sos_xga_side"], pl["a_def_sos_xga_side"])
    pl["opp_ga"] = np.where(is_h, pl["h_def_sos_ga_side"], pl["a_def_sos_ga_side"])
    pl["team_pp"] = np.where(is_h, pl["h_att_pp_pct_side"], pl["a_att_pp_pct_side"])
    pl["opp_pk"] = np.where(is_h, pl["h_def_pk_pct_side"], pl["a_def_pk_pct_side"])
    pl["team_b2b"] = np.where(is_h, pl["h_att_is_b2b"], pl["a_att_is_b2b"])
    pl["opp_b2b"] = np.where(is_h, pl["h_def_is_b2b"], pl["a_def_is_b2b"])

    # Simple causal team goal expectation multiplier vs league average 3.00
    pl["team_gf_est"] = (0.5 * (pl["team_xgf"] + pl["opp_xga"]) + np.where(is_h, 0.08, -0.08) - 0.12 * pl["team_b2b"] + 0.08 * pl["opp_b2b"]).clip(1.6, 4.6)
    pl["team_gf_mult"] = (pl["team_gf_est"] / 3.00).clip(0.60, 1.45)

    # Require >= 8 prior games so empirical rates aren't pure rookie noise
    pl = pl[pl["gp_prior"] >= 8].sort_values(["game_date_et", "game_id", "athlete_id"]).reset_index(drop=True)
    return pl


def _eval_prop_target(df: pd.DataFrame, short: str, label: str) -> List[str]:
    rate_col = f"{short}_rate_mix"
    target_col = f"y_{short}_1p"
    feat_cols = [
        "log_lam_adj", "logit_naive", "log_toi_10g", "toi_trend",
        "log_pp_10g", "pp_trend", "log_sog_10g", "sh_pct_eb",
        "team_gf_mult", "opp_xga", "opp_ga", "team_pp", "opp_pk",
        "is_home", "team_b2b", "opp_b2b", "pos_is_d",
    ]

    work = df.copy()
    p_naive_raw = np.clip(1.0 - np.exp(-np.clip(work[rate_col].to_numpy(dtype=float), 0.01, 3.0)), 0.01, 0.99)
    lam_adj = np.clip(work[rate_col].to_numpy(dtype=float) * work["team_gf_mult"].to_numpy(dtype=float), 0.01, 3.5)
    p_adj_pois = np.clip(1.0 - np.exp(-lam_adj), 0.01, 0.99)

    work["log_lam_adj"] = np.log(lam_adj)
    work["logit_naive"] = logit(p_naive_raw)
    work["log_toi_10g"] = np.log(np.clip(work["toi_10g"], 1.0, 35.0))
    work["log_pp_10g"] = np.log(np.clip(work["pp_10g"] + 0.5, 0.5, 12.0))
    work["log_sog_10g"] = np.log(np.clip(work["sog_10g"] + 0.5, 0.5, 10.0))

    X = work[feat_cols].astype(float)
    y = work[target_col].to_numpy(dtype=int)

    # Strictly causal walk-forward split (first 55% train -> last 45% unseen holdout)
    n = len(work)
    sp = int(n * 0.55)
    X_tr, y_tr = X.iloc[:sp], y[:sp]
    X_te, y_te = X.iloc[sp:], y[sp:]
    p_nv_te = p_naive_raw[sp:]
    p_ap_te = p_adj_pois[sp:]

    best_c, best_ll = 0.1, 999.0
    tscv = TimeSeriesSplit(n_splits=3)
    for c_v in (0.003, 0.01, 0.03, 0.1, 0.3):
        lls = []
        for tr, va in tscv.split(X_tr):
            pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=c_v, max_iter=500))])
            pipe.fit(X_tr.iloc[tr], y_tr[tr])
            lls.append(log_loss(y_tr[va], np.clip(pipe.predict_proba(X_tr.iloc[va])[:, 1], 0.005, 0.995)))
        mll = float(np.mean(lls))
        if mll < best_ll:
            best_ll, best_c = mll, c_v

    model_pipe = Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=best_c, max_iter=500))])
    model_pipe.fit(X_tr, y_tr)
    p_mod_te = np.clip(model_pipe.predict_proba(X_te)[:, 1], 0.01, 0.99)

    ll_nv, ll_ap, ll_mod = _bce(y_te, p_nv_te), _bce(y_te, p_ap_te), _bce(y_te, p_mod_te)
    br_nv, br_mod = brier_score_loss(y_te, p_nv_te), brier_score_loss(y_te, p_mod_te)
    ca, cb = _calib_a_b(y_te, p_mod_te)
    edges = [0.0, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 1.01]
    lbls = ["<15%", "15–25%", "25–35%", "35–45%", "45–55%", "55–65%", "65%+"]

    # Check promoted players (TOI +2.0 min over season avg)
    promo_m = work["toi_trend"].to_numpy()[sp:] >= 2.0
    promo_line = ""
    if int(promo_m.sum()) >= 100:
        promo_line = (
            f"- **Promoted Skaters (`toi_3g ≥ szn + 2m`, n={int(promo_m.sum()):,}):** "
            f"Naive `{p_nv_te[promo_m].mean()*100:.1f}%` vs Quant `{p_mod_te[promo_m].mean()*100:.1f}%` vs **Actual `{y_te[promo_m].mean()*100:.1f}%`** "
            f"(LL: Naive `{_bce(y_te[promo_m], p_nv_te[promo_m]):.4f}` → Quant `{_bce(y_te[promo_m], p_mod_te[promo_m]):.4f}`)"
        )

    # Top learned weights
    coefs = model_pipe.named_steps["lr"].coef_[0]
    w_top = sorted(zip(feat_cols, coefs), key=lambda z: abs(float(z[1])), reverse=True)[:8]
    w_str = ", ".join(f"`{k}:{v:+.4f}`" for k, v in w_top)

    out = [
        f"### {label} (`n={len(y_te):,}` unseen skater-games, `{work['game_date_et'].iloc[sp]} → {work['game_date_et'].iloc[-1]}`, C=`{best_c}`)",
        "",
        "| Model | LogLoss | Brier | Pred% vs Act% | Calib (a, b) | ECE |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
        f"| Naive Recent-Rate Poisson | `{ll_nv:.4f}` | `{br_nv:.4f}` | {p_nv_te.mean()*100:.1f}% vs {y_te.mean()*100:.1f}% | — | `{_ece(y_te, p_nv_te, edges)}` |",
        f"| Pace-Scaled Poisson (`rate × λ/3`) | `{ll_ap:.4f}` | `{brier_score_loss(y_te, p_ap_te):.4f}` | {p_ap_te.mean()*100:.1f}% vs {y_te.mean()*100:.1f}% | — | `{_ece(y_te, p_ap_te, edges)}` |",
        f"| **Quant Logistic** | **`{ll_mod:.4f}`** *({ll_mod-ll_nv:+.4f})* | **`{br_mod:.4f}`** | {p_mod_te.mean()*100:.1f}% vs {y_te.mean()*100:.1f}% | `({ca},{cb})` | **`{_ece(y_te, p_mod_te, edges)}`** |",
        "",
        f"- **Top Weights:** {w_str}",
    ]
    if promo_line:
        out.append(promo_line)
    out.extend(["", "| Prob Bin | n | Pred% | Actual% | Bias |", "| :---: | :---: | :---: | :---: | :---: |", *_bin_rows(y_te, p_mod_te, edges, lbls), ""])
    return out


def _ot_and_team_totals_audit(feat_df: pd.DataFrame) -> List[str]:
    post = feat_df[(feat_df["game_state"] == "post") & (pd.to_numeric(feat_df["season"], errors="coerce") >= 2025)].dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total", "home_score", "away_score"]
    ).sort_values(["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)

    rh, ra, pl = backtest_audit._run_oof_preds(post, unpen_home=True, n_splits=5)
    ok = (~np.isnan(rh)) & (~np.isnan(ra)) & (~np.isnan(pl))
    sub = post.loc[ok].reset_index(drop=True)
    rh, ra, pl = rh[ok], ra[ok], pl[ok]
    sp = max(len(sub) // 2, 100)
    yw = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    yo = pd.to_numeric(sub["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)
    hs = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    as_ = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)

    cal = backtest_audit._fit_side_cal(rh[:sp], ra[:sp], pl[:sp], yw[:sp], yo[:sp], hs[:sp], as_[:sp], cal_decay=750.0)
    _, _, _, lh_te, la_te = backtest_audit._apply_side_cal(rh[sp:], ra[sp:], pl[sp:], cal)
    tau, eps = cal["tau"], 0.5 * (cal["eh"] + cal["ea"])

    # Compute exact OT-adjusted marginal team-final-goal PMFs & p_reg_tie
    n_te = len(lh_te)
    k = np.arange(0, 11)
    margin = k[:, None] - k[None, :]
    ph = poisson.pmf(k[None, :], lh_te[:, None]); ph /= ph.sum(axis=1, keepdims=True)
    pa = poisson.pmf(k[None, :], la_te[:, None]); pa /= pa.sum(axis=1, keepdims=True)
    g = ph[:, :, None] * pa[:, None, :]

    p_tie = g[:, margin == 0].sum(axis=1) + tau * (g[:, margin == 1].sum(axis=1) + g[:, margin == -1].sum(axis=1))
    y_ot = yo[sp:].astype(int)
    base_ot = float(yo[:sp].mean())
    ll_base_ot = _bce(y_ot, np.full(n_te, base_ot))
    ll_mod_ot = _bce(y_ot, p_tie)

    ot_edges = [0.0, 0.21, 0.23, 0.245, 0.26, 1.01]
    ot_lbls = ["<21%", "21–23%", "23–24.5%", "24.5–26%", "26%+"]

    # Marginal home & away final-goal PMFs (T=0..15)
    pmf_h = np.zeros((n_te, 16), dtype=float)
    pmf_a = np.zeros((n_te, 16), dtype=float)
    for i in range(11):
        for j in range(11):
            pij = g[:, i, j]
            if i == j:
                pmf_h[:, i + 1] += 0.5 * pij; pmf_a[:, j] += 0.5 * pij
                pmf_h[:, i] += 0.5 * pij; pmf_a[:, j + 1] += 0.5 * pij
            elif i - j == 1:
                pmf_h[:, i] += (1.0 - eps - tau) * pij; pmf_a[:, j] += (1.0 - eps - tau) * pij
                pmf_h[:, i + 1] += eps * pij; pmf_a[:, j] += eps * pij
                pmf_h[:, i + 1] += 0.5 * tau * pij; pmf_a[:, j + 1] += 0.5 * tau * pij
                pmf_h[:, i] += 0.5 * tau * pij; pmf_a[:, j + 2] += 0.5 * tau * pij
            elif j - i == 1:
                pmf_h[:, i] += (1.0 - eps - tau) * pij; pmf_a[:, j] += (1.0 - eps - tau) * pij
                pmf_h[:, i] += eps * pij; pmf_a[:, j + 1] += eps * pij
                pmf_h[:, i + 1] += 0.5 * tau * pij; pmf_a[:, j + 1] += 0.5 * tau * pij
                pmf_h[:, i + 2] += 0.5 * tau * pij; pmf_a[:, j] += 0.5 * tau * pij
            else:
                pmf_h[:, i] += pij; pmf_a[:, j] += pij
    pmf_h /= np.maximum(pmf_h.sum(axis=1, keepdims=True), 1e-12)
    pmf_a /= np.maximum(pmf_a.sum(axis=1, keepdims=True), 1e-12)

    pmf_both = np.vstack([pmf_h, pmf_a])
    y_both = np.concatenate([hs[sp:], as_[sp:]])
    y_both_tr = np.concatenate([hs[:sp], as_[:sp]])

    lines = [
        "## 2. Game Overtime (`p_reg_tie`) Audit (`v20` Holdout, n=" + f"{n_te:,})",
        "",
        f"**Actual OT%:** `{y_ot.mean()*100:.1f}%` (train base `{base_ot*100:.1f}%`) · **Model Avg:** `{p_tie.mean()*100:.1f}%` · **LL:** Base `{ll_base_ot:.4f}` vs Model `{ll_mod_ot:.4f}`",
        f"*(Check vs PMUS live Dec 27 `BOS@NJD 17¢/20¢`, `COL@ANA 18¢/22¢`: if PMUS stays ≤ 20¢ with **$0 Maker fee**, EV at 23.5% true OT is **+17% to +38%** — verify live volume & rules carefully!)*",
        "",
        "| `p_reg_tie` Bin | n | Pred% | Actual% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: |",
        *_bin_rows(y_ot, p_tie, ot_edges, ot_lbls),
        "",
        f"## 3. Team Totals (`1.5 / 2.5 / 3.5`) Audit (H+A Combined, `n={len(y_both):,}` team-games)",
        "",
        "| Team Line | Base Rate LL | Model LL | Pred Over% | Actual Over% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    t_arr = np.arange(16)
    for ln in (1.5, 2.5, 3.5):
        p_ov = np.clip(pmf_both[:, t_arr > ln].sum(axis=1), 0.01, 0.99)
        y_ov = (y_both > ln).astype(float)
        base_p = float((y_both_tr > ln).mean())
        lines.append(f"| **Over {ln:g}** | `{_bce(y_ov, np.full(len(y_ov), base_p)):.4f}` | **`{_bce(y_ov, p_ov):.4f}`** | {p_ov.mean()*100:.1f}% | {y_ov.mean()*100:.1f}% | {(p_ov.mean()-y_ov.mean())*100:+.1f}pp |")

    return lines


def main() -> None:
    config.ensure_directories()
    print("[prop_bt] Loading games & player boxscores...")
    games = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    mp_df = features._load_moneypuck_games()
    feat_df = features.build_feature_table(games, mp_df=mp_df)
    sk_df = _build_skater_dataset(feat_df)
    if sk_df.empty:
        raise RuntimeError("No skater rows found in player_gamelogs_2026.csv.")

    lines = [
        "# 📊 NHL Props Phase-1 Backtest (Read-Only)",
        "",
        f"**Generated UTC:** `{datetime.now(timezone.utc).isoformat()[:19]}Z` | **Skater Rows (gp≥8):** `{len(sk_df):,}` (`{sk_df['game_date_et'].min()} → {sk_df['game_date_et'].max()}`) | **Live `v20` untouched**",
        "",
        "## 1. Skater Props (`1+ Points`, `1+ Assists`, `1+ Goals` — Strictly Causal `.shift(1)`)",
        "",
    ]
    for short, lbl in (("p", "1A. Player 1+ Points"), ("a", "1B. Player 1+ Assists"), ("g", "1C. Player 1+ Goals")):
        print(f"[prop_bt] Evaluating {lbl}...")
        lines.extend(_eval_prop_target(sk_df, short, lbl))

    print("[prop_bt] Evaluating OT & Team Totals...")
    lines.extend(_ot_and_team_totals_audit(feat_df))

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[prop_bt] Wrote report to {OUT_PATH}.")


if __name__ == "__main__":
    main()
