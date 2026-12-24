from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from scipy.stats import nbinom, poisson
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.preprocessing import StandardScaler

import config
import espn_client
import exchanges
import features
import model
import project

OUT_PATH = config.REPORTS_DIR / "CALIBRATION_AUDIT.md"
W_GRID = np.linspace(0.0, 1.0, 21)


def _bce(y: np.ndarray, p: np.ndarray) -> float:
    pc = np.clip(p, 0.005, 0.995)
    return float(-np.mean(y * np.log(pc) + (1.0 - y) * np.log(1.0 - pc)))


def _calib_intercept_slope(y: np.ndarray, p: np.ndarray) -> Tuple[float, float]:
    if len(y) < 30 or len(np.unique(y)) < 2:
        return (0.0, 1.0)
    z = logit(np.clip(p, 0.005, 0.995)).reshape(-1, 1)
    clf = LogisticRegression(C=1e5, max_iter=500)
    clf.fit(z, y.astype(int))
    return (round(float(clf.intercept_[0]), 3), round(float(clf.coef_[0][0]), 3))


def _ece(y: np.ndarray, p: np.ndarray, edges: List[float]) -> float:
    total = len(y)
    if total == 0:
        return 0.0
    err = 0.0
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < len(edges) - 2 else (p >= lo) & (p <= hi)
        if m.any():
            err += (float(m.sum()) / total) * abs(float(p[m].mean()) - float(y[m].mean()))
    return round(err, 4)


def _bin_table(y: np.ndarray, p: np.ndarray, edges: List[float], labels: List[str]) -> List[str]:
    rows = []
    for i, lbl in enumerate(labels):
        lo, hi = edges[i], edges[i + 1]
        m = (p >= lo) & (p < hi) if i < len(labels) - 1 else (p >= lo) & (p <= hi)
        n = int(m.sum())
        if n == 0:
            continue
        pm = float(p[m].mean()) * 100.0
        ym = float(y[m].mean()) * 100.0
        diff = pm - ym
        flag = " ⚠️" if (n >= 50 and abs(diff) >= 4.0) else ""
        rows.append(f"| {lbl} | {n} | {pm:.1f}% | {ym:.1f}% | {diff:+.1f}pp{flag} |")
    return rows


def _nb_pmf(mu: np.ndarray, disp: float, max_t: int = 25) -> Tuple[np.ndarray, np.ndarray]:
    t = np.arange(0, max_t + 1)
    mc = np.clip(mu, 1.0, 12.0)[:, None]
    if disp <= 1.005:
        pmf = poisson.pmf(t[None, :], mc)
    else:
        pmf = nbinom.pmf(t[None, :], mc / (disp - 1.0), 1.0 / disp)
    pmf /= np.maximum(pmf.sum(axis=1, keepdims=True), 1e-12)
    return t, pmf


def _grid_eval(lh: np.ndarray, la: np.ndarray, tau: float, eps: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]
    ph = poisson.pmf(k[None, :], np.clip(lh, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)[:, None])
    pa = poisson.pmf(k[None, :], np.clip(la, config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)[:, None])
    ph /= ph.sum(axis=1, keepdims=True)
    pa /= pa.sum(axis=1, keepdims=True)
    g = ph[:, :, None] * pa[:, None, :]
    rh2, ra2 = g[:, margin >= 2].sum(axis=1), g[:, margin <= -2].sum(axis=1)
    rh1, ra1, rtie = g[:, margin == 1].sum(axis=1), g[:, margin == -1].sum(axis=1), g[:, margin == 0].sum(axis=1)
    ch2 = rh2 + eps * rh1
    ca2 = ra2 + eps * ra1
    ch1 = (1.0 - eps - tau) * rh1
    ca1 = (1.0 - eps - tau) * ra1
    ctie = rtie + tau * (rh1 + ra1)
    hreg, areg = ch2 + ch1, ca2 + ca1
    ots = np.clip(0.50 + config.OT_SKILL_TILT * (hreg - areg), 0.38, 0.62)
    pml = np.clip(hreg + ots * ctie, 0.01, 0.99)
    return pml, ch2, ca2, ctie, rh1, ra1


def _fit_cal_custom(
    rh: np.ndarray, ra: np.ndarray, rt: np.ndarray, pl: np.ndarray,
    y_win: np.ndarray, y_ot: np.ndarray, hs: np.ndarray, as_: np.ndarray,
    wide_bounds: bool = False, shift_decay: float = 450.0,
    force_w_sum: Optional[float] = None, force_disp: Optional[float] = None,
    use_platt: bool = True, per_line_platt: bool = False,
) -> Dict[str, Any]:
    n = len(rh)
    age = np.arange(n - 1, -1, -1, dtype=float)
    rec_w = np.exp(-age / 750.0); rec_w /= np.mean(rec_w)
    rec_ws = np.exp(-age / shift_decay); rec_ws /= np.mean(rec_ws)

    lam_sum, raw_diff = rh + ra, rh - ra
    obs_tie = float(np.average(y_ot, weights=rec_w))
    obs_2p = float(np.average((np.abs(hs - as_) >= 2.0).astype(float), weights=rec_w))

    b_int = (-0.20, 0.20) if wide_bounds else (-0.06, 0.06)
    b_slp = (0.80, 1.80) if wide_bounds else (0.95, 1.35)
    b_ta = (-0.20, 0.20) if wide_bounds else (-0.06, 0.06)
    b_tb = (0.60, 1.60) if wide_bounds else (0.80, 1.15)

    tau, eps, b0, b1 = 0.0, 0.0, 0.0, 1.15
    k = np.arange(0, config.POISSON_MAX_GOALS + 1)
    margin = k[:, None] - k[None, :]

    def _raw_comp(bi: float, bs: float):
        cd = bi + bs * raw_diff
        lh = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        la = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
        ph = poisson.pmf(k[None, :], lh[:, None]); pa = poisson.pmf(k[None, :], la[:, None])
        ph /= ph.sum(axis=1, keepdims=True); pa /= pa.sum(axis=1, keepdims=True)
        g = ph[:, :, None] * pa[:, None, :]
        return g[:, margin >= 2].sum(axis=1), g[:, margin <= -2].sum(axis=1), g[:, margin == 1].sum(axis=1), g[:, margin == -1].sum(axis=1), g[:, margin == 0].sum(axis=1)

    for _ in range(2):
        def ml_obj(par: np.ndarray, ct: float = tau, ce: float = eps) -> float:
            r2h, r2a, r1h, r1a, rt0 = _raw_comp(float(par[0]), float(par[1]))
            ch2, ca2 = r2h + ce * r1h, r2a + ce * r1a
            ch1, ca1 = (1.0 - ce - ct) * r1h, (1.0 - ce - ct) * r1a
            ctie = rt0 + ct * (r1h + r1a)
            hr, ar = ch2 + ch1, ca2 + ca1
            ots = np.clip(0.50 + config.OT_SKILL_TILT * (hr - ar), 0.38, 0.62)
            return float(log_loss(y_win, np.clip(hr + ots * ctie, 0.01, 0.99), sample_weight=rec_w))

        opt = minimize(ml_obj, x0=np.array([b0, b1]), bounds=[b_int, b_slp], method="L-BFGS-B")
        if opt.success:
            b0, b1 = float(opt.x[0]), float(opt.x[1])
        r2h, r2a, r1h, r1a, rt0 = _raw_comp(b0, b1)
        m1 = float(np.average(r1h + r1a, weights=rec_w))
        tau = float(np.clip((obs_tie - float(np.average(rt0, weights=rec_w))) / max(m1, 0.05), 0.0, 0.28))
        eps = float(np.clip((obs_2p - float(np.average(r2h + r2a, weights=rec_w))) / max(m1, 0.05), 0.0, 0.34))
        if tau + eps > 0.58:
            sc = 0.58 / (tau + eps)
            tau *= sc; eps *= sc

    cd = b0 + b1 * raw_diff
    p_grid_ml, _, _, _, _, _ = _grid_eval(0.5 * (lam_sum + cd), 0.5 * (lam_sum - cd), tau, eps)
    pl_c = np.clip(pl, 0.01, 0.99)

    def b_obj(par: np.ndarray) -> float:
        w, ta, tb = float(par[0]), float(par[1]), float(par[2])
        pb = np.clip(w * pl_c + (1.0 - w) * p_grid_ml, 0.01, 0.99)
        return float(log_loss(y_win, np.clip(expit(ta + tb * logit(pb)), 0.01, 0.99), sample_weight=rec_w))

    bopt = minimize(b_obj, x0=np.array([0.35, 0.0, 1.0]), bounds=[(0.0, 1.0 if wide_bounds else 0.65), b_ta, b_tb], method="L-BFGS-B")
    w_log, ta, tb = (float(bopt.x[0]), float(bopt.x[1]), float(bopt.x[2])) if bopt.success else (0.35, 0.0, 1.0)

    obs_tot = hs + as_
    y55, y65 = (obs_tot > 5.5).astype(int), (obs_tot > 6.5).astype(int)
    m60 = obs_tot != 6.0
    y60, rw60 = (obs_tot[m60] > 6.0).astype(int), rec_w[m60]

    def _raw_ov(pmf_arr: np.ndarray, t_arr: np.ndarray, ln: float) -> np.ndarray:
        po = pmf_arr[:, t_arr > ln + 1e-9].sum(axis=1)
        pu = pmf_arr[:, t_arr < ln - 1e-9].sum(axis=1)
        return np.clip(po / np.maximum(po + pu, 1e-9), 0.005, 0.995)

    w_lo, w_hi = (force_w_sum, force_w_sum) if force_w_sum is not None else (0.0, 1.0)
    d_lo, d_hi = (force_disp, force_disp) if force_disp is not None else (1.0, 2.20)
    a_b = (-0.55, 0.55) if use_platt else (0.0, 0.0)
    b_b = (0.75, 1.80) if use_platt else (1.0, 1.0)

    def tot_obj(par: np.ndarray) -> float:
        ws, dv, ap, bp = float(par[0]), float(par[1]), float(par[2]), float(par[3])
        comb = (1.0 - ws) * rt + ws * lam_sum
        sh = float(np.clip(np.average(obs_tot - comb, weights=rec_ws), -0.75, 0.75))
        t_arr, pmf = _nb_pmf(np.clip(comb + sh, 3.5, 9.5), dv)
        q55 = np.clip(expit(ap + bp * logit(_raw_ov(pmf, t_arr, 5.5))), 0.01, 0.99)
        q60 = np.clip(expit(ap + bp * logit(_raw_ov(pmf, t_arr, 6.0)[m60])), 0.01, 0.99)
        q65 = np.clip(expit(ap + bp * logit(_raw_ov(pmf, t_arr, 6.5))), 0.01, 0.99)
        return float(log_loss(y55, q55, sample_weight=rec_w) + log_loss(y60, q60, sample_weight=rw60) + log_loss(y65, q65, sample_weight=rec_w))

    x0_w = force_w_sum if force_w_sum is not None else 0.5
    x0_d = force_disp if force_disp is not None else 1.25
    topt = minimize(tot_obj, x0=np.array([x0_w, x0_d, 0.0, 1.0]), bounds=[(w_lo, w_hi), (d_lo, d_hi), a_b, b_b], method="L-BFGS-B")
    ws, dv, ap, bp = (float(topt.x[0]), float(topt.x[1]), float(topt.x[2]), float(topt.x[3])) if topt.success else (x0_w, x0_d, 0.0, 1.0)
    sh = float(np.clip(np.average(obs_tot - ((1.0 - ws) * rt + ws * lam_sum), weights=rec_ws), -0.75, 0.75))

    line_platt: Dict[float, Tuple[float, float]] = {5.5: (ap, bp), 6.0: (ap, bp), 6.5: (ap, bp)}
    if per_line_platt and use_platt:
        t_arr, pmf = _nb_pmf(np.clip((1.0 - ws) * rt + ws * lam_sum + sh, 3.5, 9.5), dv)
        for ln, yy, ww, mk in ((5.5, y55, rec_w, np.ones(n, dtype=bool)), (6.0, y60, rw60, m60), (6.5, y65, rec_w, np.ones(n, dtype=bool))):
            z_ln = logit(_raw_ov(pmf, t_arr, ln)[mk])
            lopt = minimize(
                lambda pp, z=z_ln, y=yy, w=ww: float(log_loss(y, np.clip(expit(float(pp[0]) + float(pp[1]) * z), 0.01, 0.99), sample_weight=w)),
                x0=np.array([ap, bp]), bounds=[(-0.6, 0.6), (0.6, 1.8)], method="L-BFGS-B",
            )
            if lopt.success:
                line_platt[ln] = (float(lopt.x[0]), float(lopt.x[1]))

    return {"b0": b0, "b1": b1, "tau": tau, "eps": eps, "w_logit": w_log, "ta": ta, "tb": tb, "tot_w_sum": ws, "tot_shift": sh, "tot_disp": dv, "pa": ap, "pb": bp, "line_platt": line_platt}


def _apply_cal(
    rh: np.ndarray, ra: np.ndarray, rt: np.ndarray, pl: np.ndarray, cal: Dict[str, Any]
) -> Dict[str, np.ndarray]:
    lam_sum = rh + ra
    cd = cal["b0"] + cal["b1"] * (rh - ra)
    lh = np.clip(0.5 * (lam_sum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    la = np.clip(0.5 * (lam_sum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS)
    pg, h2p, a2p, p_tie, _, _ = _grid_eval(lh, la, cal["tau"], cal["eps"])
    pb = np.clip(cal["w_logit"] * np.clip(pl, 0.01, 0.99) + (1.0 - cal["w_logit"]) * pg, 0.01, 0.99)
    p_ml = np.clip(expit(cal["ta"] + cal["tb"] * logit(pb)), 0.01, 0.99)
    lam_t = np.clip((1.0 - cal["tot_w_sum"]) * rt + cal["tot_w_sum"] * lam_sum + cal["tot_shift"], 3.5, 9.5)
    t_arr, pmf = _nb_pmf(lam_t, cal["tot_disp"])

    def _p_ln(ln: float) -> np.ndarray:
        po = pmf[:, t_arr > ln + 1e-9].sum(axis=1)
        pu = pmf[:, t_arr < ln - 1e-9].sum(axis=1)
        z = logit(np.clip(po / np.maximum(po + pu, 1e-9), 0.005, 0.995))
        aa, bb = cal["line_platt"][ln]
        return np.clip(expit(aa + bb * z), 0.01, 0.99)

    return {"ml": p_ml, "h_m15": np.clip(h2p, 0.01, 0.99), "a_m15": np.clip(a2p, 0.01, 0.99), "tie": p_tie, "lam_t": lam_t, "pmf": pmf, "t_arr": t_arr, "p55": _p_ln(5.5), "p60": _p_ln(6.0), "p65": _p_ln(6.5)}


def _fit_unpenalized_home_ridge(X_u: pd.DataFrame, y_u: pd.Series, w_u: np.ndarray, alpha_grid: np.ndarray) -> Tuple[StandardScaler, Ridge, float]:
    """Scale is_home by 10x after standardization so L2 shrinks is_home by 100x less (~unpenalized)."""
    cols_no_h = [c for c in X_u.columns if c != "is_home"]
    scaler = StandardScaler()
    Xn = scaler.fit_transform(X_u[cols_no_h])
    ih = (X_u["is_home"].to_numpy(dtype=float) - 0.5) * 10.0
    Xa = np.column_stack([Xn, ih])
    ya = y_u.to_numpy(dtype=float)
    tscv = TimeSeriesSplit(n_splits=4)
    n_full = max(float(w_u.sum()), 1.0)
    best_a, best_e = float(alpha_grid[len(alpha_grid) // 2]), 1e9
    for a in alpha_grid:
        errs, ws = [], []
        for tr, va in tscv.split(Xa):
            reg = Ridge(alpha=float(a) * (max(float(w_u[tr].sum()), 1.0) / n_full))
            reg.fit(Xa[tr], ya[tr], sample_weight=w_u[tr])
            errs.append(float(np.average((ya[va] - reg.predict(Xa[va])) ** 2, weights=w_u[va])))
            ws.append(float(w_u[va].sum()))
        ae = float(np.average(errs, weights=ws))
        if ae < best_e:
            best_e, best_a = ae, float(a)
    reg = Ridge(alpha=best_a)
    reg.fit(Xa, ya, sample_weight=w_u)
    return scaler, reg, best_a


def _run_oof_preds(
    df: pd.DataFrame, mode: str = "unified", wide_c_grid: bool = False
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    X_h = features.get_side_feature_matrix(df, "home")[model.SIDE_TRAIN_COLS].copy()
    X_a = features.get_side_feature_matrix(df, "away")[model.SIDE_TRAIN_COLS].copy()
    X_t = features.get_total_feature_matrix(df)[model.TOTAL_TRAIN_COLS].copy()
    X_d = (X_h - X_a)[model.ML_DIFF_COLS].astype(float)
    y_h = df["target_home_reg"].astype(float)
    y_a = df["target_away_reg"].astype(float)
    y_t = df["target_official_total"].astype(float)
    y_w = pd.to_numeric(df["home_winner"], errors="coerce").fillna(0).astype(int)

    n = len(df)
    age = np.arange(n - 1, -1, -1, dtype=float)
    w_all = np.exp(-age / model.TRAIN_DECAY_SCALE_GAMES); w_all /= np.mean(w_all)

    oof_h = np.full(n, np.nan); oof_a = np.full(n, np.nan)
    oof_t = np.full(n, np.nan); oof_l = np.full(n, np.nan)
    a_grid = np.logspace(1.0, 4.5, 24) if wide_c_grid else model.ALPHA_GRID
    tscv = TimeSeriesSplit(n_splits=5)

    for tr, te in tscv.split(X_h):
        wt = w_all[tr] / np.mean(w_all[tr])
        X_u, y_u, w_u = model._interleave_home_away(X_h.iloc[tr], y_h.iloc[tr], X_a.iloc[tr], y_a.iloc[tr], wt)
        Xh_te, Xa_te = X_h.iloc[te].copy(), X_a.iloc[te].copy()
        Xh_te["is_home"], Xa_te["is_home"] = 1.0, 0.0

        if mode == "unpen_home":
            sc, reg, _ = _fit_unpenalized_home_ridge(X_u, y_u, w_u, a_grid)
            cn = [c for c in X_u.columns if c != "is_home"]
            oof_h[te] = reg.predict(np.column_stack([sc.transform(Xh_te[cn]), np.full(len(te), 5.0)]))
            oof_a[te] = reg.predict(np.column_stack([sc.transform(Xa_te[cn]), np.full(len(te), -5.0)]))
        elif mode == "separate":
            mh, _ = model._fit_weighted_ridge_ts(X_h.iloc[tr], y_h.iloc[tr], wt)
            ma, _ = model._fit_weighted_ridge_ts(X_a.iloc[tr], y_a.iloc[tr], wt)
            oof_h[te] = mh.predict(X_h.iloc[te])
            oof_a[te] = ma.predict(X_a.iloc[te])
        else:
            gp, _ = model._fit_weighted_ridge_ts(X_u, y_u, w_u)
            oof_h[te] = gp.predict(Xh_te)
            oof_a[te] = gp.predict(Xa_te)

        if wide_c_grid:
            orig_c = model.C_GRID
            try:
                model.C_GRID = np.logspace(-3.5, 0.0, 20)
                mp, _ = model._fit_weighted_logit_ts(X_d.iloc[tr], y_w.iloc[tr], wt)
            finally:
                model.C_GRID = orig_c
        else:
            mp, _ = model._fit_weighted_logit_ts(X_d.iloc[tr], y_w.iloc[tr], wt)
        oof_l[te] = mp.predict_proba(X_d.iloc[te])[:, 1]

        tp, _ = model._fit_weighted_ridge_ts(X_t.iloc[tr], y_t.iloc[tr], wt)
        oof_t[te] = tp.predict(X_t.iloc[te])

    return oof_h, oof_a, oof_t, oof_l


def _score_eval(sub: pd.DataFrame, preds: Dict[str, np.ndarray]) -> Dict[str, Any]:
    yw = pd.to_numeric(sub["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    hs = pd.to_numeric(sub["home_score"], errors="coerce").to_numpy(dtype=float)
    as_ = pd.to_numeric(sub["away_score"], errors="coerce").to_numpy(dtype=float)
    tot = hs + as_
    m60 = tot != 6.0
    ml_ll = _bce(yw, preds["ml"])
    ml_br = float(brier_score_loss(yw, preds["ml"]))
    ml_acc = float(np.mean((preds["ml"] >= 0.5) == yw)) * 100.0
    ca, cb = _calib_intercept_slope(yw, preds["ml"])
    pl_hb = float(brier_score_loss(((hs - as_) >= 2.0).astype(int), preds["h_m15"]))
    pl_ab = float(brier_score_loss(((as_ - hs) >= 2.0).astype(int), preds["a_m15"]))
    ll55 = _bce((tot > 5.5).astype(float), preds["p55"])
    ll60 = _bce((tot[m60] > 6.0).astype(float), preds["p60"][m60])
    ll65 = _bce((tot > 6.5).astype(float), preds["p65"])
    tot_ll = float((ll55 + ll60 + ll65) / 3.0)
    acc55 = float(np.mean((preds["p55"] >= 0.5) == (tot > 5.5))) * 100.0
    return {
        "ml_ll": round(ml_ll, 4), "ml_br": round(ml_br, 4), "ml_acc": round(ml_acc, 1),
        "calib_a": ca, "calib_b": cb,
        "pl_hb": round(pl_hb, 4), "pl_ab": round(pl_ab, 4),
        "tot_ll": round(tot_ll, 4), "ll55": round(ll55, 4), "ll65": round(ll65, 4), "acc55": round(acc55, 1),
        "h_bias": round(float((preds["ml"].mean() - yw.mean()) * 100.0), 2),
        "t_bias": round(float(preds["lam_t"].mean() - tot.mean()), 3),
    }


def _load_games_with_odds_cache() -> pd.DataFrame:
    games = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    if not config.ODDS_CACHE_CSV.exists():
        return games
    try:
        oc = pd.read_csv(config.ODDS_CACHE_CSV, dtype={"game_id": str})
    except Exception:
        return games
    if oc.empty:
        return games
    oc_map = {espn_client.clean_str(r["game_id"]): r.to_dict() for _, r in oc.iterrows() if espn_client.clean_str(r["game_id"])}
    out = games.copy()
    for idx, r in out.iterrows():
        gid = espn_client.clean_str(r.get("game_id"))
        c = oc_map.get(gid)
        if not c:
            continue
        swapped = bool(
            espn_client.clean_str(c.get("home_team")) == espn_client.clean_str(r.get("away_team"))
            and espn_client.clean_str(c.get("away_team")) == espn_client.clean_str(r.get("home_team"))
        )
        if swapped:
            c = espn_client._flip_odds_sides(c)
        for k in ("home_ml", "away_ml", "home_spread", "away_spread", "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds"):
            if espn_client.safe_float(out.at[idx, k]) is None and espn_client.safe_float(c.get(k)) is not None:
                out.at[idx, k] = c.get(k)
    return out


def _optimal_w_mkt(y: np.ndarray, p_raw: np.ndarray, p_mkt: np.ndarray) -> Tuple[float, float, float, float]:
    zr = logit(np.clip(p_raw, 0.005, 0.995))
    zm = logit(np.clip(p_mkt, 0.005, 0.995))
    bw, bl = 0.5, 999.0
    for w in W_GRID:
        ll = _bce(y, expit((1.0 - w) * zr + w * zm))
        if ll < bl:
            bl, bw = ll, float(w)
    return (round(bw, 2), round(bl, 4), round(_bce(y, expit(zr)), 4), round(_bce(y, expit(zm)), 4))


def _sim_market_roi(
    sub: pd.DataFrame, preds: Dict[str, np.ndarray], w_side: float, w_tot: float,
    fee_mode: str = "dk",
) -> Dict[str, Any]:
    ml_w = ml_l = pl_w = pl_l = tot_w = tot_l = tot_p = 0
    ml_pnl = ml_r = pl_pnl = pl_r = tot_pnl = tot_r = 0.0
    h_pnl = a_pnl = h_n = a_n = 0.0
    o55_w = o55_l = u65_w = u65_l = 0
    o55_pnl = u65_pnl = 0.0
    m15_w = m15_l = p15_w = p15_l = 0
    m15_pnl = p15_pnl = 0.0

    def _eval_price(p_mod: float, p_nv: float, book_odds: Optional[int], p_push: float = 0.0) -> Tuple[float, float, float]:
        if fee_mode == "dk":
            ev = project.compute_true_ev(p_mod, book_odds, p_push=p_push)
            imp = project.american_to_implied_prob(book_odds)
            b = project.american_to_profit_per_unit(book_odds)
            if ev is None or imp is None or b is None:
                return (-1.0, -1.0, 0.0)
            return (ev, p_mod - imp, b)
        coef = 0.0 if fee_mode == "maker0" else (0.07 if fee_mode == "kal07" else 0.11)
        px = min(max(p_nv, 0.02), 0.98)
        ev, edge, cost = exchanges.calc_ev_for_price(p_mod, px, coef)
        b = (1.0 - cost) / cost
        return (ev, edge, b)

    for i, (_, r) in enumerate(sub.iterrows()):
        hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
        if hs is None or as_ is None or hs == as_:
            continue
        # ML
        hm, am = espn_client.parse_american_odds(r.get("home_ml")), espn_client.parse_american_odds(r.get("away_ml"))
        hnv, anv = project.devig_two_way(project.american_to_implied_prob(hm), project.american_to_implied_prob(am))
        ml_pick_side = ""
        ml_best_ev = -1.0
        ml_best_b = 0.0
        if hnv is not None and anv is not None:
            ph = float(expit((1.0 - w_side) * logit(preds["ml"][i]) + w_side * logit(hnv)))
            for s, pm, pnv, od in (("home", ph, hnv, hm), ("away", 1.0 - ph, anv, am)):
                ev, ed, b = _eval_price(pm, pnv, od)
                if ev >= 0.03 and ed >= 0.015 and pm >= 0.42 and ev > ml_best_ev:
                    ml_best_ev, ml_pick_side, ml_best_b = ev, s, b

        # PL
        hsp = espn_client.safe_float(r.get("home_spread"))
        hso, aso = espn_client.parse_american_odds(r.get("home_spread_odds")), espn_client.parse_american_odds(r.get("away_spread_odds"))
        pl_pick_side, pl_ln, pl_best_ev, pl_best_b = "", None, -1.0, 0.0
        if hsp is not None and abs(abs(hsp) - 1.5) < 1e-4:
            hpnv, apnv = project.devig_two_way(project.american_to_implied_prob(hso), project.american_to_implied_prob(aso))
            if hpnv is not None and apnv is not None:
                p_hr = float(preds["h_m15"][i] if hsp < 0 else (1.0 - preds["a_m15"][i]))
                ph = float(expit((1.0 - w_side) * logit(np.clip(p_hr, 0.005, 0.995)) + w_side * logit(hpnv)))
                for s, ln, pm, pnv, od in (("home", hsp, ph, hpnv, hso), ("away", -hsp, 1.0 - ph, apnv, aso)):
                    ev, ed, b = _eval_price(pm, pnv, od)
                    if ev >= 0.03 and ed >= 0.015 and ev > pl_best_ev:
                        pl_best_ev, pl_pick_side, pl_ln, pl_best_b = ev, s, ln, b

        # Single-Best-Side
        if ml_pick_side and pl_pick_side and ml_pick_side == pl_pick_side:
            if pl_best_ev >= ml_best_ev:
                ml_pick_side = ""
            else:
                pl_pick_side = ""

        if ml_pick_side:
            win = (hs > as_) if ml_pick_side == "home" else (as_ > hs)
            dp = ml_best_b if win else -1.0
            ml_pnl += dp; ml_r += 1.0
            ml_w += int(win); ml_l += int(not win)
            if ml_pick_side == "home": h_pnl += dp; h_n += 1
            else: a_pnl += dp; a_n += 1

        if pl_pick_side and pl_ln is not None:
            margin = (hs - as_) if pl_pick_side == "home" else (as_ - hs)
            win = (margin + pl_ln) > 0
            dp = pl_best_b if win else -1.0
            pl_pnl += dp; pl_r += 1.0
            pl_w += int(win); pl_l += int(not win)
            if pl_pick_side == "home": h_pnl += dp; h_n += 1
            else: a_pnl += dp; a_n += 1
            if pl_ln < 0: m15_pnl += dp; m15_w += int(win); m15_l += int(not win)
            else: p15_pnl += dp; p15_w += int(win); p15_l += int(not win)

        # Totals (5.5 / 6.5 only for clean exchange comparison)
        tl = espn_client.safe_float(r.get("total_line"))
        oo, uo = espn_client.parse_american_odds(r.get("over_odds")), espn_client.parse_american_odds(r.get("under_odds"))
        if tl is not None and tl in (5.5, 6.5):
            onv, unv = project.devig_two_way(project.american_to_implied_prob(oo), project.american_to_implied_prob(uo))
            if onv is not None and unv is not None:
                p_raw_o = float(preds["p55"][i] if tl == 5.5 else preds["p65"][i])
                po = float(expit((1.0 - w_tot) * logit(p_raw_o) + w_tot * logit(onv)))
                best_ev, pick_s, best_b = -1.0, "", 0.0
                for s, pm, pnv, od in (("OVER", po, onv, oo), ("UNDER", 1.0 - po, unv, uo)):
                    ev, ed, b = _eval_price(pm, pnv, od)
                    if ev >= 0.03 and ed >= 0.015 and ev > best_ev:
                        best_ev, pick_s, best_b = ev, s, b
                if pick_s:
                    win = ((hs + as_) > tl) if pick_s == "OVER" else ((hs + as_) < tl)
                    dp = best_b if win else -1.0
                    tot_pnl += dp; tot_r += 1.0
                    tot_w += int(win); tot_l += int(not win)
                    if pick_s == "OVER" and tl == 5.5: o55_pnl += dp; o55_w += int(win); o55_l += int(not win)
                    if pick_s == "UNDER" and tl == 6.5: u65_pnl += dp; u65_w += int(win); u65_l += int(not win)

    tr = ml_r + pl_r + tot_r
    tp = ml_pnl + pl_pnl + tot_pnl
    return {
        "n": int(tr), "pnl": round(tp, 2), "roi": round(100.0 * tp / tr, 1) if tr > 0 else 0.0,
        "ml": (ml_w, ml_l, round(ml_pnl, 2), round(100.0 * ml_pnl / ml_r, 1) if ml_r else 0.0),
        "pl": (pl_w, pl_l, round(pl_pnl, 2), round(100.0 * pl_pnl / pl_r, 1) if pl_r else 0.0),
        "tot": (tot_w, tot_l, round(tot_pnl, 2), round(100.0 * tot_pnl / tot_r, 1) if tot_r else 0.0),
        "home": (int(h_n), round(h_pnl, 2), round(100.0 * h_pnl / h_n, 1) if h_n else 0.0),
        "away": (int(a_n), round(a_pnl, 2), round(100.0 * a_pnl / a_n, 1) if a_n else 0.0),
        "m15": (m15_w, m15_l, round(m15_pnl, 2)), "p15": (p15_w, p15_l, round(p15_pnl, 2)),
        "o55": (o55_w, o55_l, round(o55_pnl, 2)), "u65": (u65_w, u65_l, round(u65_pnl, 2)),
    }


def main() -> None:
    config.ensure_directories()
    print("[audit] Loading cached games & MoneyPuck xG...")
    games = _load_games_with_odds_cache()
    mp_df = features._load_moneypuck_games()
    feat_df = features.build_feature_table(games, mp_df=mp_df)
    post = feat_df[feat_df["game_state"] == "post"].dropna(
        subset=["target_home_reg", "target_away_reg", "target_official_total", "home_score", "away_score"]
    ).sort_values(["game_date_et", "commence_time_utc", "game_id"]).reset_index(drop=True)

    lines: List[str] = [
        "# 🧪 NHL Quant Calibration & Backtest Audit (Read-Only)",
        "",
        f"**Generated UTC:** `{datetime.now(timezone.utc).isoformat()[:19]}Z` | **Live `v19` untouched** | **Total Final Games:** `{len(post):,}`",
        "",
        "## 0. Historical Data & Closing Odds Coverage",
        "",
        "| Season | Games | ML Odds | Spread Odds | Total Odds | Home Win% | OT/SO% | 2+ Margin% | Avg Tot | O5.5% | O6.5% | P(T=6)% |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for szn, grp in post.groupby("season"):
        hs = pd.to_numeric(grp["home_score"], errors="coerce")
        as_ = pd.to_numeric(grp["away_score"], errors="coerce")
        tot = hs + as_
        n_ml = int((grp["home_ml"].apply(espn_client.parse_american_odds).notna() & grp["away_ml"].apply(espn_client.parse_american_odds).notna()).sum())
        n_sp = int((grp["home_spread_odds"].apply(espn_client.parse_american_odds).notna() & grp["away_spread_odds"].apply(espn_client.parse_american_odds).notna()).sum())
        n_tt = int((grp["over_odds"].apply(espn_client.parse_american_odds).notna() & grp["under_odds"].apply(espn_client.parse_american_odds).notna()).sum())
        lines.append(
            f"| {int(szn)} | {len(grp)} | {n_ml} | {n_sp} | {n_tt} | {(hs > as_).mean()*100:.1f}% | "
            f"{pd.to_numeric(grp['is_ot_so'], errors='coerce').fillna(0).mean()*100:.1f}% | "
            f"{((hs - as_).abs() >= 2).mean()*100:.1f}% | {tot.mean():.2f} | {(tot > 5.5).mean()*100:.1f}% | "
            f"{(tot > 6.5).mean()*100:.1f}% | {(tot == 6).mean()*100:.1f}% |"
        )

    # Modern training base (season >= 2025, identical to v19)
    t25 = post[pd.to_numeric(post["season"], errors="coerce") >= 2025].reset_index(drop=True)
    print(f"[audit] Running walk-forward OOF on {len(t25)} modern games (season>=2025)...")
    rh, ra, rt, pl = _run_oof_preds(t25, mode="unified")
    ok = (~np.isnan(rh)) & (~np.isnan(ra)) & (~np.isnan(rt)) & (~np.isnan(pl))
    sub25 = t25.loc[ok].reset_index(drop=True)
    rh, ra, rt, pl = rh[ok], ra[ok], rt[ok], pl[ok]
    sp = max(len(sub25) // 2, 100)
    tr_s, te_s = slice(0, sp), slice(sp, len(sub25))
    te_df = sub25.iloc[te_s].reset_index(drop=True)

    yw_tr = pd.to_numeric(sub25["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)[tr_s]
    yo_tr = pd.to_numeric(sub25["is_ot_so"], errors="coerce").fillna(0).to_numpy(dtype=float)[tr_s]
    hs_tr = pd.to_numeric(sub25["home_score"], errors="coerce").to_numpy(dtype=float)[tr_s]
    as_tr = pd.to_numeric(sub25["away_score"], errors="coerce").to_numpy(dtype=float)[tr_s]

    yw_te = pd.to_numeric(te_df["home_winner"], errors="coerce").fillna(0).to_numpy(dtype=int)
    hs_te = pd.to_numeric(te_df["home_score"], errors="coerce").to_numpy(dtype=float)
    as_te = pd.to_numeric(te_df["away_score"], errors="coerce").to_numpy(dtype=float)
    tot_te = hs_te + as_te

    base_cal = _fit_cal_custom(rh[tr_s], ra[tr_s], rt[tr_s], pl[tr_s], yw_tr, yo_tr, hs_tr, as_tr)
    base_pr = _apply_cal(rh[te_s], ra[te_s], rt[te_s], pl[te_s], base_cal)
    base_sc = _score_eval(te_df, base_pr)

    # §1 Deep Calibration Tables on Unseen Holdout
    ml_edges = [0.0, 0.36, 0.42, 0.48, 0.52, 0.58, 0.64, 1.01]
    ml_lbls = ["<36%", "36–42%", "42–48%", "48–52%", "52–58%", "58–64%", "64%+"]
    pl_edges = [0.0, 0.25, 0.32, 0.38, 0.45, 1.01]
    pl_lbls = ["<25%", "25–32%", "32–38%", "38–45%", "45%+"]
    t_edges = [0.0, 0.44, 0.49, 0.53, 0.58, 1.01]
    t_lbls = ["<44%", "44–49%", "49–53%", "53–58%", "58%+"]

    hb2b = pd.to_numeric(te_df["h_att_is_b2b"], errors="coerce").fillna(0).to_numpy() == 1
    ab2b = pd.to_numeric(te_df["a_att_is_b2b"], errors="coerce").fillna(0).to_numpy() == 1
    hfav = base_pr["ml"] >= 0.50

    lines.extend([
        "",
        f"## 1. Unseen Holdout Calibration Audit (`v19`, n={len(te_df):,}, {te_df['game_date_et'].min()} → {te_df['game_date_et'].max()})",
        "",
        f"**ML Summary:** LL=`{base_sc['ml_ll']}` · Brier=`{base_sc['ml_br']}` · Acc=`{base_sc['ml_acc']}%` · Calib `(a={base_sc['calib_a']}, b={base_sc['calib_b']})` *(ideal: `0.0, 1.0`)* · ECE=`{_ece(yw_te, base_pr['ml'], ml_edges)}`",
        "",
        "| Home Win% Bin | n | Pred% | Actual% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: |",
        *_bin_table(yw_te, base_pr["ml"], ml_edges, ml_lbls),
        "",
        "| Subgroup | n | Pred Home% | Actual Home% | Bias |",
        "| :--- | :---: | :---: | :---: | :---: |",
        f"| Home Fav (`p≥50%`) | {int(hfav.sum())} | {base_pr['ml'][hfav].mean()*100:.1f}% | {yw_te[hfav].mean()*100:.1f}% | {(base_pr['ml'][hfav].mean()-yw_te[hfav].mean())*100:+.1f}pp |",
        f"| Home Dog (`p<50%`) | {int((~hfav).sum())} | {base_pr['ml'][~hfav].mean()*100:.1f}% | {yw_te[~hfav].mean()*100:.1f}% | {(base_pr['ml'][~hfav].mean()-yw_te[~hfav].mean())*100:+.1f}pp |",
        f"| Home on B2B | {int(hb2b.sum())} | {base_pr['ml'][hb2b].mean()*100:.1f}% | {yw_te[hb2b].mean()*100:.1f}% | {(base_pr['ml'][hb2b].mean()-yw_te[hb2b].mean())*100:+.1f}pp |",
        f"| Away on B2B | {int(ab2b.sum())} | {base_pr['ml'][ab2b].mean()*100:.1f}% | {yw_te[ab2b].mean()*100:.1f}% | {(base_pr['ml'][ab2b].mean()-yw_te[ab2b].mean())*100:+.1f}pp |",
        "",
        f"### 1B. Puck Line `-1.5` Calibration (Home Brier `{base_sc['pl_hb']}` · Away Brier `{base_sc['pl_ab']}`)",
        "",
        "**Home `-1.5` (2+ goal home win):**",
        "| Bin | n | Pred% | Actual% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: |",
        *_bin_table(((hs_te - as_te) >= 2).astype(int), base_pr["h_m15"], pl_edges, pl_lbls),
        "",
        "**Away `-1.5` (2+ goal away win):**",
        "| Bin | n | Pred% | Actual% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: |",
        *_bin_table(((as_te - hs_te) >= 2).astype(int), base_pr["a_m15"], pl_edges, pl_lbls),
        "",
        f"### 1C. Totals Calibration (`Avg Tot LL = {base_sc['tot_ll']}`, `Tot Bias = {base_sc['t_bias']:+.3f}g`)",
        "",
        "**O/U 5.5 (Over%):**",
        "| Bin | n | Pred% | Actual% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: |",
        *_bin_table((tot_te > 5.5).astype(int), base_pr["p55"], t_edges, t_lbls),
        "",
        "**O/U 6.5 (Over%):**",
        "| Bin | n | Pred% | Actual% | Bias |",
        "| :---: | :---: | :---: | :---: | :---: |",
        *_bin_table((tot_te > 6.5).astype(int), base_pr["p65"], t_edges, t_lbls),
        "",
        "**Exact Official Total PMF (`T=0..11+`, Actual vs. NegBin):**",
        "| Goals | Actual% | Model NB% | Diff |",
        "| :---: | :---: | :---: | :---: |",
    ])
    t_arr, pmf_arr = base_pr["t_arr"], base_pr["pmf"]
    for g_val in range(0, 12):
        if g_val < 11:
            act_p = float((tot_te == g_val).mean()) * 100.0
            mod_p = float(pmf_arr[:, t_arr == g_val].sum(axis=1).mean()) * 100.0
            lbl = str(g_val)
        else:
            act_p = float((tot_te >= 11).mean()) * 100.0
            mod_p = float(pmf_arr[:, t_arr >= 11].sum(axis=1).mean()) * 100.0
            lbl = "11+"
        lines.append(f"| {lbl} | {act_p:.1f}% | {mod_p:.1f}% | {mod_p - act_p:+.1f}pp |")

    # §2 Out-of-Sample Counterfactual Experiments (same exact te_df!)
    print("[audit] Running OOS counterfactual experiments...")
    exp_rows: List[Tuple[str, Dict[str, Any]]] = [("v19 Baseline", base_sc)]
    for lbl, kw in (
        ("Un-pinned Cal Bounds", {"wide_bounds": True}),
        ("Tot w_sum=0.0 (TotRidge)", {"force_w_sum": 0.0}),
        ("Tot w_sum=0.5 (50/50)", {"force_w_sum": 0.5}),
        ("Tot w_sum=1.0 (GoalSum)", {"force_w_sum": 1.0}),
        ("Tot Poisson (disp=1.0)", {"force_disp": 1.0}),
        ("Tot NB No-Platt", {"use_platt": False}),
        ("Tot Per-Line Platt", {"per_line_platt": True}),
        ("Tot shift_decay=300", {"shift_decay": 300.0}),
        ("Tot shift_decay=750", {"shift_decay": 750.0}),
        ("Tot shift_decay=1200", {"shift_decay": 1200.0}),
    ):
        cc = _fit_cal_custom(rh[tr_s], ra[tr_s], rt[tr_s], pl[tr_s], yw_tr, yo_tr, hs_tr, as_tr, **kw)
        exp_rows.append((lbl, _score_eval(te_df, _apply_cal(rh[te_s], ra[te_s], rt[te_s], pl[te_s], cc))))

    for lbl, md, wc in (
        ("Unpenalized is_home", "unpen_home", False),
        ("Separate H/A Ridge (1xN)", "separate", False),
        ("Wider C_GRID (ML Logit)", "unified", True),
    ):
        rh2, ra2, rt2, pl2 = _run_oof_preds(t25, mode=md, wide_c_grid=wc)
        rh2, ra2, rt2, pl2 = rh2[ok], ra2[ok], rt2[ok], pl2[ok]
        cc2 = _fit_cal_custom(rh2[tr_s], ra2[tr_s], rt2[tr_s], pl2[tr_s], yw_tr, yo_tr, hs_tr, as_tr)
        exp_rows.append((lbl, _score_eval(te_df, _apply_cal(rh2[te_s], ra2[te_s], rt2[te_s], pl2[te_s], cc2))))

    # Test including 2023-24 season, evaluated strictly on identical te_df dates
    min_te_date = str(te_df["game_date_et"].min())
    rh24, ra24, rt24, pl24 = _run_oof_preds(post, mode="unified")
    ok24 = (~np.isnan(rh24)) & (~np.isnan(ra24)) & (~np.isnan(rt24)) & (~np.isnan(pl24))
    sub24 = post.loc[ok24].reset_index(drop=True)
    rh24, ra24, rt24, pl24 = rh24[ok24], ra24[ok24], rt24[ok24], pl24[ok24]
    tr24_m = sub24["game_date_et"].astype(str) < min_te_date
    te24_m = sub24["game_date_et"].astype(str) >= min_te_date
    if tr24_m.sum() >= 200 and te24_m.sum() >= 100:
        c24 = _fit_cal_custom(
            rh24[tr24_m], ra24[tr24_m], rt24[tr24_m], pl24[tr24_m],
            pd.to_numeric(sub24.loc[tr24_m, "home_winner"]).fillna(0).to_numpy(dtype=int),
            pd.to_numeric(sub24.loc[tr24_m, "is_ot_so"]).fillna(0).to_numpy(dtype=float),
            pd.to_numeric(sub24.loc[tr24_m, "home_score"]).to_numpy(dtype=float),
            pd.to_numeric(sub24.loc[tr24_m, "away_score"]).to_numpy(dtype=float),
        )
        p24 = _apply_cal(rh24[te24_m], ra24[te24_m], rt24[te24_m], pl24[te24_m], c24)
        exp_rows.append(("Include 2023-24 Data", _score_eval(sub24.loc[te24_m].reset_index(drop=True), p24)))

    lines.extend([
        "",
        "## 2. Out-of-Sample Counterfactual Experiments (Lower LL / Brier = Better)",
        "",
        "| Experiment | ML LL | ML Brier | ML Acc | Cal (a, b) | PL H/A Brier | Tot LL | O5.5 Acc | H-Bias | T-Bias |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ])
    for name, sc in exp_rows:
        lines.append(
            f"| **{name}** | `{sc['ml_ll']}` | `{sc['ml_br']}` | {sc['ml_acc']}% | `({sc['calib_a']},{sc['calib_b']})` | "
            f"`{sc['pl_hb']}/{sc['pl_ab']}` | `{sc['tot_ll']}` | {sc['acc55']}% | {sc['h_bias']:+.2f}pp | {sc['t_bias']:+.3f}g |"
        )

    # §3 Real Historical Closing-Odds Market Benchmark & Simulated ROI
    has_ml_mask = (te_df["home_ml"].apply(espn_client.parse_american_odds).notna() & te_df["away_ml"].apply(espn_client.parse_american_odds).notna()).to_numpy()
    lines.extend(["", f"## 3. Historical Market Benchmark (Holdout Games With Real Closing Odds: n={int(has_ml_mask.sum())})", ""])
    if int(has_ml_mask.sum()) >= 20:
        ym, prm, pmm = [], [], []
        yp, prp, pmp = [], [], []
        yt, prt, pmt = [], [], []
        for i, (_, r) in enumerate(te_df.iterrows()):
            hs, as_ = espn_client.safe_int(r.get("home_score")), espn_client.safe_int(r.get("away_score"))
            if hs is None or as_ is None or hs == as_:
                continue
            hm, am = espn_client.parse_american_odds(r.get("home_ml")), espn_client.parse_american_odds(r.get("away_ml"))
            hnv, _ = project.devig_two_way(project.american_to_implied_prob(hm), project.american_to_implied_prob(am))
            if hnv is not None:
                ym.append(1 if hs > as_ else 0); prm.append(float(base_pr["ml"][i])); pmm.append(hnv)
            hsp = espn_client.safe_float(r.get("home_spread"))
            hso, aso = espn_client.parse_american_odds(r.get("home_spread_odds")), espn_client.parse_american_odds(r.get("away_spread_odds"))
            hpnv, _ = project.devig_two_way(project.american_to_implied_prob(hso), project.american_to_implied_prob(aso))
            if hsp is not None and abs(abs(hsp) - 1.5) < 1e-4 and hpnv is not None:
                yp.append(1 if ((hs - as_) + hsp > 0) else 0)
                prp.append(float(base_pr["h_m15"][i] if hsp < 0 else (1.0 - base_pr["a_m15"][i])))
                pmp.append(hpnv)
            tl = espn_client.safe_float(r.get("total_line"))
            oo, uo = espn_client.parse_american_odds(r.get("over_odds")), espn_client.parse_american_odds(r.get("under_odds"))
            onv, _ = project.devig_two_way(project.american_to_implied_prob(oo), project.american_to_implied_prob(uo))
            if tl is not None and tl in (5.5, 6.5) and onv is not None:
                yt.append(1 if (hs + as_) > tl else 0)
                prt.append(float(base_pr["p55"][i] if tl == 5.5 else base_pr["p65"][i]))
                pmt.append(onv)

        lines.extend(["| Market | n | Raw Model LL | DK No-Vig LL | Optimal `w*` | Blended LL |", "| :--- | :---: | :---: | :---: | :---: | :---: |"])
        for lbl, yy, pr, pm in (("Moneyline", ym, prm, pmm), ("Puck Line ±1.5", yp, prp, pmp), ("Totals (5.5/6.5)", yt, prt, pmt)):
            if len(yy) >= 20:
                bw, bll, rll, mll = _optimal_w_mkt(np.array(yy, dtype=float), np.array(pr), np.array(pm))
                lines.append(f"| {lbl} | {len(yy)} | `{rll}` | `{mll}` | **`{bw}`** | `{bll}` |")

        lines.extend(["", "### 3B. Simulated Flat-1u ROI Across `W_MKT` (DK Closing Odds)", "", "| `W_MKT` (Side/Tot) | Bets | Net Units | ROI% | ML | PL | Tot | Home | Away |", "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
        for ws, wt in ((0.0, 0.0), (0.25, 0.45), (0.40, 0.50), (0.50, 0.55), (0.60, 0.65), (0.75, 0.75)):
            sm = _sim_market_roi(te_df, base_pr, ws, wt, fee_mode="dk")
            lines.append(f"| `{ws:.2f}/{wt:.2f}` | {sm['n']} | `{sm['pnl']:+.2f}u` | `{sm['roi']:+.1f}%` | {sm['ml'][0]}-{sm['ml'][1]} ({sm['ml'][2]:+.1f}u) | {sm['pl'][0]}-{sm['pl'][1]} ({sm['pl'][2]:+.1f}u) | {sm['tot'][0]}-{sm['tot'][1]} ({sm['tot'][2]:+.1f}u) | {sm['home'][2]:+.1f}% | {sm['away'][2]:+.1f}% |")

        lines.extend(["", "### 3C. Execution Fee Sensitivity at `v19` (`W_MKT = 0.50 / 0.55`)", "", "| Mode | Bets | Net Units | ROI% | `-1.5` | `+1.5` | `O5.5` | `U6.5` |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
        for fm, lbl in (("maker0", "Exchange Maker ($0)"), ("dk", "DraftKings Close"), ("kal07", "Kalshi Taker (0.07)"), ("pmus11", "PMUS Taker (0.11)")):
            sm = _sim_market_roi(te_df, base_pr, 0.50, 0.55, fee_mode=fm)
            lines.append(f"| {lbl} | {sm['n']} | `{sm['pnl']:+.2f}u` | `{sm['roi']:+.1f}%` | {sm['m15'][0]}-{sm['m15'][1]} ({sm['m15'][2]:+.1f}u) | {sm['p15'][0]}-{sm['p15'][1]} ({sm['p15'][2]:+.1f}u) | {sm['o55'][0]}-{sm['o55'][1]} ({sm['o55'][2]:+.1f}u) | {sm['u65'][0]}-{sm['u65'][1]} ({sm['u65'][2]:+.1f}u) |")
    else:
        lines.append("*Fewer than 20 historical holdout games contain closing odds in `nhl_games.csv` / `odds_cache.csv`. Market backtest expands automatically as `forward_log.csv` accumulates.*")

    OUT_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[audit] Wrote complete report to {OUT_PATH}.")


if __name__ == "__main__":
    main()
