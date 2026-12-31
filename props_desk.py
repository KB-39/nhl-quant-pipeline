from __future__ import annotations

import re
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
from scipy.special import expit, logit
from scipy.stats import poisson
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import config
import espn_client
import exchanges
import features
import goalies
import injuries
import model
import project

ET_ZONE = ZoneInfo(config.TZ_ET)
CT_ZONE = ZoneInfo(config.TZ_CT)

PROPS_MD = config.REPORTS_DIR / "PROPS.md"
PROPS_LOG_CSV = config.DATA_DIR / "props_log.csv"

# Real-money-grade prop risk & edge parameters
W_MKT_SKATER = 0.60         # 60% PMUS midpoint / 40% Quant skater model
W_MKT_OT = 0.50             # 50% PMUS midpoint / 50% v20 p_reg_tie
W_MKT_TEAM_TOT = 0.70       # 70% PMUS midpoint / 30% v20 OT-adjusted team PMF
MIN_EV_MAKER = 0.035        # >= +3.5% $0-fee Maker EV at bid
MIN_EDGE_VS_MID = 0.020     # >= +2.0pp real disagreement vs MID
MAX_SPREAD_SKATER = 0.04
MAX_SPREAD_TT = 0.04
MAX_SPREAD_OT = 0.06
MIN_ENTRY_PX = 0.12         # Avoid <12c lottery-tick & hidden-scratch noise
MIN_PRIOR_GP = 8
MAX_TEAM_GAMES_MISSED = 1   # Skip AHL/inactive players
MIN_SKATER_MKT_MID = 0.10
MAX_SKATER_PROB_GAP = 0.12
NAIVE_UNPEN_SCALE = 5.0
PRE_TIP_LOCK_MINUTES = 2

PROP_KELLY_FRAC = 0.10
PROP_MIN_U = 0.15
PROP_MAX_U = 0.75
PROP_MAX_TICKETS = 10       # Strict top-10 daily card so heat never exceeds 2.50u
PROP_DAY_CAP_U = 2.50
PROP_READY_N = 150

_FEAT_COLS_NH = [
    "log_team_gf_mult", "log_toi_10g", "toi_trend",
    "log_pp_10g", "pp_trend", "log_sog_10g", "sh_pct_eb",
    "opp_xga", "opp_ga", "team_pp", "opp_pk",
    "is_home", "team_b2b", "opp_b2b", "pos_is_d",
]

_STR_LOG_COLS = (
    "game_id", "game_date_et", "away_team", "home_team", "market_type",
    "entity", "side", "slug", "logged_utc", "close_utc", "final_state", "result",
)
_NUM_LOG_COLS = (
    "line", "model_raw_prob", "mkt_mid", "shrunk_prob", "edge_vs_mid",
    "bid_px", "ask_px", "entry_px", "entry_mid", "max_px", "stake_u",
    "ev_maker", "ev_taker", "close_mid", "clv_prob", "actual_val", "pnl_u", "pnl_1u",
)
PROPS_LOG_COLS = [
    "game_id", "game_date_et", "away_team", "home_team", "market_type",
    "entity", "line", "side", "slug", "logged_utc",
    "model_raw_prob", "mkt_mid", "shrunk_prob", "edge_vs_mid",
    "bid_px", "ask_px", "entry_px", "entry_mid", "max_px", "stake_u",
    "ev_maker", "ev_taker", "close_mid", "close_utc", "clv_prob",
    "final_state", "actual_val", "result", "pnl_u", "pnl_1u",
]


def _parse_utc(ts_val: Any) -> Optional[datetime]:
    s = espn_client.clean_str(ts_val)
    if not s:
        return None
    try:
        dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    except Exception:
        return None


def _coerce_log_dtypes(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in PROPS_LOG_COLS:
        if c not in out.columns:
            out[c] = pd.NA
    out = out[PROPS_LOG_COLS].copy()
    for c in _STR_LOG_COLS:
        out[c] = out[c].astype(object)
    for c in _NUM_LOG_COLS:
        out[c] = pd.to_numeric(out[c], errors="coerce").astype("float64")
    return out


def _norm_name(s: Any) -> str:
    txt = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.sub(r"[^a-zA-Z\s]", " ", txt).lower().split())


def _get_json(url: str, params: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
    return exchanges._http_get_json(url, params=params, tag="")


def _fetch_live_slate_guard(today_et: str, games_df: pd.DataFrame) -> Tuple[Dict[str, str], Dict[str, datetime]]:
    """
    Build real-time game_state and commence_time_utc from live ESPN scoreboard
    (falling back to games_df) so stale CSVs never allow post-tip entries or CLV.
    """
    state_by_gid: Dict[str, str] = {}
    commence_by_gid: Dict[str, datetime] = {}

    if games_df is not None and not games_df.empty:
        for _, r in games_df.iterrows():
            gid = espn_client.clean_str(r.get("game_id"))
            if not gid:
                continue
            state_by_gid[gid] = espn_client.clean_str(r.get("game_state") or "pre").lower()
            dt_u = _parse_utc(r.get("commence_time_utc"))
            if dt_u is not None:
                commence_by_gid[gid] = dt_u

    sb = espn_client.fetch_scoreboard_date(today_et.replace("-", ""))
    if sb and isinstance(sb.get("events"), list):
        for ev in sb["events"]:
            parsed = espn_client.parse_scoreboard_event(ev)
            if not parsed or not parsed.get("game_id"):
                continue
            gid = str(parsed["game_id"])
            state_by_gid[gid] = str(parsed.get("game_state") or "pre").lower()
            dt_u = _parse_utc(parsed.get("commence_time_utc"))
            if dt_u is not None:
                commence_by_gid[gid] = dt_u

    return state_by_gid, commence_by_gid


def _is_strictly_pre_tip(
    gid: str,
    now_utc: datetime,
    state_by_gid: Dict[str, str],
    commence_by_gid: Dict[str, datetime],
) -> bool:
    if state_by_gid.get(gid, "pre") != "pre":
        return False
    c_dt = commence_by_gid.get(gid)
    if c_dt is None:
        return False
    return c_dt > (now_utc + timedelta(minutes=PRE_TIP_LOCK_MINUTES))


def _predict_skater_bundle(bundle: Dict[str, Any], X_df: pd.DataFrame, logit_naive: np.ndarray) -> np.ndarray:
    Xn = bundle["scaler"].transform(X_df[_FEAT_COLS_NH].astype(float))
    Xa = np.column_stack([Xn, logit_naive * NAIVE_UNPEN_SCALE])
    return np.clip(bundle["clf"].predict_proba(Xa)[:, 1], 0.01, 0.99)


def _prop_kelly_u(p_win: float, entry_px: float) -> float:
    if entry_px <= 0.01 or entry_px >= 0.99:
        return 0.0
    b = (1.0 - entry_px) / entry_px
    f_full = (p_win * b - (1.0 - p_win)) / b
    if f_full <= 0.0:
        return 0.0
    clamped = float(np.clip(100.0 * PROP_KELLY_FRAC * f_full, PROP_MIN_U, PROP_MAX_U))
    return float(np.clip(round(round(clamped / 0.05) * 0.05, 2), PROP_MIN_U, PROP_MAX_U))


def _fit_skater_models(feat_df: pd.DataFrame) -> Tuple[Dict[str, Dict[str, Any]], Dict[Tuple[str, str], Dict[str, Any]]]:
    if not config.PLAYER_LOGS_CSV.exists():
        return {}, {}
    pl = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str})
    pl = pl[pd.to_numeric(pl["is_goalie"], errors="coerce").fillna(0) == 0].copy()
    for c in ("toi_min", "pp_toi_min", "goals", "assists", "points", "sog"):
        pl[c] = pd.to_numeric(pl[c], errors="coerce").fillna(0.0)
    pl = pl[pl["toi_min"] > 0.5].copy()
    pl["pos_is_d"] = (pl["position"].astype(str).str.upper() == "D").astype(float)
    pl["is_home"] = (pl["home_away"].astype(str).str.lower() == "home").astype(float)
    pl["game_date_et"] = pl["game_date_et"].astype(str)
    pl["team_norm"] = pl["team"].apply(lambda x: config.normalize_team(abbr=x))
    pl["name_norm"] = pl["player_name"].apply(_norm_name)
    pl = pl.sort_values(["athlete_id", "game_date_et", "game_id"]).reset_index(drop=True)

    team_recent_dts: Dict[str, List[str]] = {}
    tg = pl[["team_norm", "game_id", "game_date_et"]].drop_duplicates(subset=["team_norm", "game_id"])
    for tm, grp in tg.groupby("team_norm"):
        team_recent_dts[str(tm)] = sorted(grp["game_date_et"].astype(str).tolist())

    g = pl.groupby("athlete_id", sort=False)
    pl["gp_prior"] = g.cumcount()
    pl["g_pri"] = np.where(pl["pos_is_d"] > 0.5, 0.08, 0.22)
    pl["a_pri"] = np.where(pl["pos_is_d"] > 0.5, 0.22, 0.30)
    pl["p_pri"] = np.where(pl["pos_is_d"] > 0.5, 0.30, 0.52)

    for col, sh, k_eb, pri_c in (("goals", "g", 16.0, "g_pri"), ("assists", "a", 12.0, "a_pri"), ("points", "p", 10.0, "p_pri")):
        scum = g[col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        eb = (k_eb * pl[pri_c] + scum) / (k_eb + pl["gp_prior"])
        ewm = g[col].transform(lambda s: s.shift(1).ewm(halflife=18.0, min_periods=1).mean()).fillna(pl[pri_c])
        we = (pl["gp_prior"] / (pl["gp_prior"] + k_eb)).clip(0.0, 0.75)
        pl[f"{sh}_rate"] = (1.0 - we) * eb + we * ewm
        pl[f"y_{sh}_1p"] = (pl[col] >= 1.0).astype(int)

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
    pl["sh_pct_eb"] = (12.0 + g["goals"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())) / (120.0 + g["sog"].transform(lambda s: s.shift(1).fillna(0.0).cumsum()))

    snaps: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for aid, grp in pl.groupby("athlete_id", sort=False):
        gp = len(grp)
        if gp < MIN_PRIOR_GP:
            continue
        last = grp.iloc[-1]
        team = str(last["team_norm"])
        if not team:
            continue
        last_dt = str(last["game_date_et"])
        if sum(1 for d in team_recent_dts.get(team, []) if d > last_dt) > MAX_TEAM_GAMES_MISSED:
            continue
        pos_d = float(last["pos_is_d"])
        t10, t3, tszn = float(grp["toi_min"].tail(10).mean()), float(grp["toi_min"].tail(3).mean()), float(grp["toi_min"].mean())
        p10, p3, pszn = float(grp["pp_toi_min"].tail(10).mean()), float(grp["pp_toi_min"].tail(3).mean()), float(grp["pp_toi_min"].mean())
        rates: Dict[str, float] = {}
        for col, sh, k_eb, pri_v in (("goals", "g", 16.0, 0.08 if pos_d > 0.5 else 0.22), ("assists", "a", 12.0, 0.22 if pos_d > 0.5 else 0.30), ("points", "p", 10.0, 0.30 if pos_d > 0.5 else 0.52)):
            eb = (k_eb * pri_v + float(grp[col].sum())) / (k_eb + gp)
            ewm = float(grp[col].ewm(halflife=18.0, min_periods=1).mean().iloc[-1])
            we = min(gp / (gp + k_eb), 0.75)
            rates[sh] = (1.0 - we) * eb + we * ewm
        snaps[(team, str(last["name_norm"]))] = {
            "athlete_id": str(aid), "player_name": str(last["player_name"]), "team": team,
            "pos_is_d": pos_d, "gp": gp, "g_rate": rates["g"], "a_rate": rates["a"], "p_rate": rates["p"],
            "toi_10g": t10, "toi_trend": float(np.clip(t3 - tszn, -8.0, 8.0)),
            "pp_10g": p10, "pp_trend": float(np.clip(p3 - pszn, -4.0, 4.0)),
            "sog_10g": float(grp["sog"].tail(10).mean()),
            "sh_pct_eb": (12.0 + float(grp["goals"].sum())) / (120.0 + float(grp["sog"].sum())),
        }

    ctx_cols = [
        "game_id", "h_att_sos_xgf_side", "h_def_sos_xga_side", "h_att_pp_pct_side", "h_def_pk_pct_side",
        "h_att_is_b2b", "h_def_is_b2b", "h_def_sos_ga_side",
        "a_att_sos_xgf_side", "a_def_sos_xga_side", "a_att_pp_pct_side", "a_def_pk_pct_side",
        "a_att_is_b2b", "a_def_is_b2b", "a_def_sos_ga_side",
    ]
    ctx = feat_df[[c for c in ctx_cols if c in feat_df.columns]].drop_duplicates("game_id", keep="last")
    tr = pl[pl["gp_prior"] >= MIN_PRIOR_GP].merge(ctx, on="game_id", how="inner")
    is_h = tr["is_home"] > 0.5
    tr["team_xgf"] = np.where(is_h, tr["h_att_sos_xgf_side"], tr["a_att_sos_xgf_side"])
    tr["opp_xga"] = np.where(is_h, tr["h_def_sos_xga_side"], tr["a_def_sos_xga_side"])
    tr["opp_ga"] = np.where(is_h, tr["h_def_sos_ga_side"], tr["a_def_sos_ga_side"])
    tr["team_pp"] = np.where(is_h, tr["h_att_pp_pct_side"], tr["a_att_pp_pct_side"])
    tr["opp_pk"] = np.where(is_h, tr["h_def_pk_pct_side"], tr["a_def_pk_pct_side"])
    tr["team_b2b"] = np.where(is_h, tr["h_att_is_b2b"], tr["a_att_is_b2b"])
    tr["opp_b2b"] = np.where(is_h, tr["h_def_is_b2b"], tr["a_def_is_b2b"])
    gf_est = (0.5 * (tr["team_xgf"] + tr["opp_xga"]) + np.where(is_h, 0.08, -0.08) - 0.12 * tr["team_b2b"] + 0.08 * tr["opp_b2b"]).clip(1.6, 4.6)
    tr["log_team_gf_mult"] = np.log((gf_est / 3.00).clip(0.60, 1.45))
    tr["log_toi_10g"] = np.log(np.clip(tr["toi_10g"], 1.0, 35.0))
    tr["log_pp_10g"] = np.log(np.clip(tr["pp_10g"] + 0.5, 0.5, 12.0))
    tr["log_sog_10g"] = np.log(np.clip(tr["sog_10g"] + 0.5, 0.5, 10.0))

    scaler = StandardScaler()
    Xn = scaler.fit_transform(tr[_FEAT_COLS_NH].astype(float))
    models_out: Dict[str, Dict[str, Any]] = {}
    for sh, c_val in (("p", 0.05), ("a", 0.05), ("g", 0.03)):
        z_nv = logit(np.clip(1.0 - np.exp(-np.clip(tr[f"{sh}_rate"].to_numpy(dtype=float), 0.01, 3.5)), 0.01, 0.99))
        clf = LogisticRegression(C=c_val, max_iter=500)
        clf.fit(np.column_stack([Xn, z_nv * NAIVE_UNPEN_SCALE]), tr[f"y_{sh}_1p"].to_numpy(dtype=int))
        models_out[sh] = {"scaler": scaler, "clf": clf}
    return models_out, snaps


def _marginal_team_pmfs(lh: float, la: float, tau: float, eps: float) -> Tuple[np.ndarray, np.ndarray, float]:
    k = np.arange(0, 11)
    ph = poisson.pmf(k, lh); ph /= ph.sum()
    pa = poisson.pmf(k, la); pa /= pa.sum()
    g = np.outer(ph, pa)
    margin = k[:, None] - k[None, :]
    p_reg_h = float(g[margin >= 2].sum() + (1.0 - tau) * g[margin == 1].sum())
    p_reg_a = float(g[margin <= -2].sum() + (1.0 - tau) * g[margin == -1].sum())
    ot_h = float(np.clip(0.50 + config.OT_SKILL_TILT * (p_reg_h - p_reg_a), 0.38, 0.62))
    ot_a = 1.0 - ot_h
    p_tie = float(g[margin == 0].sum() + tau * (g[margin == 1].sum() + g[margin == -1].sum()))

    pmf_h, pmf_a = np.zeros(16, dtype=float), np.zeros(16, dtype=float)
    for i in range(11):
        for j in range(11):
            pij = float(g[i, j])
            if i == j:
                pmf_h[i + 1] += ot_h * pij; pmf_a[j] += ot_h * pij
                pmf_h[i] += ot_a * pij; pmf_a[j + 1] += ot_a * pij
            elif i - j == 1:
                pmf_h[i] += (1.0 - eps - tau) * pij; pmf_a[j] += (1.0 - eps - tau) * pij
                pmf_h[i + 1] += eps * pij; pmf_a[j] += eps * pij
                pmf_h[i + 1] += ot_h * tau * pij; pmf_a[j + 1] += ot_h * tau * pij
                pmf_h[i] += ot_a * tau * pij; pmf_a[j + 2] += ot_a * tau * pij
            elif j - i == 1:
                pmf_h[i] += (1.0 - eps - tau) * pij; pmf_a[j] += (1.0 - eps - tau) * pij
                pmf_h[i] += eps * pij; pmf_a[j + 1] += eps * pij
                pmf_h[i + 1] += ot_h * tau * pij; pmf_a[j + 1] += ot_h * tau * pij
                pmf_h[i + 2] += ot_a * tau * pij; pmf_a[j] += ot_a * tau * pij
            else:
                pmf_h[i] += pij; pmf_a[j] += pij
    pmf_h /= max(float(pmf_h.sum()), 1e-12)
    pmf_a /= max(float(pmf_a.sum()), 1e-12)
    return pmf_h, pmf_a, p_tie


def _pmus_fetch_prop_bbo(slug: str) -> Optional[Dict[str, float]]:
    time.sleep(0.05)
    d = _get_json(f"{config.PMUS_API_BASE}/v1/markets/{slug}/bbo")
    if not d:
        return None
    md = d.get("marketData") if isinstance(d.get("marketData"), dict) else d
    return exchanges._normalize_book_pair(exchanges._valid_px(md.get("bestBid")), exchanges._valid_px(md.get("bestAsk")), None, None)


def _match_player_snap(q: str, away: str, home: str, snaps: Dict[Tuple[str, str], Dict[str, Any]], out_names: set) -> Optional[Dict[str, Any]]:
    m = re.match(r"^will\s+(.+?)\s+record\s+at\s+least\s+1\s+(?:point|points|assist|assists|goal|goals)", q.strip().lower())
    if not m:
        return None
    p_norm = _norm_name(m.group(1))
    if not p_norm or p_norm in out_names:
        return None
    for t in (away, home):
        if (t, p_norm) in snaps:
            return snaps[(t, p_norm)]
    return None


def _bayes_shrink(p_mod: float, p_mkt: float, w_mkt: float) -> float:
    return float(np.clip(expit((1.0 - w_mkt) * logit(np.clip(p_mod, 0.005, 0.995)) + w_mkt * logit(np.clip(p_mkt, 0.005, 0.995))), 0.01, 0.99))


def _load_props_log(commence_by_gid: Dict[str, datetime]) -> Tuple[pd.DataFrame, int]:
    if not PROPS_LOG_CSV.exists():
        return _coerce_log_dtypes(pd.DataFrame(columns=PROPS_LOG_COLS)), 0
    try:
        df = _coerce_log_dtypes(pd.read_csv(PROPS_LOG_CSV, dtype={c: str for c in _STR_LOG_COLS}))
        e_px = pd.to_numeric(df["entry_px"], errors="coerce")
        ed_m = pd.to_numeric(df["edge_vs_mid"], errors="coerce")
        valid_row = e_px.notna() & (e_px >= MIN_ENTRY_PX) & ed_m.notna() & (ed_m >= MIN_EDGE_VS_MID)
        df = df[valid_row].reset_index(drop=True)

        # Retroactively purge any post-tip entries (logged_utc >= commence_time_utc)
        keep_mask: List[bool] = []
        purged = 0
        for _, r in df.iterrows():
            gid = espn_client.clean_str(r.get("game_id"))
            c_dt = commence_by_gid.get(gid)
            l_dt = _parse_utc(r.get("logged_utc"))
            if c_dt is not None and l_dt is not None and l_dt >= c_dt:
                keep_mask.append(False)
                purged += 1
            else:
                keep_mask.append(True)
        return df[keep_mask].reset_index(drop=True), purged
    except Exception:
        return _coerce_log_dtypes(pd.DataFrame(columns=PROPS_LOG_COLS)), 0


def _grade_props_log(
    log_df: pd.DataFrame, games_df: pd.DataFrame, commence_by_gid: Dict[str, datetime]
) -> pd.DataFrame:
    if log_df.empty:
        return _coerce_log_dtypes(log_df)
    out = _coerce_log_dtypes(log_df)
    g_idx = {espn_client.clean_str(r["game_id"]): r.to_dict() for _, r in games_df.iterrows()}
    p_idx: Dict[Tuple[str, str], Dict[str, float]] = {}
    if config.PLAYER_LOGS_CSV.exists():
        pl = pd.read_csv(config.PLAYER_LOGS_CSV, dtype={"game_id": str})
        for _, r in pl[pd.to_numeric(pl["is_goalie"], errors="coerce").fillna(0) == 0].iterrows():
            p_idx[(str(r["game_id"]), _norm_name(r["player_name"]))] = {
                "p": float(espn_client.safe_float(r.get("points")) or 0.0),
                "a": float(espn_client.safe_float(r.get("assists")) or 0.0),
                "g": float(espn_client.safe_float(r.get("goals")) or 0.0),
            }

    for idx, r in out.iterrows():
        gid = espn_client.clean_str(r.get("game_id"))
        gr = g_idx.get(gid)
        if not gr or str(gr.get("game_state") or "").lower() != "post":
            continue
        hs, as_ = espn_client.safe_int(gr.get("home_score")), espn_client.safe_int(gr.get("away_score"))
        if hs is None or as_ is None:
            continue
        out.at[idx, "final_state"] = "post"
        mt, side, ent = str(r.get("market_type") or ""), str(r.get("side") or "YES").upper(), str(r.get("entity") or "")
        ln = espn_client.safe_float(r.get("line")) or 0.5
        act_v: Optional[float] = None
        hit: Optional[bool] = None
        if mt == "OT":
            is_ot = float(espn_client.safe_int(gr.get("is_ot_so")) or 0)
            act_v, hit = is_ot, ((is_ot >= 1.0) if side == "YES" else (is_ot < 1.0))
        elif mt == "TT":
            team_g = float(hs if ent == str(gr.get("home_team")) else as_)
            act_v, hit = team_g, ((team_g > ln) if side == "YES" else (team_g < ln))
        elif mt in ("PTS", "AST", "GOAL"):
            st = p_idx.get((gid, _norm_name(ent)))
            if st is None:
                out.at[idx, "result"] = "VOID"
                continue
            k_c = "p" if mt == "PTS" else ("a" if mt == "AST" else "g")
            act_v, hit = st[k_c], ((st[k_c] >= 1.0) if side == "YES" else (st[k_c] < 1.0))
        if hit is None:
            continue
        e_px = espn_client.safe_float(r.get("entry_px")) or 0.5
        st_u = espn_client.safe_float(r.get("stake_u")) or PROP_MIN_U
        pnl_1 = ((1.0 - e_px) / e_px) if hit else -1.0
        out.at[idx, "actual_val"] = float(act_v) if act_v is not None else np.nan
        out.at[idx, "result"] = "W" if hit else "L"
        out.at[idx, "pnl_1u"] = round(float(pnl_1), 4)
        out.at[idx, "pnl_u"] = round(float(st_u * pnl_1), 4)

        # Strictly require logged_utc <= close_utc < commence_time_utc (blocks polluted live CLV)
        e_mid = espn_client.safe_float(r.get("entry_mid"))
        c_mid = espn_client.safe_float(r.get("close_mid"))
        c_dt = commence_by_gid.get(gid)
        l_dt = _parse_utc(r.get("logged_utc"))
        cl_dt = _parse_utc(r.get("close_utc"))
        if (
            e_mid is not None
            and c_mid is not None
            and c_dt is not None
            and l_dt is not None
            and cl_dt is not None
            and l_dt <= cl_dt < c_dt
        ):
            out.at[idx, "clv_prob"] = round(float((c_mid - e_mid) if side == "YES" else (e_mid - c_mid)), 4)
        else:
            out.at[idx, "clv_prob"] = np.nan
    return out


def _apply_prop_heat_cap(picks: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not picks:
        return picks
    tot = sum(p["stake_u"] for p in picks)
    if tot <= PROP_DAY_CAP_U + 1e-6:
        return picks
    sc = PROP_DAY_CAP_U / tot
    out = []
    for p in picks:
        pc = dict(p)
        pc["stake_u"] = round(max(0.10, round((p["stake_u"] * sc) / 0.05) * 0.05), 2)
        out.append(pc)
    return out


def main() -> None:
    config.ensure_directories()
    now_utc_dt = datetime.now(timezone.utc)
    now_ct = now_utc_dt.astimezone(CT_ZONE).strftime("%b %d, %Y · %I:%M %p CT").replace(" 0", " ")
    now_utc = now_utc_dt.isoformat()
    today_et = now_utc_dt.astimezone(ET_ZONE).strftime("%Y-%m-%d")

    games_df = pd.read_csv(config.GAMES_CSV, dtype={"game_id": str})
    state_by_gid, commence_by_gid = _fetch_live_slate_guard(today_et, games_df)

    mp_df = features._load_moneypuck_games()
    feat_df = features.build_feature_table(games_df, mp_df=mp_df)
    sk_models, snaps = _fit_skater_models(feat_df)

    slate = feat_df[feat_df["game_date_et"].astype(str) == today_et].copy()
    if not slate.empty:
        pre_mask = slate["game_id"].astype(str).apply(
            lambda gid: _is_strictly_pre_tip(gid, now_utc_dt, state_by_gid, commence_by_gid)
        )
        slate = slate[pre_mask].copy()

    inj_report = injuries.compute_team_injury_report(today_et) if not slate.empty else {}
    out_names = {_norm_name(it["player_name"]) for rep in inj_report.values() for it in rep.get("items", []) if it.get("is_out")}

    proj_map: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if not slate.empty:
        goal_b, _, _, model_ml = model.load_models()
        cal = project.load_calibration_params()
        b2b_eff = model.extract_b2b_def_effect(goal_b, fallback=goalies.AVG_B2B_BACKUP_PENALTY)
        g_map = goalies.resolve_slate_goalies(slate, today_et, inj_report, use_dailyfaceoff=True, model_b2b_def_effect=b2b_eff)
        Xh = features.get_side_feature_matrix(slate, "home")[model.SIDE_TRAIN_COLS].copy()
        Xa = features.get_side_feature_matrix(slate, "away")[model.SIDE_TRAIN_COLS].copy()
        Xhu, Xau = Xh.copy(), Xa.copy(); Xhu["is_home"], Xau["is_home"] = 1.0, 0.0
        rlh, rla = model.predict_goal_model(goal_b, Xhu), model.predict_goal_model(goal_b, Xau)
        plog = model_ml.predict_proba((Xh - Xa)[model.ML_DIFF_COLS].astype(float))[:, 1]
        tau, eps = cal["tau_tie_pull"], cal["eps_empty_net"]
        for i, (_, r) in enumerate(slate.iterrows()):
            h, a = str(r["home_team"]), str(r["away_team"])
            hi, ai = inj_report.get(h, {}), inj_report.get(a, {})
            hg, ag = g_map.get(h, {}), g_map.get(a, {})
            lsum = float(rlh[i]) + float(rla[i])
            cd = cal["margin_intercept"] + cal["margin_slope"] * (float(rlh[i]) - float(rla[i]))
            ch = float(np.clip(0.5 * (lsum + cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            ca = float(np.clip(0.5 * (lsum - cd), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            lhi = float(np.clip(ch - float(hi.get("off_loss", 0)) + float(ai.get("def_loss", 0)) + float(ag.get("goalie_ga_adj", 0)), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            lai = float(np.clip(ca - float(ai.get("off_loss", 0)) + float(hi.get("def_loss", 0)) + float(hg.get("goalie_ga_adj", 0)), config.MIN_EXPECTED_GOALS, config.MAX_EXPECTED_GOALS))
            bg = project.build_poisson_grid(ch, ca, tau_tie=tau, eps_en=eps)
            ag_p = project.build_poisson_grid(lhi, lai, tau_tie=tau, eps_en=eps)
            rb = float(np.clip(cal["w_logit_ml"] * float(plog[i]) + (1.0 - cal["w_logit_ml"]) * bg["home_win_prob"], 0.01, 0.99))
            tp = float(np.clip(expit(cal["temp_a"] + cal["temp_b"] * logit(rb)), 0.02, 0.98))
            bml = float(np.clip(expit(logit(tp) + float(logit(np.clip(ag_p["home_win_prob"], 0.02, 0.98)) - logit(np.clip(bg["home_win_prob"], 0.02, 0.98)))), 0.02, 0.98))
            lh, la, _ = project._solve_coherent_lambdas(lhi, lai, bml, tau=tau, eps=eps)
            pmf_h, pmf_a, p_tie = _marginal_team_pmfs(lh, la, tau, eps)
            proj_map[(a, h)] = {"gid": str(r["game_id"]), "tip": str(r.get("commence_time_ct") or ""), "lh": lh, "la": la, "pmf_h": pmf_h, "pmf_a": pmf_a, "p_tie": p_tie, "row": r}

    raw_picks: List[Dict[str, Any]] = []
    bbo_map: Dict[str, Dict[str, float]] = {}
    filtered_scratches = filtered_spread_illusions = 0
    if proj_map:
        listing = _get_json(f"{config.PMUS_API_BASE}/v2/leagues/nhl/events", params={"limit": 100, "active": "true", "closed": "false"})
        evs = (listing or {}).get("events") or (listing or {}).get("data") or []
        cands: List[Dict[str, Any]] = []
        for ev in evs:
            if not isinstance(ev, dict):
                continue
            d_et, a, h, ev_sl = exchanges._pmus_parse_event_key(ev)
            pm = proj_map.get((a, h)) or proj_map.get((h, a))
            if d_et != today_et or not pm or not ev_sl:
                continue
            if (h, a) in proj_map:
                a, h = h, a
            time.sleep(0.05)
            ed = _get_json(f"{config.PMUS_API_BASE}/v1/events/slug/{ev_sl}", params={"groups": "true"})
            if not ed:
                continue
            for mk in exchanges._pmus_collect_markets(ed):
                if mk.get("closed") is True or mk.get("active") is False:
                    continue
                smt = str(mk.get("sportsMarketType") or mk.get("sportsMarketTypeV2") or "").lower()
                sl = str(mk.get("slug") or "")
                q = str(mk.get("question") or mk.get("title") or "").strip()
                if not sl:
                    continue
                ln = espn_client.safe_float(mk.get("line"))
                if smt == "hockey_game_overtime":
                    cands.append({"mt": "OT", "a": a, "h": h, "ent": f"{a}@{h}", "ln": 0.5, "sl": sl, "p_raw": pm["p_tie"], "w_mkt": W_MKT_OT, "max_sp": MAX_SPREAD_OT, "t_coef": exchanges._pmus_fee_coef(mk)})
                elif smt == "hockey_team_total_goals" and ln in (1.5, 2.5, 3.5):
                    tm = exchanges._match_team_from_text(q, a, h)
                    if tm not in (a, h):
                        continue
                    pmf_t = pm["pmf_h"] if tm == h else pm["pmf_a"]
                    cands.append({"mt": "TT", "a": a, "h": h, "ent": tm, "ln": ln, "sl": sl, "p_raw": float(pmf_t[np.arange(16) > ln].sum()), "w_mkt": W_MKT_TEAM_TOT, "max_sp": MAX_SPREAD_TT, "t_coef": exchanges._pmus_fee_coef(mk)})
                elif smt in ("hockey_player_points", "hockey_player_assists", "hockey_player_goals") and (ln is None or abs(ln - 0.5) < 1e-4 or abs(ln - 1.0) < 1e-4) and ("gte1" in sl.lower() or "at least 1 " in q.lower()):
                    sn = _match_player_snap(q, a, h, snaps, out_names)
                    if not sn:
                        continue
                    sh = "p" if "points" in smt else ("a" if "assists" in smt else "g")
                    mt = "PTS" if sh == "p" else ("AST" if sh == "a" else "GOAL")
                    is_h = 1.0 if sn["team"] == h else 0.0
                    rr = pm["row"]
                    team_lam = pm["lh"] if is_h else pm["la"]
                    x_row = pd.DataFrame([{
                        "log_team_gf_mult": float(np.log(np.clip(team_lam / 3.00, 0.60, 1.45))),
                        "log_toi_10g": float(np.log(np.clip(sn["toi_10g"], 1.0, 35.0))),
                        "toi_trend": sn["toi_trend"],
                        "log_pp_10g": float(np.log(np.clip(sn["pp_10g"] + 0.5, 0.5, 12.0))),
                        "pp_trend": sn["pp_trend"],
                        "log_sog_10g": float(np.log(np.clip(sn["sog_10g"] + 0.5, 0.5, 10.0))),
                        "sh_pct_eb": sn["sh_pct_eb"],
                        "opp_xga": float(rr.get("h_def_sos_xga_side" if is_h else "a_def_sos_xga_side", 3.0)),
                        "opp_ga": float(rr.get("h_def_sos_ga_side" if is_h else "a_def_sos_ga_side", 3.0)),
                        "team_pp": float(rr.get("h_att_pp_pct_side" if is_h else "a_att_pp_pct_side", 0.21)),
                        "opp_pk": float(rr.get("h_def_pk_pct_side" if is_h else "a_def_pk_pct_side", 0.79)),
                        "is_home": is_h,
                        "team_b2b": float(rr.get("h_att_is_b2b" if is_h else "a_att_is_b2b", 0.0)),
                        "opp_b2b": float(rr.get("h_def_is_b2b" if is_h else "a_def_is_b2b", 0.0)),
                        "pos_is_d": sn["pos_is_d"],
                    }])
                    z_nv = np.array([float(logit(np.clip(1.0 - np.exp(-sn[f"{sh}_rate"]), 0.01, 0.99)))])
                    cands.append({"mt": mt, "a": a, "h": h, "ent": sn["player_name"], "ln": 0.5, "sl": sl, "p_raw": float(_predict_skater_bundle(sk_models[sh], x_row, z_nv)[0]), "w_mkt": W_MKT_SKATER, "max_sp": MAX_SPREAD_SKATER, "t_coef": exchanges._pmus_fee_coef(mk)})

        with ThreadPoolExecutor(max_workers=4) as ex:
            futs = {ex.submit(_pmus_fetch_prop_bbo, c["sl"]): c["sl"] for c in cands}
            for fut in as_completed(futs):
                try:
                    res = fut.result()
                    if res:
                        bbo_map[futs[fut]] = res
                except Exception:
                    continue

        for c in cands:
            bk = bbo_map.get(c["sl"])
            if not bk or bk["spread"] > c["max_sp"]:
                continue
            if c["mt"] in ("PTS", "AST", "GOAL"):
                if not (MIN_SKATER_MKT_MID <= bk["yes_mid"] <= (1.0 - MIN_SKATER_MKT_MID)) or abs(c["p_raw"] - bk["yes_mid"]) > MAX_SKATER_PROB_GAP:
                    filtered_scratches += 1
                    continue

            p_shr = _bayes_shrink(c["p_raw"], bk["yes_mid"], c["w_mkt"])
            best: Optional[Dict[str, Any]] = None
            for side, p_w, bid_s, ask_s, side_mid in (
                ("YES", p_shr, bk["yes_bid"], bk["yes_ask"], bk["yes_mid"]),
                ("NO", 1.0 - p_shr, bk["no_bid"], bk["no_ask"], 1.0 - bk["yes_mid"]),
            ):
                mk_px = exchanges.maker_limit_price(bid_s, ask_s)
                if mk_px < MIN_ENTRY_PX:
                    continue
                edge_vs_mid = p_w - side_mid
                ev_mk, _, _ = exchanges.calc_ev_for_price(p_w, mk_px, 0.0)
                ev_tk, _, _ = exchanges.calc_ev_for_price(p_w, ask_s, c["t_coef"])
                if edge_vs_mid < MIN_EDGE_VS_MID:
                    if ev_mk >= MIN_EV_MAKER:
                        filtered_spread_illusions += 1
                    continue
                if ev_mk >= MIN_EV_MAKER:
                    if best is None or edge_vs_mid > best["edge_vs_mid"] or (abs(edge_vs_mid - best["edge_vs_mid"]) <= 1e-4 and ev_mk > best["ev_mk"]):
                        best = {
                            "game_id": proj_map[(c["a"], c["h"])]["gid"], "game_date_et": today_et,
                            "tip": proj_map[(c["a"], c["h"])]["tip"], "away_team": c["a"], "home_team": c["h"],
                            "market_type": c["mt"], "entity": c["ent"], "line": c["ln"], "side": side, "slug": c["sl"],
                            "model_raw_prob": round(c["p_raw"], 4), "mkt_mid": bk["yes_mid"], "shrunk_prob": round(p_shr, 4),
                            "edge_vs_mid": round(edge_vs_mid, 4), "bid_px": bid_s, "ask_px": ask_s,
                            "entry_px": mk_px, "entry_mid": bk["yes_mid"],
                            "max_px": exchanges.solve_max_buy_price(p_w, 0.0, MIN_EV_MAKER),
                            "stake_u": _prop_kelly_u(p_w, mk_px), "ev_mk": ev_mk, "ev_tk": ev_tk,
                        }
            if best:
                raw_picks.append(best)

    raw_picks.sort(key=lambda x: (x["edge_vs_mid"], x["ev_mk"]), reverse=True)
    seen_ent = set()
    deduped: List[Dict[str, Any]] = []
    for pk in raw_picks:
        ekey = (pk["game_id"], pk["market_type"] if pk["market_type"] in ("OT", "TT") else "SKATER", pk["entity"], pk["line"] if pk["market_type"] == "TT" else 0.0)
        if ekey in seen_ent:
            continue
        seen_ent.add(ekey)
        deduped.append(pk)
    picks = _apply_prop_heat_cap(deduped[:PROP_MAX_TICKETS])

    log_df, purged_post_tip = _load_props_log(commence_by_gid)
    log_map = {(espn_client.clean_str(r["game_id"]), str(r["slug"]), str(r["side"])): r.to_dict() for _, r in log_df.iterrows()}

    # Refresh close_mid ONLY for strictly pre-tip games using fresh wall-clock guard
    now_refresh_dt = datetime.now(timezone.utc)
    now_refresh_iso = now_refresh_dt.isoformat()
    for key, row_d in list(log_map.items()):
        gid = espn_client.clean_str(row_d.get("game_id"))
        if str(row_d.get("final_state") or "pre").lower() == "pre" and _is_strictly_pre_tip(gid, now_refresh_dt, state_by_gid, commence_by_gid):
            bk = bbo_map.get(str(row_d.get("slug") or ""))
            if bk:
                row_d["close_mid"] = bk["yes_mid"]
                row_d["close_utc"] = now_refresh_iso

    for pk in picks:
        key = (pk["game_id"], pk["slug"], pk["side"])
        prev = log_map.get(key)
        row_d = {col: pd.NA for col in PROPS_LOG_COLS}
        if prev:
            row_d.update(prev)
        row_d.update({
            "game_id": pk["game_id"], "game_date_et": today_et, "away_team": pk["away_team"], "home_team": pk["home_team"],
            "market_type": pk["market_type"], "entity": pk["entity"], "line": pk["line"], "side": pk["side"], "slug": pk["slug"],
            "logged_utc": prev["logged_utc"] if (prev and espn_client.clean_str(prev.get("logged_utc"))) else now_utc,
            "model_raw_prob": pk["model_raw_prob"], "mkt_mid": pk["mkt_mid"], "shrunk_prob": pk["shrunk_prob"],
            "edge_vs_mid": pk["edge_vs_mid"], "bid_px": pk["bid_px"], "ask_px": pk["ask_px"],
            "entry_px": prev["entry_px"] if (prev and espn_client.safe_float(prev.get("entry_px")) is not None) else pk["entry_px"],
            "entry_mid": prev["entry_mid"] if (prev and espn_client.safe_float(prev.get("entry_mid")) is not None) else pk["entry_mid"],
            "max_px": pk["max_px"], "stake_u": pk["stake_u"], "ev_maker": round(pk["ev_mk"], 4), "ev_taker": round(pk["ev_tk"], 4),
            "close_mid": pk["mkt_mid"], "close_utc": now_refresh_iso, "final_state": "pre",
        })
        log_map[key] = row_d

    out_log = _coerce_log_dtypes(pd.DataFrame(list(log_map.values())) if log_map else pd.DataFrame(columns=PROPS_LOG_COLS))
    out_log = _grade_props_log(out_log, games_df, commence_by_gid)
    if not out_log.empty:
        out_log = out_log.sort_values(["game_date_et", "market_type", "entity"]).reset_index(drop=True)
    out_log.to_csv(PROPS_LOG_CSV, index=False)

    gr = out_log[out_log["result"].isin(["W", "L"])] if not out_log.empty else pd.DataFrame()
    pw = int((gr["result"] == "W").sum()) if not gr.empty else 0
    pl_n = int((gr["result"] == "L").sum()) if not gr.empty else 0
    ppnl_u = float(pd.to_numeric(gr["pnl_u"], errors="coerce").fillna(0).sum()) if not gr.empty else 0.0
    clvs = pd.to_numeric(gr["clv_prob"], errors="coerce").dropna() if not gr.empty else pd.Series(dtype=float)
    clv_s = f"`{len(clvs)}` · Avg **`{clvs.mean()*100:+.2f}pp`** · Beat **`{(clvs>0).mean()*100:.0f}%`**" if not clvs.empty else "Arming (strict pre-tip `close_utc` verified)"
    tot_u = sum(p["stake_u"] for p in picks)
    g_ic = "🟢" if len(gr) >= PROP_READY_N and not clvs.empty and float(clvs.mean()) > 0.0 else "🟡"

    lines = [
        "# 🎯 NHL Props Desk (Polymarket US · `$0` Maker Fee)",
        "",
        f"**Last Sync:** {now_ct} | **Mode:** `PAPER TRACK` *(separate from `v20`)* | **Gate:** {g_ic} `{len(gr)} / {PROP_READY_N}` graded props",
        f"**Paper P&L:** **`{pw}W–{pl_n}L`** (`{ppnl_u:+.2f}u` · `0.10×` Kelly, `{tot_u:.2f}u / {PROP_DAY_CAP_U:.2f}u` heat) · **CLV:** {clv_s}",
        f"**Shields:** `Edge vs Mid ≥ +{MIN_EDGE_VS_MID*100:.1f}pp` · `Sp ≤ 4¢` (`OT ≤ 6¢`) · `Px ≥ 12¢` · `Top {PROP_MAX_TICKETS}` · *(Dropped: `{filtered_scratches}` scratch, `{filtered_spread_illusions}` spread-only)*",
        "",
        "---",
        "",
        "### Top 10 Actionable Limit Tickets (`$0`-Fee Maker · Chosen-Side Bid/Mid/Ask)",
        "",
    ]
    if not picks:
        lines.append("No open tight-spread props right now — waiting for tomorrow's slate.")
    else:
        lines.extend(["| Type | Pick (`Game`) | Bid/Mid/Ask | Edge vs Mid | Maker EV (Taker) | Size (`Max`) |", "| :---: | :--- | :---: | :---: | :---: | :---: |"])
        for pk in picks:
            ln_s = f" >{pk['line']:g}" if pk["market_type"] == "TT" else (" 1+" if pk["market_type"] in ("PTS", "AST", "GOAL") else "")
            b_c = int(round(pk["bid_px"] * 100))
            m_c = int(round((pk["mkt_mid"] if pk["side"] == "YES" else (1.0 - pk["mkt_mid"])) * 100))
            a_c = int(round(pk["ask_px"] * 100))
            mx_c = f"{int(round(pk['max_px']*100))}¢" if pk["max_px"] is not None else "—"
            warn = " ⚠️" if pk["ev_mk"] >= 0.15 else ""
            lines.append(
                f"| `{pk['market_type']}` | **{pk['side']} {pk['entity']}{ln_s}**{warn}<br>*{pk['away_team']}@{pk['home_team']} ({pk['tip']})* | `{b_c}/{m_c}/{a_c}¢` | **`+{pk['edge_vs_mid']*100:.1f}pp`** | **`{pk['ev_mk']*100:+.1f}%`** (`{pk['ev_tk']*100:+.1f}%`) | `{pk['stake_u']:.2f}u` (`≤{mx_c}`) |"
            )
        lines.append("")
        lines.append("*(Before ever risking real money on `OT`, confirm inside PMUS app rules that tied-after-60-min incl. shootout resolves **YES**.)*")

    if not gr.empty:
        lines.extend(["", "---", "", "### Paper Record by Prop Type", "", "| Type | W–L | Net (u) | Avg CLV |", "| :---: | :---: | :---: | :---: |"])
        for mt, mg in gr.groupby("market_type"):
            mw, ml = int((mg["result"] == "W").sum()), int((mg["result"] == "L").sum())
            mp = float(pd.to_numeric(mg["pnl_u"], errors="coerce").fillna(0).sum())
            mc = pd.to_numeric(mg["clv_prob"], errors="coerce").dropna()
            mcs = f"{mc.mean()*100:+.2f}pp" if not mc.empty else "—"
            lines.append(f"| `{mt}` | {mw}-{ml} | `{mp:+.2f}u` | `{mcs}` |")

        lines.extend(["", "### Recent Graded Props (Last 12)", "", "| Date | Type | Pick | Entry | Res | Net | CLV |", "| :---: | :---: | :--- | :---: | :---: | :---: | :---: |"])
        rec_gr = gr.sort_values(["game_date_et", "market_type", "entity"], ascending=[False, True, True]).head(12)
        for _, rr in rec_gr.iterrows():
            ds = str(rr["game_date_et"])[5:]
            epx = espn_client.safe_float(rr.get("entry_px"))
            epx_s = f"{int(round(epx * 100))}¢" if epx is not None else "—"
            pv = float(espn_client.safe_float(rr.get("pnl_u")) or 0.0)
            cv = espn_client.safe_float(rr.get("clv_prob"))
            cv_s = f"{cv * 100:+.1f}pp" if cv is not None else "—"
            lines.append(f"| {ds} | `{rr['market_type']}` | {rr['side']} {rr['entity']} | {epx_s} | {rr['result']} | `{pv:+.2f}u` | `{cv_s}` |")

    PROPS_MD.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[props_desk] Saved {len(picks)} signals to {PROPS_MD} ({len(out_log)} total paper rows; purged {purged_post_tip} post-tip; dropped {filtered_scratches} scratch, {filtered_spread_illusions} spread-only).")


if __name__ == "__main__":
    main()
