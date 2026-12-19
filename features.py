from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

import config

ET_ZONE = ZoneInfo(config.TZ_ET)

# League baseline priors for Empirical Bayes early-season shrinkage
PRIOR_GF = 3.00
PRIOR_GA = 3.00
PRIOR_XGF = 3.00
PRIOR_XGA = 3.00
PRIOR_HD_XGF = 1.02
PRIOR_HD_XGA = 1.02
PRIOR_SOG = 29.50
PRIOR_XG_PCT = 0.500
PRIOR_CORSI = 0.500
PRIOR_SH_PCT = 0.100
PRIOR_SV_PCT = 0.902
PRIOR_PP_PCT = 0.210
PRIOR_PK_PCT = 0.790
PRIOR_PPO = 3.00
PRIOR_PIM = 8.00

SEASON_SHRINK_GAMES = 4.0
SPECIAL_TEAMS_PRIOR_OPPS = 14.0
PRIOR_SEASON_CARRY_WEIGHT = 0.25
GOALIE_SV_PRIOR_SHOTS = 1200.0
GOALIE_EWMA_HALFLIFE_STARTS = 25.0

SIDE_FEATURE_COLS = [
    "att_sos_xgf_side",
    "att_sos_gf_side",
    "att_xg_pct_5v5_side",
    "att_corsi_5v5_side",
    "att_sh_pct_10g",
    "att_pp_pct_side",
    "att_ppo_f_side",
    "def_sos_xga_side",
    "def_sos_ga_side",
    "def_xg_pct_5v5_side",
    "def_corsi_5v5_side",
    "def_sv_pct_10g",
    "def_goalie_sv_pct",
    "def_pk_pct_side",
    "def_ppo_a_side",
    "att_is_b2b",
    "def_is_b2b",
    "rest_diff",
    "compression_diff",
]

TOTAL_FEATURE_COLS = [
    "tot_sos_xgf_combined",
    "tot_sos_xga_combined",
    "tot_hd_xg_combined",
    "tot_sos_gf_combined",
    "tot_sos_ga_combined",
    "tot_sos_sog_f_combined",
    "tot_sos_sog_a_combined",
    "tot_sh_pct_combined",
    "tot_sv_pct_combined",
    "tot_goalie_sv_combined",
    "tot_home_pp_vs_away_pk",
    "tot_away_pp_vs_home_pk",
    "tot_ppo_combined",
    "tot_pim_combined",
    "home_is_b2b",
    "away_is_b2b",
    "sum_rest_days",
    "tot_xg_mismatch",
    "is_playoff_game",
]


def _canon_hist_team(abbr: str) -> str:
    """Link 2023-24 Arizona Coyotes (ARI) continuity directly to Utah (UTA)."""
    s = str(abbr).strip().upper()
    return "UTA" if s == "ARI" else s


def _num(series: pd.Series, default: float) -> pd.Series:
    return pd.to_numeric(series, errors="coerce").fillna(default).astype(float)


def _load_moneypuck_games() -> pd.DataFrame:
    if not config.MONEYPUCK_GAMES_CSV.exists():
        return pd.DataFrame()
    try:
        df = pd.read_csv(config.MONEYPUCK_GAMES_CSV)
        return df if not df.empty else pd.DataFrame()
    except Exception:
        return pd.DataFrame()


def _load_causal_starter_goalie_sv() -> pd.DataFrame:
    """
    Build stationary strictly causal .shift(1) starting goalie SV% using
    exponentially weighted trailing starts (halflife=25 starts, K=1,200 shots)
    so feature variance stays consistent across seasons.
    """
    path = config.GOALIE_LOGS_CSV if config.GOALIE_LOGS_CSV.exists() else config.PLAYER_LOGS_CSV
    if not path.exists():
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])
    try:
        df = pd.read_csv(path, dtype={"game_id": str, "athlete_id": str})
    except Exception:
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])
    if df.empty:
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])

    if "is_goalie" in df.columns:
        df = df[pd.to_numeric(df["is_goalie"], errors="coerce").fillna(0) == 1].copy()
    if df.empty:
        return pd.DataFrame(columns=["game_id", "team", "starter_sv_pre"])

    df["team"] = df["team"].astype(str).apply(_canon_hist_team)
    df["toi_min"] = pd.to_numeric(df["toi_min"], errors="coerce").fillna(0.0)
    df["goalie_sa"] = pd.to_numeric(df["goalie_sa"], errors="coerce").fillna(0.0)
    df["goalie_saves"] = pd.to_numeric(df["goalie_saves"], errors="coerce").fillna(0.0)
    df["game_date_et"] = df["game_date_et"].astype(str)

    df = df.sort_values(["athlete_id", "game_date_et", "game_id"]).reset_index(drop=True)
    g_grp = df.groupby("athlete_id", sort=False)
    ewm_saves = g_grp["goalie_saves"].transform(
        lambda s: s.shift(1).ewm(halflife=GOALIE_EWMA_HALFLIFE_STARTS, min_periods=1).sum()
    ).fillna(0.0)
    ewm_sa = g_grp["goalie_sa"].transform(
        lambda s: s.shift(1).ewm(halflife=GOALIE_EWMA_HALFLIFE_STARTS, min_periods=1).sum()
    ).fillna(0.0)
    df["starter_sv_pre"] = (
        (GOALIE_SV_PRIOR_SHOTS * PRIOR_SV_PCT + ewm_saves)
        / (GOALIE_SV_PRIOR_SHOTS + ewm_sa)
    ).clip(0.880, 0.922)

    starters = (
        df.sort_values(["game_id", "team", "toi_min"], ascending=[True, True, False])
        .drop_duplicates(subset=["game_id", "team"], keep="first")
    )
    return starters[["game_id", "team", "starter_sv_pre"]].reset_index(drop=True)


def _build_team_gamelogs(
    games_df: pd.DataFrame, mp_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    post = games_df[games_df["game_state"] == "post"].copy()
    if post.empty:
        return pd.DataFrame()

    post = post.dropna(subset=["home_score", "away_score"]).copy()
    post["home_real_goals"] = pd.to_numeric(
        post["home_real_goals"], errors="coerce"
    ).fillna(pd.to_numeric(post["home_score"], errors="coerce"))
    post["away_real_goals"] = pd.to_numeric(
        post["away_real_goals"], errors="coerce"
    ).fillna(pd.to_numeric(post["away_score"], errors="coerce"))
    post["home_reg_goals"] = pd.to_numeric(
        post["home_reg_goals"], errors="coerce"
    ).fillna(post["home_real_goals"])
    post["away_reg_goals"] = pd.to_numeric(
        post["away_reg_goals"], errors="coerce"
    ).fillna(post["away_real_goals"])

    home_rows = pd.DataFrame(
        {
            "game_id": post["game_id"].astype(str),
            "season": pd.to_numeric(post["season"], errors="coerce").astype(int),
            "season_type": pd.to_numeric(post["season_type"], errors="coerce").fillna(2).astype(int),
            "game_date_et": post["game_date_et"].astype(str),
            "commence_time_utc": post["commence_time_utc"].astype(str),
            "team": post["home_team"].astype(str).apply(_canon_hist_team),
            "opponent": post["away_team"].astype(str).apply(_canon_hist_team),
            "is_home": 1,
            "gf": _num(post["home_real_goals"], PRIOR_GF),
            "ga": _num(post["away_real_goals"], PRIOR_GA),
            "reg_gf": _num(post["home_reg_goals"], PRIOR_GF),
            "reg_ga": _num(post["away_reg_goals"], PRIOR_GA),
            "sog_f": _num(post["home_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "sog_a": _num(post["away_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "ppg": _num(post["home_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_f": _num(post["home_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "opp_ppg": _num(post["away_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_a": _num(post["away_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "pim": _num(post["home_pim"], PRIOR_PIM).clip(lower=0.0, upper=80.0),
        }
    )

    away_rows = pd.DataFrame(
        {
            "game_id": post["game_id"].astype(str),
            "season": pd.to_numeric(post["season"], errors="coerce").astype(int),
            "season_type": pd.to_numeric(post["season_type"], errors="coerce").fillna(2).astype(int),
            "game_date_et": post["game_date_et"].astype(str),
            "commence_time_utc": post["commence_time_utc"].astype(str),
            "team": post["away_team"].astype(str).apply(_canon_hist_team),
            "opponent": post["home_team"].astype(str).apply(_canon_hist_team),
            "is_home": 0,
            "gf": _num(post["away_real_goals"], PRIOR_GF),
            "ga": _num(post["home_real_goals"], PRIOR_GA),
            "reg_gf": _num(post["away_reg_goals"], PRIOR_GF),
            "reg_ga": _num(post["home_reg_goals"], PRIOR_GA),
            "sog_f": _num(post["away_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "sog_a": _num(post["home_sog"], PRIOR_SOG).clip(lower=10.0, upper=65.0),
            "ppg": _num(post["away_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_f": _num(post["away_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "opp_ppg": _num(post["home_pp_goals"], 0.6).clip(lower=0.0, upper=8.0),
            "ppo_a": _num(post["home_pp_opps"], PRIOR_PPO).clip(lower=0.0, upper=12.0),
            "pim": _num(post["away_pim"], PRIOR_PIM).clip(lower=0.0, upper=80.0),
        }
    )

    logs = pd.concat([home_rows, away_rows], ignore_index=True)

    g_sv = _load_causal_starter_goalie_sv()
    if not g_sv.empty:
        logs = logs.merge(g_sv, on=["game_id", "team"], how="left")
    else:
        logs["starter_sv_pre"] = PRIOR_SV_PCT
    logs["starter_sv_pre"] = pd.to_numeric(logs["starter_sv_pre"], errors="coerce").fillna(PRIOR_SV_PCT)

    mp = mp_df if mp_df is not None else _load_moneypuck_games()
    if mp is not None and not mp.empty:
        mp_cols = ["game_date_et", "team", "mp_xgf_adj", "mp_xga_adj", "mp_xg_pct_5v5", "mp_corsi_5v5"]
        for opt_c in ("mp_hd_xgf", "mp_hd_xga"):
            if opt_c in mp.columns:
                mp_cols.append(opt_c)
        mp_sub = mp[mp_cols].copy()
        mp_sub["team"] = mp_sub["team"].astype(str).apply(_canon_hist_team)
        mp_sub = mp_sub.drop_duplicates(subset=["game_date_et", "team"], keep="last")
        logs = logs.merge(mp_sub, on=["game_date_et", "team"], how="left")
    else:
        logs["mp_xgf_adj"] = np.nan
        logs["mp_xga_adj"] = np.nan
        logs["mp_xg_pct_5v5"] = np.nan
        logs["mp_corsi_5v5"] = np.nan

    if "mp_hd_xgf" not in logs.columns:
        logs["mp_hd_xgf"] = np.nan
    if "mp_hd_xga" not in logs.columns:
        logs["mp_hd_xga"] = np.nan

    shot_share_game = logs["sog_f"] / (logs["sog_f"] + logs["sog_a"]).clip(lower=1.0)
    logs["xgf"] = pd.to_numeric(logs["mp_xgf_adj"], errors="coerce").fillna(
        0.088 * logs["sog_f"] + 0.15 * logs["gf"]
    ).clip(0.5, 8.5)
    logs["xga"] = pd.to_numeric(logs["mp_xga_adj"], errors="coerce").fillna(
        0.088 * logs["sog_a"] + 0.15 * logs["ga"]
    ).clip(0.5, 8.5)
    logs["hd_xgf"] = pd.to_numeric(logs["mp_hd_xgf"], errors="coerce").fillna(
        0.34 * logs["xgf"]
    ).clip(0.1, 4.5)
    logs["hd_xga"] = pd.to_numeric(logs["mp_hd_xga"], errors="coerce").fillna(
        0.34 * logs["xga"]
    ).clip(0.1, 4.5)
    logs["xg_pct_5v5"] = pd.to_numeric(logs["mp_xg_pct_5v5"], errors="coerce").fillna(
        shot_share_game
    ).clip(0.15, 0.85)
    logs["corsi_5v5"] = pd.to_numeric(logs["mp_corsi_5v5"], errors="coerce").fillna(
        shot_share_game
    ).clip(0.15, 0.85)

    logs = logs.sort_values(
        by=["team", "game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)
    return logs


def _compute_pass1_team_stats(logs: pd.DataFrame) -> pd.DataFrame:
    df = logs.copy()
    df["dt"] = pd.to_datetime(df["game_date_et"])

    season_end_stats: Dict[Tuple[str, int], Dict[str, float]] = {}
    for (team, szn), grp in df.groupby(["team", "season"], sort=True):
        n = len(grp)
        if n == 0:
            continue
        season_end_stats[(str(team), int(szn))] = {
            "gf": float((SEASON_SHRINK_GAMES * PRIOR_GF + grp["gf"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "ga": float((SEASON_SHRINK_GAMES * PRIOR_GA + grp["ga"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "xgf": float((SEASON_SHRINK_GAMES * PRIOR_XGF + grp["xgf"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "xga": float((SEASON_SHRINK_GAMES * PRIOR_XGA + grp["xga"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "hd_xgf": float((SEASON_SHRINK_GAMES * PRIOR_HD_XGF + grp["hd_xgf"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "hd_xga": float((SEASON_SHRINK_GAMES * PRIOR_HD_XGA + grp["hd_xga"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "sog_f": float((SEASON_SHRINK_GAMES * PRIOR_SOG + grp["sog_f"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "sog_a": float((SEASON_SHRINK_GAMES * PRIOR_SOG + grp["sog_a"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "xg_pct_5v5": float((SEASON_SHRINK_GAMES * PRIOR_XG_PCT + grp["xg_pct_5v5"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "corsi_5v5": float((SEASON_SHRINK_GAMES * PRIOR_CORSI + grp["corsi_5v5"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "ppo_f": float((SEASON_SHRINK_GAMES * PRIOR_PPO + grp["ppo_f"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "ppo_a": float((SEASON_SHRINK_GAMES * PRIOR_PPO + grp["ppo_a"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "pim": float((SEASON_SHRINK_GAMES * PRIOR_PIM + grp["pim"].sum()) / (SEASON_SHRINK_GAMES + n)),
            "pp_pct": float(
                (SPECIAL_TEAMS_PRIOR_OPPS * PRIOR_PP_PCT + grp["ppg"].sum())
                / (SPECIAL_TEAMS_PRIOR_OPPS + grp["ppo_f"].sum())
            ),
            "pk_pct": float(
                1.0
                - (SPECIAL_TEAMS_PRIOR_OPPS * (1.0 - PRIOR_PK_PCT) + grp["opp_ppg"].sum())
                / (SPECIAL_TEAMS_PRIOR_OPPS + grp["ppo_a"].sum())
            ),
        }

    def get_prior(team: str, season: int, key: str, league_default: float) -> float:
        prev = season_end_stats.get((team, season - 1))
        if prev is None:
            return league_default
        return PRIOR_SEASON_CARRY_WEIGHT * prev[key] + (1.0 - PRIOR_SEASON_CARRY_WEIGHT) * league_default

    teams_arr = df["team"].astype(str).tolist()
    seasons_arr = df["season"].astype(int).tolist()

    def prior_vec(key: str, league_default: float) -> pd.Series:
        return pd.Series(
            [get_prior(t, s, key, league_default) for t, s in zip(teams_arr, seasons_arr)],
            index=df.index,
            dtype=float,
        )

    ts_grp = df.groupby(["team", "season"], sort=False)
    df["szn_gp"] = ts_grp.cumcount()

    for col, key, default_val in [
        ("gf", "gf", PRIOR_GF),
        ("ga", "ga", PRIOR_GA),
        ("xgf", "xgf", PRIOR_XGF),
        ("xga", "xga", PRIOR_XGA),
        ("hd_xgf", "hd_xgf", PRIOR_HD_XGF),
        ("hd_xga", "hd_xga", PRIOR_HD_XGA),
        ("sog_f", "sog_f", PRIOR_SOG),
        ("sog_a", "sog_a", PRIOR_SOG),
        ("xg_pct_5v5", "xg_pct_5v5", PRIOR_XG_PCT),
        ("corsi_5v5", "corsi_5v5", PRIOR_CORSI),
        ("ppo_f", "ppo_f", PRIOR_PPO),
        ("ppo_a", "ppo_a", PRIOR_PPO),
        ("pim", "pim", PRIOR_PIM),
    ]:
        prior_series = prior_vec(key, default_val)
        szn_cumsum = ts_grp[col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        df[f"{col}_szn"] = (SEASON_SHRINK_GAMES * prior_series + szn_cumsum) / (
            SEASON_SHRINK_GAMES + df["szn_gp"]
        )

    szn_ppg_sum = ts_grp["ppg"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    szn_ppo_f_sum = ts_grp["ppo_f"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    prior_pp = prior_vec("pp_pct", PRIOR_PP_PCT)
    df["pp_pct_szn"] = (SPECIAL_TEAMS_PRIOR_OPPS * prior_pp + szn_ppg_sum) / (
        SPECIAL_TEAMS_PRIOR_OPPS + szn_ppo_f_sum
    )

    szn_opp_ppg_sum = ts_grp["opp_ppg"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    szn_ppo_a_sum = ts_grp["ppo_a"].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
    prior_pk = prior_vec("pk_pct", PRIOR_PK_PCT)
    df["pk_pct_szn"] = 1.0 - (
        (SPECIAL_TEAMS_PRIOR_OPPS * (1.0 - prior_pk) + szn_opp_ppg_sum)
        / (SPECIAL_TEAMS_PRIOR_OPPS + szn_ppo_a_sum)
    )

    df["shot_share_szn"] = df["sog_f_szn"] / (df["sog_f_szn"] + df["sog_a_szn"]).clip(lower=1.0)
    df["sh_pct_szn"] = (df["gf_szn"] / df["sog_f_szn"].clip(lower=1.0)).clip(0.04, 0.20)
    df["sv_pct_szn"] = (1.0 - df["ga_szn"] / df["sog_a_szn"].clip(lower=1.0)).clip(0.82, 0.96)

    t_grp = df.groupby("team", sort=False)

    prev_dt = t_grp["dt"].shift(1)
    df["days_rest"] = (df["dt"] - prev_dt).dt.days.fillna(3).clip(lower=1, upper=6).astype(float)
    df["is_b2b"] = (df["days_rest"] == 1.0).astype(float)

    prev2_dt = t_grp["dt"].shift(2)
    days_since_2back = (df["dt"] - prev2_dt).dt.days
    df["is_3_in_4"] = (days_since_2back.notna() & (days_since_2back <= 3)).astype(float)

    # Strictly within-season rolling windows (ts_grp) so October Week-1 never leaks April/June stats
    for win in (10, 5):
        for col, szn_fallback in [
            ("gf", "gf_szn"),
            ("ga", "ga_szn"),
            ("xgf", "xgf_szn"),
            ("xga", "xga_szn"),
            ("hd_xgf", "hd_xgf_szn"),
            ("hd_xga", "hd_xga_szn"),
            ("sog_f", "sog_f_szn"),
            ("sog_a", "sog_a_szn"),
            ("xg_pct_5v5", "xg_pct_5v5_szn"),
            ("corsi_5v5", "corsi_5v5_szn"),
            ("ppo_f", "ppo_f_szn"),
            ("ppo_a", "ppo_a_szn"),
            ("pim", "pim_szn"),
        ]:
            rolled = ts_grp[col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).mean()
            )
            cnt = ts_grp[col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).count()
            ).fillna(0.0)
            w = (cnt / float(win)).clip(0.0, 1.0)
            df[f"{col}_{win}g"] = w * rolled.fillna(df[szn_fallback]) + (1.0 - w) * df[szn_fallback]

        gf_sum = ts_grp["gf"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ga_sum = ts_grp["ga"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        sogf_sum = ts_grp["sog_f"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        soga_sum = ts_grp["sog_a"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ppg_sum = ts_grp["ppg"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ppof_sum = ts_grp["ppo_f"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        oppg_sum = ts_grp["opp_ppg"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)
        ppoa_sum = ts_grp["ppo_a"].transform(lambda s: s.shift(1).rolling(win, min_periods=1).sum()).fillna(0.0)

        pseudo_sog = 90.0 if win == 5 else 150.0
        df[f"sh_pct_{win}g"] = (pseudo_sog * df["sh_pct_szn"] + gf_sum) / (pseudo_sog + sogf_sum)
        df[f"sv_pct_{win}g"] = 1.0 - (
            (pseudo_sog * (1.0 - df["sv_pct_szn"]) + ga_sum) / (pseudo_sog + soga_sum)
        )
        df[f"shot_share_{win}g"] = df[f"sog_f_{win}g"] / (df[f"sog_f_{win}g"] + df[f"sog_a_{win}g"]).clip(lower=1.0)

        pseudo_ppo = 12.0 if win == 5 else 18.0
        df[f"pp_pct_{win}g"] = (pseudo_ppo * df["pp_pct_szn"] + ppg_sum) / (pseudo_ppo + ppof_sum)
        df[f"pk_pct_{win}g"] = 1.0 - (
            (pseudo_ppo * (1.0 - df["pk_pct_szn"]) + oppg_sum) / (pseudo_ppo + ppoa_sum)
        )

    for metric in (
        "gf",
        "ga",
        "xgf",
        "xga",
        "hd_xgf",
        "hd_xga",
        "sog_f",
        "sog_a",
        "xg_pct_5v5",
        "corsi_5v5",
        "shot_share",
        "pp_pct",
        "pk_pct",
        "ppo_f",
        "ppo_a",
        "pim",
    ):
        df[f"{metric}_side_raw"] = 0.60 * df[f"{metric}_szn"] + 0.40 * df[f"{metric}_10g"]
        df[f"{metric}_tot_raw"] = (
            0.50 * df[f"{metric}_szn"] + 0.35 * df[f"{metric}_10g"] + 0.15 * df[f"{metric}_5g"]
        )

    df["sh_pct_tot_raw"] = 0.50 * df["sh_pct_szn"] + 0.35 * df["sh_pct_10g"] + 0.15 * df["sh_pct_5g"]
    df["sv_pct_tot_raw"] = 0.50 * df["sv_pct_szn"] + 0.35 * df["sv_pct_10g"] + 0.15 * df["sv_pct_5g"]

    return df


def _compute_pass2_sos(pass1_df: pd.DataFrame) -> pd.DataFrame:
    df = pass1_df.copy()

    opp_lookup = df[
        [
            "game_id",
            "team",
            "gf_side_raw",
            "ga_side_raw",
            "xgf_side_raw",
            "xga_side_raw",
            "sog_f_side_raw",
            "sog_a_side_raw",
        ]
    ].rename(
        columns={
            "team": "opponent",
            "gf_side_raw": "opp_pre_gf",
            "ga_side_raw": "opp_pre_ga",
            "xgf_side_raw": "opp_pre_xgf",
            "xga_side_raw": "opp_pre_xga",
            "sog_f_side_raw": "opp_pre_sog_f",
            "sog_a_side_raw": "opp_pre_sog_a",
        }
    )

    df = df.merge(opp_lookup, on=["game_id", "opponent"], how="left")
    df["opp_pre_gf"] = df["opp_pre_gf"].fillna(PRIOR_GF)
    df["opp_pre_ga"] = df["opp_pre_ga"].fillna(PRIOR_GA)
    df["opp_pre_xgf"] = df["opp_pre_xgf"].fillna(PRIOR_XGF)
    df["opp_pre_xga"] = df["opp_pre_xga"].fillna(PRIOR_XGA)
    df["opp_pre_sog_f"] = df["opp_pre_sog_f"].fillna(PRIOR_SOG)
    df["opp_pre_sog_a"] = df["opp_pre_sog_a"].fillna(PRIOR_SOG)

    df = df.sort_values(by=["game_date_et", "commence_time_utc", "game_id", "team"]).reset_index(drop=True)
    daily_means = (
        df.groupby("game_date_et", as_index=False)
        .agg(
            d_gf=("gf", "mean"),
            d_xgf=("xgf", "mean"),
            d_sog=("sog_f", "mean"),
            d_n=("gf", "count"),
        )
        .sort_values("game_date_et")
    )
    daily_means["cum_gf_sum"] = (daily_means["d_gf"] * daily_means["d_n"]).cumsum().shift(1).fillna(0.0)
    daily_means["cum_xgf_sum"] = (daily_means["d_xgf"] * daily_means["d_n"]).cumsum().shift(1).fillna(0.0)
    daily_means["cum_sog_sum"] = (daily_means["d_sog"] * daily_means["d_n"]).cumsum().shift(1).fillna(0.0)
    daily_means["cum_n"] = daily_means["d_n"].cumsum().shift(1).fillna(0.0)
    daily_means["lg_gf_pre"] = (200.0 * PRIOR_GF + daily_means["cum_gf_sum"]) / (200.0 + daily_means["cum_n"])
    daily_means["lg_xgf_pre"] = (200.0 * PRIOR_XGF + daily_means["cum_xgf_sum"]) / (200.0 + daily_means["cum_n"])
    daily_means["lg_sog_pre"] = (200.0 * PRIOR_SOG + daily_means["cum_sog_sum"]) / (200.0 + daily_means["cum_n"])

    df = df.merge(
        daily_means[["game_date_et", "lg_gf_pre", "lg_xgf_pre", "lg_sog_pre"]],
        on="game_date_et",
        how="left",
    )

    df["sos_gf_game"] = (df["gf"] - (df["opp_pre_ga"] - df["lg_gf_pre"])).clip(0.0, 9.5)
    df["sos_ga_game"] = (df["ga"] - (df["opp_pre_gf"] - df["lg_gf_pre"])).clip(0.0, 9.5)
    df["sos_xgf_game"] = (df["xgf"] - (df["opp_pre_xga"] - df["lg_xgf_pre"])).clip(0.2, 8.5)
    df["sos_xga_game"] = (df["xga"] - (df["opp_pre_xgf"] - df["lg_xgf_pre"])).clip(0.2, 8.5)
    df["sos_sog_f_game"] = (df["sog_f"] - (df["opp_pre_sog_a"] - df["lg_sog_pre"])).clip(10.0, 65.0)
    df["sos_sog_a_game"] = (df["sog_a"] - (df["opp_pre_sog_f"] - df["lg_sog_pre"])).clip(10.0, 65.0)

    df = df.sort_values(
        by=["team", "game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True, True],
    ).reset_index(drop=True)

    ts_grp = df.groupby(["team", "season"], sort=False)

    for col, fallback_col in [
        ("sos_gf", "gf_szn"),
        ("sos_ga", "ga_szn"),
        ("sos_xgf", "xgf_szn"),
        ("sos_xga", "xga_szn"),
        ("sos_sog_f", "sog_f_szn"),
        ("sos_sog_a", "sog_a_szn"),
    ]:
        g_col = f"{col}_game"
        szn_cumsum = ts_grp[g_col].transform(lambda s: s.shift(1).fillna(0.0).cumsum())
        df[f"{col}_szn"] = (SEASON_SHRINK_GAMES * df[fallback_col] + szn_cumsum) / (
            SEASON_SHRINK_GAMES + df["szn_gp"]
        )

        for win in (10, 5):
            rolled = ts_grp[g_col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).mean()
            )
            cnt = ts_grp[g_col].transform(
                lambda s: s.shift(1).rolling(window=win, min_periods=1).count()
            ).fillna(0.0)
            w = (cnt / float(win)).clip(0.0, 1.0)
            df[f"{col}_{win}g"] = w * rolled.fillna(df[f"{col}_szn"]) + (1.0 - w) * df[f"{col}_szn"]

        df[f"{col}_side"] = 0.60 * df[f"{col}_szn"] + 0.40 * df[f"{col}_10g"]
        df[f"{col}_tot"] = (
            0.50 * df[f"{col}_szn"] + 0.35 * df[f"{col}_10g"] + 0.15 * df[f"{col}_5g"]
        )

    return df


def _latest_team_snapshots(
    games_df: pd.DataFrame, logs: pd.DataFrame
) -> Dict[str, Dict[str, Any]]:
    _ = games_df
    if logs.empty:
        return {}

    latest_date = str(logs["game_date_et"].max())
    anchor_dt = (pd.to_datetime(latest_date) + pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    max_season = int(logs["season"].max())

    anchors = []
    for team in sorted(logs["team"].unique()):
        t_rows = logs[logs["team"] == team]
        last_opp = str(t_rows.iloc[-1]["opponent"])
        anchors.append(
            {
                "game_id": f"ANCHOR_{team}",
                "season": max_season,
                "season_type": 2,
                "game_date_et": anchor_dt,
                "commence_time_utc": f"{anchor_dt}T23:59:00Z",
                "team": team,
                "opponent": last_opp,
                "is_home": 1,
                "starter_sv_pre": float(t_rows.iloc[-1]["starter_sv_pre"]),
                "gf": PRIOR_GF,
                "ga": PRIOR_GA,
                "reg_gf": PRIOR_GF,
                "reg_ga": PRIOR_GA,
                "xgf": PRIOR_XGF,
                "xga": PRIOR_XGA,
                "hd_xgf": PRIOR_HD_XGF,
                "hd_xga": PRIOR_HD_XGA,
                "xg_pct_5v5": PRIOR_XG_PCT,
                "corsi_5v5": PRIOR_CORSI,
                "sog_f": PRIOR_SOG,
                "sog_a": PRIOR_SOG,
                "ppg": 0.6,
                "ppo_f": PRIOR_PPO,
                "opp_ppg": 0.6,
                "ppo_a": PRIOR_PPO,
                "pim": PRIOR_PIM,
            }
        )

    anchor_df = pd.DataFrame(anchors)
    combined_logs = pd.concat([logs, anchor_df], ignore_index=True)
    p1 = _compute_pass1_team_stats(combined_logs)
    p2 = _compute_pass2_sos(p1)

    snap_rows = p2[p2["game_id"].astype(str).str.startswith("ANCHOR_")].copy()

    last_dates: Dict[str, List[pd.Timestamp]] = {}
    for team, grp in logs.groupby("team"):
        dts = pd.to_datetime(grp["game_date_et"]).sort_values().tolist()
        last_dates[str(team)] = dts[-2:]

    snapshots: Dict[str, Dict[str, Any]] = {}
    for _, row in snap_rows.iterrows():
        t = str(row["team"])
        rec = row.to_dict()
        rec["_recent_dates"] = last_dates.get(t, [])
        snapshots[t] = rec
    return snapshots


def _schedule_context_for_upcoming(
    team: str,
    game_date_et: str,
    commence_utc: str,
    games_df: pd.DataFrame,
    recent_post_dates: List[pd.Timestamp],
    today_et_str: str,
) -> Tuple[float, float, float]:
    _ = commence_utc
    target_dt = pd.to_datetime(game_date_et)
    all_dates = list(recent_post_dates)

    g_dates = games_df["game_date_et"].astype(str)
    g_states = games_df["game_state"].astype(str).str.lower()
    g_status = games_df.get("status_desc", pd.Series("", index=games_df.index)).astype(str).str.lower()
    valid_played_or_tonight = (
        (g_states == "post")
        | (g_states == "in")
        | ((g_states == "pre") & (g_dates >= today_et_str))
    ) & (~g_status.str.contains("postponed|cancel", na=False))

    sched = games_df[
        ((games_df["home_team"] == team) | (games_df["away_team"] == team))
        & (g_dates < str(game_date_et))
        & valid_played_or_tonight
    ]
    for d in sched["game_date_et"].dropna().astype(str):
        dt_val = pd.to_datetime(d)
        if dt_val not in all_dates:
            all_dates.append(dt_val)

    all_dates = sorted([d for d in all_dates if d < target_dt])
    if not all_dates:
        return (3.0, 0.0, 0.0)

    days_rest = float(min(max((target_dt - all_dates[-1]).days, 1), 6))
    is_b2b = 1.0 if days_rest == 1.0 else 0.0
    is_3_in_4 = (
        1.0
        if (len(all_dates) >= 2 and (target_dt - all_dates[-2]).days <= 3)
        else 0.0
    )
    return (days_rest, is_b2b, is_3_in_4)


def _assemble_matchup_features(
    h: Dict[str, Any],
    a: Dict[str, Any],
    season_type: int,
    h_rest: float,
    h_b2b: float,
    h_3in4: float,
    a_rest: float,
    a_b2b: float,
    a_3in4: float,
) -> Dict[str, float]:
    h_goalie_sv = float(h.get("starter_sv_pre", PRIOR_SV_PCT))
    a_goalie_sv = float(a.get("starter_sv_pre", PRIOR_SV_PCT))

    home_feats = {
        "att_sos_xgf_side": float(h["sos_xgf_side"]),
        "att_sos_gf_side": float(h["sos_gf_side"]),
        "att_xg_pct_5v5_side": float(h["xg_pct_5v5_side_raw"]),
        "att_corsi_5v5_side": float(h["corsi_5v5_side_raw"]),
        "att_sh_pct_10g": float(h["sh_pct_10g"]),
        "att_pp_pct_side": float(h["pp_pct_side_raw"]),
        "att_ppo_f_side": float(h["ppo_f_side_raw"]),
        "def_sos_xga_side": float(a["sos_xga_side"]),
        "def_sos_ga_side": float(a["sos_ga_side"]),
        "def_xg_pct_5v5_side": float(a["xg_pct_5v5_side_raw"]),
        "def_corsi_5v5_side": float(a["corsi_5v5_side_raw"]),
        "def_sv_pct_10g": float(a["sv_pct_10g"]),
        "def_goalie_sv_pct": a_goalie_sv,
        "def_pk_pct_side": float(a["pk_pct_side_raw"]),
        "def_ppo_a_side": float(a["ppo_a_side_raw"]),
        "att_is_b2b": float(h_b2b),
        "def_is_b2b": float(a_b2b),
        "rest_diff": float(np.clip(h_rest - a_rest, -4.0, 4.0)),
        "compression_diff": float(h_3in4 - a_3in4),
    }

    away_feats = {
        "att_sos_xgf_side": float(a["sos_xgf_side"]),
        "att_sos_gf_side": float(a["sos_gf_side"]),
        "att_xg_pct_5v5_side": float(a["xg_pct_5v5_side_raw"]),
        "att_corsi_5v5_side": float(a["corsi_5v5_side_raw"]),
        "att_sh_pct_10g": float(a["sh_pct_10g"]),
        "att_pp_pct_side": float(a["pp_pct_side_raw"]),
        "att_ppo_f_side": float(a["ppo_f_side_raw"]),
        "def_sos_xga_side": float(h["sos_xga_side"]),
        "def_sos_ga_side": float(h["sos_ga_side"]),
        "def_xg_pct_5v5_side": float(h["xg_pct_5v5_side_raw"]),
        "def_corsi_5v5_side": float(h["corsi_5v5_side_raw"]),
        "def_sv_pct_10g": float(h["sv_pct_10g"]),
        "def_goalie_sv_pct": h_goalie_sv,
        "def_pk_pct_side": float(h["pk_pct_side_raw"]),
        "def_ppo_a_side": float(h["ppo_a_side_raw"]),
        "att_is_b2b": float(a_b2b),
        "def_is_b2b": float(h_b2b),
        "rest_diff": float(np.clip(a_rest - h_rest, -4.0, 4.0)),
        "compression_diff": float(a_3in4 - h_3in4),
    }

    home_pp_exp = (
        float(h["pp_pct_tot_raw"])
        * (1.0 - float(a["pk_pct_tot_raw"]))
        * 0.5
        * (float(h["ppo_f_tot_raw"]) + float(a["ppo_a_tot_raw"]))
    )
    away_pp_exp = (
        float(a["pp_pct_tot_raw"])
        * (1.0 - float(h["pk_pct_tot_raw"]))
        * 0.5
        * (float(a["ppo_f_tot_raw"]) + float(h["ppo_a_tot_raw"]))
    )
    total_feats = {
        "tot_sos_xgf_combined": float(h["sos_xgf_tot"] + a["sos_xgf_tot"]),
        "tot_sos_xga_combined": float(h["sos_xga_tot"] + a["sos_xga_tot"]),
        "tot_hd_xg_combined": float(
            0.5 * (h["hd_xgf_tot_raw"] + a["hd_xga_tot_raw"] + a["hd_xgf_tot_raw"] + h["hd_xga_tot_raw"])
        ),
        "tot_sos_gf_combined": float(h["sos_gf_tot"] + a["sos_gf_tot"]),
        "tot_sos_ga_combined": float(h["sos_ga_tot"] + a["sos_ga_tot"]),
        "tot_sos_sog_f_combined": float(h["sos_sog_f_tot"] + a["sos_sog_f_tot"]),
        "tot_sos_sog_a_combined": float(h["sos_sog_a_tot"] + a["sos_sog_a_tot"]),
        "tot_sh_pct_combined": float(h["sh_pct_tot_raw"] + a["sh_pct_tot_raw"]),
        "tot_sv_pct_combined": float(h["sv_pct_tot_raw"] + a["sv_pct_tot_raw"]),
        "tot_goalie_sv_combined": float(h_goalie_sv + a_goalie_sv),
        "tot_home_pp_vs_away_pk": float(home_pp_exp),
        "tot_away_pp_vs_home_pk": float(away_pp_exp),
        "tot_ppo_combined": float(
            0.5
            * (
                h["ppo_f_tot_raw"]
                + a["ppo_f_tot_raw"]
                + h["ppo_a_tot_raw"]
                + a["ppo_a_tot_raw"]
            )
        ),
        "tot_pim_combined": float(h["pim_tot_raw"] + a["pim_tot_raw"]),
        "home_is_b2b": float(h_b2b),
        "away_is_b2b": float(a_b2b),
        "sum_rest_days": float(h_rest + a_rest),
        "tot_xg_mismatch": float(abs(h["xg_pct_5v5_tot_raw"] - a["xg_pct_5v5_tot_raw"])),
        "is_playoff_game": 1.0 if int(season_type) == 3 else 0.0,
    }

    out: Dict[str, float] = {}
    for k, v in home_feats.items():
        out[f"h_{k}"] = v
    for k, v in away_feats.items():
        out[f"a_{k}"] = v
    for k, v in total_feats.items():
        out[k] = v

    out["home_sv_pct_10g"] = float(h["sv_pct_10g"])
    out["away_sv_pct_10g"] = float(a["sv_pct_10g"])
    out["home_shot_share_side"] = float(h["shot_share_side_raw"])
    out["away_shot_share_side"] = float(a["shot_share_side_raw"])
    out["home_xg_pct_5v5"] = float(h["xg_pct_5v5_side_raw"])
    out["away_xg_pct_5v5"] = float(a["xg_pct_5v5_side_raw"])
    out["home_days_rest"] = float(h_rest)
    out["away_days_rest"] = float(a_rest)
    out["home_szn_gp"] = float(h.get("szn_gp", 0.0))
    out["away_szn_gp"] = float(a.get("szn_gp", 0.0))
    return out


def build_feature_table(
    games_df: pd.DataFrame, mp_df: Optional[pd.DataFrame] = None
) -> pd.DataFrame:
    if games_df.empty:
        return pd.DataFrame()

    games_clean = games_df.drop_duplicates(subset=["game_id"], keep="last").copy()
    logs = _build_team_gamelogs(games_clean, mp_df=mp_df)
    if logs.empty:
        return pd.DataFrame()

    pass1 = _compute_pass1_team_stats(logs)
    pass2 = _compute_pass2_sos(pass1)
    snapshots = _latest_team_snapshots(games_clean, logs)
    today_et_str = datetime.now(ET_ZONE).strftime("%Y-%m-%d")

    hist_index: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for _, r in pass2.iterrows():
        hist_index[(str(r["game_id"]), str(r["team"]))] = r.to_dict()

    feature_rows: List[Dict[str, Any]] = []
    for _, g in games_clean.iterrows():
        gid = str(g["game_id"])
        home = _canon_hist_team(str(g["home_team"]))
        away = _canon_hist_team(str(g["away_team"]))
        state = str(g["game_state"])
        szn_type = int(pd.to_numeric(g.get("season_type"), errors="coerce") or 2)

        if state == "post" and (gid, home) in hist_index and (gid, away) in hist_index:
            h = hist_index[(gid, home)]
            a = hist_index[(gid, away)]
            h_rest, h_b2b, h_3in4 = float(h["days_rest"]), float(h["is_b2b"]), float(h["is_3_in_4"])
            a_rest, a_b2b, a_3in4 = float(a["days_rest"]), float(a["is_b2b"]), float(a["is_3_in_4"])
        elif home in snapshots and away in snapshots:
            h = snapshots[home]
            a = snapshots[away]
            h_rest, h_b2b, h_3in4 = _schedule_context_for_upcoming(
                home,
                str(g["game_date_et"]),
                str(g.get("commence_time_utc") or ""),
                games_clean,
                h.get("_recent_dates", []),
                today_et_str,
            )
            a_rest, a_b2b, a_3in4 = _schedule_context_for_upcoming(
                away,
                str(g["game_date_et"]),
                str(g.get("commence_time_utc") or ""),
                games_clean,
                a.get("_recent_dates", []),
                today_et_str,
            )
        else:
            continue

        feats = _assemble_matchup_features(
            h, a, szn_type, h_rest, h_b2b, h_3in4, a_rest, a_b2b, a_3in4
        )
        feats["game_id"] = gid
        feature_rows.append(feats)

    if not feature_rows:
        return pd.DataFrame()

    feat_df = pd.DataFrame(feature_rows).drop_duplicates(subset=["game_id"], keep="last")
    merged = games_clean.merge(feat_df, on="game_id", how="inner")

    merged["target_home_reg"] = pd.to_numeric(merged["home_reg_goals"], errors="coerce")
    merged["target_away_reg"] = pd.to_numeric(merged["away_reg_goals"], errors="coerce")
    merged["target_official_total"] = (
        pd.to_numeric(merged["home_score"], errors="coerce")
        + pd.to_numeric(merged["away_score"], errors="coerce")
    )
    return merged


def get_side_feature_matrix(df: pd.DataFrame, side: str) -> pd.DataFrame:
    prefix = "h_" if side == "home" else "a_"
    cols = [f"{prefix}{c}" for c in SIDE_FEATURE_COLS]
    X = df[cols].copy()
    X.columns = SIDE_FEATURE_COLS
    return X.astype(float)


def get_total_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    return df[TOTAL_FEATURE_COLS].copy().astype(float)
