from __future__ import annotations

import io
from datetime import datetime
from typing import Dict, List
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import requests

import config

ET_ZONE = ZoneInfo(config.TZ_ET)

MP_TEAM_USECOLS = [
    "team",
    "season",
    "gameId",
    "opposingTeam",
    "home_or_away",
    "gameDate",
    "situation",
    "xGoalsPercentage",
    "corsiPercentage",
    "fenwickPercentage",
    "xGoalsFor",
    "xGoalsAgainst",
    "flurryScoreVenueAdjustedxGoalsFor",
    "flurryScoreVenueAdjustedxGoalsAgainst",
    "highDangerxGoalsFor",
    "highDangerxGoalsAgainst",
]

MP_GOALIE_USECOLS = [
    "playerId",
    "name",
    "team",
    "situation",
    "games_played",
    "icetime",
    "xGoals",
    "goals",
    "ongoal",
]


def _should_refresh_games_cache(latest_espn_post_date: str) -> bool:
    if not config.MONEYPUCK_GAMES_CSV.exists():
        return True
    try:
        cached = pd.read_csv(config.MONEYPUCK_GAMES_CSV, usecols=["game_date_et"])
        if cached.empty:
            return True
        max_cached = str(cached["game_date_et"].dropna().max() or "")
        if not max_cached or not latest_espn_post_date:
            return True
        d_cache = datetime.strptime(max_cached, "%Y-%m-%d").date()
        d_espn = datetime.strptime(latest_espn_post_date, "%Y-%m-%d").date()
        # Refresh if MoneyPuck cache lags behind latest ESPN completed date
        return (d_espn - d_cache).days >= 1
    except Exception:
        return True


def sync_moneypuck_games(latest_espn_post_date: str = "") -> pd.DataFrame:
    """
    Download and compact-cache MoneyPuck's free public game-by-game team xG dataset
    (season >= 2024, i.e., 2024-25, 2025-26, 2026-27; situations 'all' & '5on5').
    Non-fatal: falls back to cached CSV if network fetch ever fails.
    """
    config.ensure_directories()

    if not _should_refresh_games_cache(latest_espn_post_date):
        try:
            return pd.read_csv(config.MONEYPUCK_GAMES_CSV)
        except Exception:
            pass

    print("[moneypuck] Syncing game-by-game xG & 5v5 Corsi dataset...")
    try:
        resp = requests.get(
            config.MONEYPUCK_ALL_TEAMS_URL,
            headers={"Accept": "text/csv,*/*"},
            timeout=45,
        )
        if resp.status_code != 200 or not resp.content:
            raise RuntimeError(f"HTTP {resp.status_code}")

        chunks: List[pd.DataFrame] = []
        reader = pd.read_csv(
            io.BytesIO(resp.content),
            usecols=lambda c: c in set(MP_TEAM_USECOLS),
            chunksize=40000,
            low_memory=False,
        )
        for chunk in reader:
            chunk["season"] = pd.to_numeric(chunk["season"], errors="coerce")
            sub = chunk[
                (chunk["season"] >= 2024)
                & (chunk["situation"].isin(["all", "5on5"]))
            ].copy()
            if not sub.empty:
                chunks.append(sub)

        if not chunks:
            raise RuntimeError("No season >= 2024 rows parsed from MoneyPuck.")

        raw = pd.concat(chunks, ignore_index=True)
        raw["team_norm"] = raw["team"].apply(lambda x: config.normalize_team(abbr=x))
        raw = raw[raw["team_norm"] != ""].copy()

        # Convert MoneyPuck gameDate YYYYMMDD -> YYYY-MM-DD
        gdt = pd.to_datetime(raw["gameDate"].astype(str).str.slice(0, 8), format="%Y%m%d", errors="coerce")
        raw["game_date_et"] = gdt.dt.strftime("%Y-%m-%d")
        raw = raw.dropna(subset=["game_date_et"]).copy()

        all_sit = raw[raw["situation"] == "all"].copy()
        s5v5 = raw[raw["situation"] == "5on5"].copy()

        # Normalize percentages (MoneyPuck sometimes stores 0..1 or 0..100 across versions)
        def norm_pct(s: pd.Series) -> pd.Series:
            vals = pd.to_numeric(s, errors="coerce")
            if vals.dropna().median() > 1.5:
                vals = vals / 100.0
            return vals.clip(0.05, 0.95)

        all_sit["mp_xgf_adj"] = pd.to_numeric(
            all_sit.get("flurryScoreVenueAdjustedxGoalsFor", all_sit.get("xGoalsFor")),
            errors="coerce",
        )
        all_sit["mp_xga_adj"] = pd.to_numeric(
            all_sit.get("flurryScoreVenueAdjustedxGoalsAgainst", all_sit.get("xGoalsAgainst")),
            errors="coerce",
        )
        all_sit["mp_hd_xgf"] = pd.to_numeric(all_sit.get("highDangerxGoalsFor"), errors="coerce")
        all_sit["mp_hd_xga"] = pd.to_numeric(all_sit.get("highDangerxGoalsAgainst"), errors="coerce")

        keep_all = all_sit[
            ["gameId", "game_date_et", "team_norm", "mp_xgf_adj", "mp_xga_adj", "mp_hd_xgf", "mp_hd_xga"]
        ].rename(columns={"team_norm": "team", "gameId": "mp_game_id"})

        s5v5["mp_xg_pct_5v5"] = norm_pct(s5v5["xGoalsPercentage"])
        s5v5["mp_corsi_5v5"] = norm_pct(s5v5["corsiPercentage"])
        keep_5v5 = s5v5[
            ["gameId", "team_norm", "mp_xg_pct_5v5", "mp_corsi_5v5"]
        ].rename(columns={"team_norm": "team", "gameId": "mp_game_id"})

        merged = keep_all.merge(keep_5v5, on=["mp_game_id", "team"], how="left")
        merged = merged.drop_duplicates(subset=["game_date_et", "team"], keep="last")
        merged = merged.sort_values(["game_date_et", "team"]).reset_index(drop=True)
        merged.to_csv(config.MONEYPUCK_GAMES_CSV, index=False)
        print(f"[moneypuck] Cached {len(merged)} MoneyPuck team-game xG rows.")
        return merged

    except Exception as exc:
        print(f"[moneypuck] Warning: team xG sync skipped ({exc}); using cache/fallback.")
        if config.MONEYPUCK_GAMES_CSV.exists():
            try:
                return pd.read_csv(config.MONEYPUCK_GAMES_CSV)
            except Exception:
                pass
        return pd.DataFrame()


def sync_moneypuck_goalies() -> pd.DataFrame:
    """
    Fetch current-season (2026-27 -> MoneyPuck season 2026) and prior-season (2025)
    goalie GSAx/60 and save% summaries from MoneyPuck.
    """
    config.ensure_directories()
    frames: List[pd.DataFrame] = []

    for mp_season in (2026, 2025):
        url = config.MONEYPUCK_GOALIES_URL_TMPL.format(season=mp_season)
        try:
            resp = requests.get(url, headers={"Accept": "text/csv,*/*"}, timeout=20)
            if resp.status_code != 200 or not resp.content:
                continue
            df = pd.read_csv(
                io.BytesIO(resp.content),
                usecols=lambda c: c in set(MP_GOALIE_USECOLS),
            )
            df = df[df["situation"] == "all"].copy()
            if df.empty:
                continue
            df["mp_season"] = mp_season
            df["team_norm"] = df["team"].apply(lambda x: config.normalize_team(abbr=x))
            df["icetime"] = pd.to_numeric(df["icetime"], errors="coerce").fillna(0.0)
            df["xGoals"] = pd.to_numeric(df["xGoals"], errors="coerce").fillna(0.0)
            df["goals"] = pd.to_numeric(df["goals"], errors="coerce").fillna(0.0)
            df["ongoal"] = pd.to_numeric(df["ongoal"], errors="coerce").fillna(0.0)
            df["gsax"] = df["xGoals"] - df["goals"]
            # Empirical Bayes shrinkage toward 0.0 GSAx/60 with 300 pseudo-minutes (18,000s)
            hours = (df["icetime"] + 18000.0) / 3600.0
            df["shrunk_gsax_60"] = (df["gsax"] / hours).clip(-1.5, 1.5)
            df["shrunk_sv_pct"] = (
                (250.0 * 0.902 + (df["ongoal"] - df["goals"])) / (250.0 + df["ongoal"])
            ).clip(0.84, 0.94)
            df["name_norm"] = df["name"].astype(str).str.strip().str.lower()
            frames.append(df)
        except Exception:
            continue

    if frames:
        out = pd.concat(frames, ignore_index=True)
        out.to_csv(config.MONEYPUCK_GOALIES_CSV, index=False)
        print(f"[moneypuck] Cached {len(out)} goalie GSAx profiles.")
        return out

    if config.MONEYPUCK_GOALIES_CSV.exists():
        try:
            return pd.read_csv(config.MONEYPUCK_GOALIES_CSV)
        except Exception:
            pass
    return pd.DataFrame()
