from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any, Dict, List, Set, Tuple
from zoneinfo import ZoneInfo

import pandas as pd

import config
import espn_client

ET_ZONE = ZoneInfo(config.TZ_ET)

GAME_COLUMNS = [
    "game_id",
    "season",
    "season_type",
    "game_date_et",
    "commence_time_utc",
    "commence_time_ct",
    "game_state",
    "status_desc",
    "home_team",
    "away_team",
    "home_team_id",
    "away_team_id",
    "home_probable_goalie",
    "home_probable_goalie_id",
    "home_probable_status",
    "away_probable_goalie",
    "away_probable_goalie_id",
    "away_probable_status",
    "home_score",
    "away_score",
    "home_reg_goals",
    "away_reg_goals",
    "home_real_goals",
    "away_real_goals",
    "is_ot",
    "is_so",
    "is_ot_so",
    "home_winner",
    "odds_provider",
    "home_ml",
    "away_ml",
    "home_spread",
    "away_spread",
    "home_spread_odds",
    "away_spread_odds",
    "total_line",
    "over_odds",
    "under_odds",
    "boxscore_loaded",
    "home_sog",
    "away_sog",
    "home_pp_goals",
    "away_pp_goals",
    "home_pp_opps",
    "away_pp_opps",
    "home_sh_goals",
    "away_sh_goals",
    "home_pim",
    "away_pim",
    "home_penalties",
    "away_penalties",
    "home_hits",
    "away_hits",
    "home_blocked_shots",
    "away_blocked_shots",
    "home_takeaways",
    "away_takeaways",
    "home_giveaways",
    "away_giveaways",
    "home_fo_won",
    "away_fo_won",
    "home_fo_pct",
    "away_fo_pct",
]

PLAYER_COLUMNS = [
    "game_id",
    "season",
    "game_date_et",
    "team",
    "opponent",
    "home_away",
    "athlete_id",
    "player_name",
    "position",
    "stat_group",
    "is_goalie",
    "starter",
    "toi_min",
    "goals",
    "assists",
    "points",
    "sog",
    "plus_minus",
    "blocked_shots",
    "hits",
    "pim",
    "pp_toi_min",
    "sh_toi_min",
    "goalie_sa",
    "goalie_ga",
    "goalie_saves",
    "goalie_sv_pct",
]

GOALIE_COLUMNS = [
    "game_id",
    "season",
    "game_date_et",
    "team",
    "opponent",
    "home_away",
    "athlete_id",
    "player_name",
    "starter",
    "toi_min",
    "goalie_sa",
    "goalie_ga",
    "goalie_saves",
    "goalie_sv_pct",
]

STR_GAME_COLS = (
    "game_id",
    "game_date_et",
    "commence_time_utc",
    "commence_time_ct",
    "game_state",
    "status_desc",
    "home_team",
    "away_team",
    "home_team_id",
    "away_team_id",
    "home_probable_goalie",
    "home_probable_goalie_id",
    "home_probable_status",
    "away_probable_goalie",
    "away_probable_goalie_id",
    "away_probable_status",
    "odds_provider",
)

SHOOTOUT_GOAL_KEYS = (
    "is_ot",
    "is_so",
    "is_ot_so",
    "home_reg_goals",
    "away_reg_goals",
    "home_real_goals",
    "away_real_goals",
)


def today_et_str() -> str:
    return datetime.now(ET_ZONE).strftime("%Y-%m-%d")


def tomorrow_et_str(base_date_et: str | None = None) -> str:
    if base_date_et:
        d0 = datetime.strptime(base_date_et, "%Y-%m-%d").date()
    else:
        d0 = datetime.now(ET_ZONE).date()
    return (d0 + timedelta(days=1)).strftime("%Y-%m-%d")


def _load_existing_games() -> pd.DataFrame:
    if not config.GAMES_CSV.exists():
        return pd.DataFrame(columns=GAME_COLUMNS)
    try:
        df = pd.read_csv(
            config.GAMES_CSV,
            dtype={
                "game_id": str,
                "home_team_id": str,
                "away_team_id": str,
                "home_probable_goalie_id": str,
                "away_probable_goalie_id": str,
            },
        )
        for col in GAME_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        for col in STR_GAME_COLS:
            df[col] = df[col].apply(espn_client.clean_str)
        return df[GAME_COLUMNS].copy()
    except Exception:
        return pd.DataFrame(columns=GAME_COLUMNS)


def _load_existing_player_logs() -> pd.DataFrame:
    if not config.PLAYER_LOGS_CSV.exists():
        return pd.DataFrame(columns=PLAYER_COLUMNS)
    try:
        df = pd.read_csv(
            config.PLAYER_LOGS_CSV, dtype={"game_id": str, "athlete_id": str}
        )
        for col in PLAYER_COLUMNS:
            if col not in df.columns:
                df[col] = pd.NA
        return df[PLAYER_COLUMNS].copy()
    except Exception:
        return pd.DataFrame(columns=PLAYER_COLUMNS)


def _load_existing_goalie_logs(existing_players: pd.DataFrame) -> pd.DataFrame:
    if config.GOALIE_LOGS_CSV.exists():
        try:
            df = pd.read_csv(
                config.GOALIE_LOGS_CSV, dtype={"game_id": str, "athlete_id": str}
            )
            for col in GOALIE_COLUMNS:
                if col not in df.columns:
                    df[col] = pd.NA
            return df[GOALIE_COLUMNS].copy()
        except Exception:
            pass

    if existing_players is not None and not existing_players.empty:
        g = existing_players[
            pd.to_numeric(existing_players["is_goalie"], errors="coerce").fillna(0) == 1
        ].copy()
        if not g.empty:
            for col in GOALIE_COLUMNS:
                if col not in g.columns:
                    g[col] = pd.NA
            return g[GOALIE_COLUMNS].copy()

    return pd.DataFrame(columns=GOALIE_COLUMNS)


def _build_dates_to_fetch(existing_games: pd.DataFrame) -> List[str]:
    today_et = datetime.now(ET_ZONE).date()
    tomorrow_str = (today_et + timedelta(days=1)).strftime("%Y-%m-%d")

    all_expected_dates: List[str] = []
    for _, (start_str, end_str) in sorted(config.SEASON_WINDOWS.items()):
        bound_end = end_str if end_str is not None else tomorrow_str
        if bound_end > tomorrow_str:
            bound_end = tomorrow_str
        if start_str <= bound_end:
            all_expected_dates.extend(espn_client.date_range_yyyymmdd(start_str, bound_end))

    if existing_games.empty:
        return all_expected_dates

    lookback_start = (
        today_et - timedelta(days=config.INGEST_REFRESH_LOOKBACK_DAYS)
    ).strftime("%Y-%m-%d")
    refresh_dates = set(espn_client.date_range_yyyymmdd(lookback_start, tomorrow_str))

    recent_cutoff = (today_et - timedelta(days=14)).strftime("%Y-%m-%d")
    unfinished_mask = (
        existing_games["game_state"].isin(["pre", "in"])
        & (existing_games["game_date_et"].astype(str) >= recent_cutoff)
    )
    for d in existing_games.loc[unfinished_mask, "game_date_et"].dropna().astype(str):
        d_clean = espn_client.clean_str(d)
        if len(d_clean) == 10:
            refresh_dates.add(d_clean.replace("-", ""))

    covered_seasons = set(existing_games["season"].dropna().astype(int).tolist())
    max_existing_date = str(existing_games["game_date_et"].dropna().max() or "")
    missing_dates: Set[str] = set()

    for season_year, (start_str, end_str) in sorted(config.SEASON_WINDOWS.items()):
        bound_end = end_str if end_str is not None else tomorrow_str
        if bound_end > tomorrow_str:
            bound_end = tomorrow_str
        if season_year not in covered_seasons:
            missing_dates.update(espn_client.date_range_yyyymmdd(start_str, bound_end))
        elif max_existing_date and season_year == config.CURRENT_SEASON:
            gap_start = max(start_str, max_existing_date)
            if gap_start <= bound_end:
                missing_dates.update(espn_client.date_range_yyyymmdd(gap_start, bound_end))

    return sorted(refresh_dates | missing_dates)


def run_ingest(force_full: bool = False) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Synchronize real historical (2023-present) and live ESPN NHL data into:
      - data/nhl_games.csv
      - data/player_gamelogs_2026.csv (season >= 2026 skaters & goalies)
      - data/goalie_gamelogs.csv (all seasons 2024-2027 goalie starts for causal training)
      - data/odds_cache.csv
    """
    config.ensure_directories()

    existing_games = (
        pd.DataFrame(columns=GAME_COLUMNS) if force_full else _load_existing_games()
    )
    existing_players = (
        pd.DataFrame(columns=PLAYER_COLUMNS)
        if force_full
        else _load_existing_player_logs()
    )
    existing_goalies = (
        pd.DataFrame(columns=GOALIE_COLUMNS)
        if force_full
        else _load_existing_goalie_logs(existing_players)
    )
    odds_cache = espn_client.load_odds_cache()

    dates_to_fetch = _build_dates_to_fetch(existing_games)
    print(f"[ingest] Fetching {len(dates_to_fetch)} scoreboard date(s) from ESPN...")
    scoreboards = espn_client.fetch_scoreboards_parallel(dates_to_fetch)

    games_map: Dict[str, Dict[str, Any]] = {}
    if not existing_games.empty:
        for _, row in existing_games.iterrows():
            gid = espn_client.clean_str(row["game_id"])
            if gid:
                games_map[gid] = row.to_dict()

    for _, payload in sorted(scoreboards.items()):
        for event in payload.get("events") or []:
            parsed = espn_client.parse_scoreboard_event(event)
            if not parsed or not parsed.get("game_id"):
                continue
            gid = str(parsed["game_id"])

            prior = games_map.get(gid, {})
            merged_row = dict(prior)
            odds_keys = {
                "odds_provider",
                "home_ml",
                "away_ml",
                "home_spread",
                "away_spread",
                "home_spread_odds",
                "away_spread_odds",
                "total_line",
                "over_odds",
                "under_odds",
            }
            probable_keys = {
                "home_probable_goalie",
                "home_probable_goalie_id",
                "home_probable_status",
                "away_probable_goalie",
                "away_probable_goalie_id",
                "away_probable_status",
            }

            preserve_verified_so = (
                str(prior.get("game_state") or "") == "post"
                and str(parsed.get("game_state") or "") == "post"
                and (espn_client.safe_int(prior.get("boxscore_loaded")) or 0) == 1
                and (espn_client.safe_int(prior.get("is_so")) or 0) == 1
                and (espn_client.safe_int(parsed.get("is_so")) or 0) == 0
                and espn_client.safe_int(prior.get("home_score")) == espn_client.safe_int(parsed.get("home_score"))
                and espn_client.safe_int(prior.get("away_score")) == espn_client.safe_int(parsed.get("away_score"))
            )

            for k, v in parsed.items():
                if k in odds_keys:
                    continue
                if k in probable_keys:
                    if v:
                        merged_row[k] = v
                    continue
                if preserve_verified_so and k in SHOOTOUT_GOAL_KEYS:
                    continue
                merged_row[k] = v

            fresh_odds = {k: parsed.get(k) for k in odds_keys}
            sticky = espn_client.update_odds_cache(
                odds_cache,
                gid,
                str(parsed["game_state"]),
                fresh_odds,
                home_team=str(parsed["home_team"]),
                away_team=str(parsed["away_team"]),
            )
            merged_row.update(sticky)

            if espn_client.safe_int(merged_row.get("boxscore_loaded")) is None:
                merged_row["boxscore_loaded"] = 0

            games_map[gid] = merged_row

    logged_player_game_ids: Set[str] = set()
    if not existing_players.empty:
        logged_player_game_ids = set(
            existing_players["game_id"].dropna().astype(str).unique()
        )

    logged_goalie_game_ids: Set[str] = set()
    if not existing_goalies.empty:
        logged_goalie_game_ids = set(
            existing_goalies["game_id"].dropna().astype(str).unique()
        )

    today_str = today_et_str()
    tomorrow_str = tomorrow_et_str(today_str)

    summaries_needed: List[str] = []
    for gid, row in games_map.items():
        state = espn_client.clean_str(row.get("game_state") or "pre").lower()
        status_desc = espn_client.clean_str(row.get("status_desc")).lower()
        if "postponed" in status_desc or "cancel" in status_desc:
            continue

        season_val = espn_client.safe_int(row.get("season")) or 0
        box_loaded = espn_client.safe_int(row.get("boxscore_loaded")) or 0
        gdate = espn_client.clean_str(row.get("game_date_et"))

        if state == "post":
            needs_box = box_loaded != 1
            needs_players = (season_val >= 2026) and (gid not in logged_player_game_ids)
            needs_goalies = (season_val >= 2024) and (gid not in logged_goalie_game_ids)
            if needs_box or needs_players or needs_goalies:
                summaries_needed.append(gid)
        elif state == "pre" and today_str <= gdate <= tomorrow_str:
            h_prob = espn_client.clean_str(row.get("home_probable_goalie"))
            a_prob = espn_client.clean_str(row.get("away_probable_goalie"))
            missing_prob = not (h_prob and a_prob)
            if gdate == today_str or espn_client.odds_incomplete(row) or missing_prob:
                summaries_needed.append(gid)

    print(
        f"[ingest] Fetching {len(summaries_needed)} ESPN game summaries (boxscores, goalies & pickcenter)..."
    )
    summaries = espn_client.fetch_summaries_parallel(summaries_needed)

    new_player_rows: List[Dict[str, Any]] = []
    updated_player_gids: Set[str] = set()
    new_goalie_rows: List[Dict[str, Any]] = []
    updated_goalie_gids: Set[str] = set()

    for gid, summary in summaries.items():
        row = games_map.get(gid)
        if not row:
            continue
        parsed_sum, p_rows = espn_client.parse_summary_boxscore_and_odds(summary, row)

        pick_odds = parsed_sum.get("odds") or {}
        if any(
            pick_odds.get(k) is not None
            for k in ("home_ml", "away_ml", "home_spread", "total_line")
        ):
            merged_odds = espn_client.update_odds_cache(
                odds_cache,
                gid,
                str(row.get("game_state") or "pre"),
                pick_odds,
                home_team=str(row.get("home_team") or ""),
                away_team=str(row.get("away_team") or ""),
            )
            row.update(merged_odds)

        prob_dict = parsed_sum.get("probables") or {}
        for k, v in prob_dict.items():
            if v:
                row[k] = v

        if str(row.get("game_state")) == "post":
            stats_dict = parsed_sum.get("stats") or {}
            row.update(stats_dict)

            season_val = espn_client.safe_int(row.get("season")) or 0
            if p_rows:
                g_only = [r for r in p_rows if int(r.get("is_goalie", 0)) == 1]
                if g_only:
                    new_goalie_rows.extend(g_only)
                    updated_goalie_gids.add(gid)
                if season_val >= 2026:
                    new_player_rows.extend(p_rows)
                    updated_player_gids.add(gid)

        games_map[gid] = row

    espn_client.save_odds_cache(odds_cache)

    games_df = pd.DataFrame(list(games_map.values()))
    for col in GAME_COLUMNS:
        if col not in games_df.columns:
            games_df[col] = pd.NA
    games_df = games_df[GAME_COLUMNS].copy()
    games_df = games_df.drop_duplicates(subset=["game_id"], keep="last")
    games_df = games_df.sort_values(
        by=["game_date_et", "commence_time_utc", "game_id"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
    games_df.to_csv(config.GAMES_CSV, index=False)

    if new_player_rows:
        new_p_df = pd.DataFrame(new_player_rows)[PLAYER_COLUMNS]
        if not existing_players.empty:
            existing_players = existing_players[
                ~existing_players["game_id"].astype(str).isin(updated_player_gids)
            ].copy()
            players_df = pd.concat([existing_players, new_p_df], ignore_index=True)
        else:
            players_df = new_p_df
    else:
        players_df = existing_players.copy()

    if not players_df.empty:
        players_df = players_df.drop_duplicates(
            subset=["game_id", "team", "athlete_id"], keep="last"
        )
        players_df = players_df.sort_values(
            by=["game_date_et", "game_id", "team", "is_goalie", "toi_min"],
            ascending=[True, True, True, True, False],
        ).reset_index(drop=True)
        players_df.to_csv(config.PLAYER_LOGS_CSV, index=False)
    else:
        pd.DataFrame(columns=PLAYER_COLUMNS).to_csv(
            config.PLAYER_LOGS_CSV, index=False
        )

    if new_goalie_rows:
        new_g_df = pd.DataFrame(new_goalie_rows)[GOALIE_COLUMNS]
        if not existing_goalies.empty:
            existing_goalies = existing_goalies[
                ~existing_goalies["game_id"].astype(str).isin(updated_goalie_gids)
            ].copy()
            goalies_df = pd.concat([existing_goalies, new_g_df], ignore_index=True)
        else:
            goalies_df = new_g_df
    else:
        goalies_df = existing_goalies.copy()

    if not goalies_df.empty:
        goalies_df = goalies_df.drop_duplicates(
            subset=["game_id", "team", "athlete_id"], keep="last"
        )
        goalies_df = goalies_df.sort_values(
            by=["game_date_et", "game_id", "team", "toi_min"],
            ascending=[True, True, True, False],
        ).reset_index(drop=True)
        goalies_df.to_csv(config.GOALIE_LOGS_CSV, index=False)
    else:
        pd.DataFrame(columns=GOALIE_COLUMNS).to_csv(
            config.GOALIE_LOGS_CSV, index=False
        )

    post_count = int((games_df["game_state"] == "post").sum()) if not games_df.empty else 0
    print(
        f"[ingest] Complete: {len(games_df)} total games ({post_count} final), "
        f"{len(players_df)} player rows, {len(goalies_df)} historical goalie rows."
    )
    return games_df, players_df


if __name__ == "__main__":
    run_ingest()
