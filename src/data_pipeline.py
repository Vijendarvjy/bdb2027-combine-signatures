"""Build player-level combine-tracking features and a modeling table."""

from __future__ import annotations

import hashlib
import re
from pathlib import Path

import numpy as np
import pandas as pd

from . import config

PROJECT_ROOT = config.PROJECT_ROOT
RAW_DIR = config.RAW_DIR
PROCESSED_DIR = config.PROCESSED_DIR


def _column_slug(drill_names: list[str]) -> dict[str, str]:
    slugs: dict[str, str] = {}
    used: set[str] = set()
    for drill_name in sorted(drill_names):
        slug = re.sub(r"[^a-z0-9]+", "_", drill_name.lower()).strip("_")
        if slug in used:
            slug = f"{slug}_{hashlib.sha1(drill_name.encode()).hexdigest()[:6]}"
        used.add(slug)
        slugs[drill_name] = slug
    return slugs


def build_player_features(
    tracking_path: Path = RAW_DIR / config.RAW_DATA_FILES["combine_tracking"],
) -> pd.DataFrame:
    """Aggregate player drill attempts into one row per player and draft year."""
    tracking = pd.read_csv(
        tracking_path,
        usecols=config.TRACKING_FEATURE_COLUMNS,
        na_values=["NA"],
        low_memory=False,
    )
    tracking = tracking.loc[
        tracking[config.ENTITY_TYPE_COLUMN].eq(config.PLAYER_ENTITY_VALUE)
    ].copy()
    if tracking.empty:
        raise ValueError(f"No PLAYER tracking rows found in {tracking_path}")

    tracking[config.TIMESTAMP_COLUMN] = pd.to_datetime(
        tracking[config.TIMESTAMP_COLUMN], errors="coerce", utc=True
    )
    if tracking[config.TIMESTAMP_COLUMN].isna().any():
        raise ValueError("Combine tracking contains missing or invalid timestamps")
    tracking = tracking.sort_values(
        [
            config.DRAFT_YEAR_COLUMN,
            config.PLAYER_ID_COLUMN,
            config.DRILL_NAME_COLUMN,
            config.ATTEMPT_COLUMN,
            config.EVENT_ID_COLUMN,
            config.TIMESTAMP_COLUMN,
        ],
        kind="stable",
    )
    group_columns = list(config.TRACE_ATTEMPT_KEY_COLUMNS)
    grouped = tracking.groupby(group_columns, observed=True, sort=False)
    tracking["step_distance"] = np.hypot(
        tracking[config.X_COLUMN] - grouped[config.X_COLUMN].shift(),
        tracking[config.Y_COLUMN] - grouped[config.Y_COLUMN].shift(),
    )
    attempts = tracking.groupby(group_columns, observed=True, sort=False).agg(
        speed_mean=(config.SPEED_COLUMN, "mean"),
        speed_max=(config.SPEED_COLUMN, "max"),
        speed_p90=(config.SPEED_COLUMN, lambda values: values.quantile(0.9)),
        acceleration_mean=(config.ACCELERATION_COLUMN, "mean"),
        acceleration_max=(config.ACCELERATION_COLUMN, "max"),
        tracked_distance=(config.DISTANCE_COLUMN, "sum"),
        xy_path_distance=("step_distance", "sum"),
        duration_seconds=(
            config.TIMESTAMP_COLUMN,
            lambda values: (values.max() - values.min()).total_seconds(),
        ),
        frame_count=(config.SPEED_COLUMN, "size"),
    )

    player_drill = (
        attempts.reset_index()
        .groupby(
            list(config.TRACE_PLAYER_DRILL_KEY_COLUMNS),
            observed=True,
            sort=False,
        )
        .agg(
            **{metric: (metric, "median") for metric in config.TRACE_METRICS},
            attempt_count=(config.EVENT_ID_COLUMN, "nunique"),
        )
    )
    drill_slugs = _column_slug(
        player_drill.index.get_level_values(config.DRILL_NAME_COLUMN)
        .unique()
        .tolist()
    )
    wide_metrics = player_drill[list(config.TRACE_METRICS)].unstack(
        config.DRILL_NAME_COLUMN
    )
    wide_metrics.columns = [
        f"trace_{drill_slugs[drill_name]}_{metric}"
        for metric, drill_name in wide_metrics.columns
    ]
    wide_counts = player_drill["attempt_count"].unstack(config.DRILL_NAME_COLUMN)
    wide_counts.columns = [
        f"trace_{drill_slugs[drill_name]}_attempt_count"
        for drill_name in wide_counts.columns
    ]
    features = pd.concat([wide_metrics, wide_counts], axis=1).reset_index()
    if features.duplicated(list(config.MODEL_KEY_COLUMNS)).any():
        raise ValueError("Player feature aggregation did not produce unique player keys")
    return features


def build_modeling_table(
    player_features: pd.DataFrame,
    raw_dir: Path = RAW_DIR,
) -> pd.DataFrame:
    """Join drill features, combine measurements, player metadata, and outcomes."""
    results = pd.read_csv(
        raw_dir / config.RAW_DATA_FILES["combine_results"], na_values=["NA"]
    )
    players = pd.read_csv(raw_dir / config.RAW_DATA_FILES["players"], na_values=["NA"])
    career = pd.read_csv(
        raw_dir / config.RAW_DATA_FILES["career_successes"], na_values=["NA"]
    )
    key = list(config.MODEL_KEY_COLUMNS)
    for frame in (results, players, career, player_features):
        frame[config.PLAYER_ID_COLUMN] = pd.to_numeric(
            frame[config.PLAYER_ID_COLUMN], errors="raise"
        ).astype("int64")
    for frame in (results, players, player_features):
        frame[config.DRAFT_YEAR_COLUMN] = pd.to_numeric(
            frame[config.DRAFT_YEAR_COLUMN], errors="raise"
        ).astype("int64")
    if results.duplicated(key).any():
        raise ValueError(
            f"{config.RAW_DATA_FILES['combine_results']} has duplicate player keys"
        )
    if (
        players[config.PLAYER_ID_COLUMN].duplicated().any()
        or career[config.PLAYER_ID_COLUMN].duplicated().any()
    ):
        raise ValueError("Player or career outcome files contain duplicate nfl_id rows")

    outcomes = list(config.CAREER_OUTCOME_COLUMNS)
    if career[outcomes].isna().any().any():
        raise ValueError("Career outcome columns contain missing values")
    career[config.PRIMARY_OUTCOME_COLUMN] = career[
        list(config.CAREER_SNAP_COLUMNS)
    ].sum(axis=1, min_count=len(config.CAREER_SNAP_COLUMNS))
    career[config.CAREER_AWARD_OUTCOME_COLUMN] = (
        career[list(config.CAREER_AWARD_COLUMNS)]
        .gt(0)
        .any(axis=1)
        .astype("int8")
    )

    player_columns = list(config.PLAYER_METADATA_COLUMNS)
    table = results.merge(
        players[player_columns],
        on=config.PLAYER_ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    table = table.merge(
        career,
        on=config.PLAYER_ID_COLUMN,
        how="left",
        validate="one_to_one",
    )
    table = table.merge(
        player_features,
        on=key,
        how="left",
        validate="one_to_one",
    )
    if (
        table["display_name"].isna().any()
        or table[config.PRIMARY_OUTCOME_COLUMN].isna().any()
    ):
        raise ValueError("Some combine participants did not match player or outcome data")

    attempt_columns = [
        column
        for column in table.columns
        if column.startswith(config.TRACE_FEATURE_PREFIX)
        and column.endswith(config.TRACE_ATTEMPT_COUNT_SUFFIX)
    ]
    table["tracking_drill_count"] = (
        table[attempt_columns].notna().sum(axis=1).astype("int16")
    )
    return table


def build_first_season_snap_target(
    modeling_table: pd.DataFrame,
    external_dir: Path = config.EXTERNAL_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> pd.DataFrame:
    """Add rookie regular-season snaps from nflverse snap-count files.

    The fixed window is the regular season in a player's draft year. The target
    sums offensive, defensive, and special-teams snaps. Players with a valid
    PFR ID and no snap-count rows receive zero; players without an ID match are
    kept with a missing target so they are excluded from model fitting.
    """
    player_path = external_dir / config.NFLVERSE_PLAYERS_FILE
    if not player_path.exists():
        raise FileNotFoundError(
            f"Missing nflverse player crosswalk: {player_path}"
        )
    crosswalk = pd.read_csv(player_path, usecols=["nfl_id", "pfr_id"])
    crosswalk[config.PLAYER_ID_COLUMN] = pd.to_numeric(
        crosswalk["nfl_id"], errors="coerce"
    )
    crosswalk = crosswalk.dropna(subset=[config.PLAYER_ID_COLUMN])
    crosswalk[config.PLAYER_ID_COLUMN] = crosswalk[
        config.PLAYER_ID_COLUMN
    ].astype("int64")
    crosswalk = crosswalk[[config.PLAYER_ID_COLUMN, "pfr_id"]]
    if crosswalk[config.PLAYER_ID_COLUMN].duplicated().any():
        raise ValueError("nflverse player crosswalk has duplicate NFL IDs")

    annual_frames = []
    snap_columns = [
        "game_id",
        "season",
        "game_type",
        "pfr_player_id",
        "team",
        "offense_snaps",
        "offense_pct",
        "defense_snaps",
        "defense_pct",
        "st_snaps",
        "st_pct",
    ]
    years = sorted(modeling_table[config.DRAFT_YEAR_COLUMN].dropna().unique())
    for year in years:
        snap_path = external_dir / config.NFLVERSE_SNAP_COUNTS_FILE_TEMPLATE.format(
            year=int(year)
        )
        if not snap_path.exists():
            raise FileNotFoundError(f"Missing nflverse snap-count file: {snap_path}")
        snaps = pd.read_csv(snap_path, usecols=snap_columns)
        snaps = snaps.loc[
            snaps["season"].eq(year) & snaps["game_type"].eq("REG")
        ].copy()
        snaps = snaps.dropna(subset=["pfr_player_id"])
        phase_columns = ["offense_snaps", "defense_snaps", "st_snaps"]
        pct_columns = ["offense_pct", "defense_pct", "st_pct"]
        snaps[phase_columns + pct_columns] = snaps[phase_columns + pct_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        if snaps[phase_columns].lt(0).any().any():
            raise ValueError(f"Negative snap counts found in {snap_path}")
        snaps[config.FIRST_SEASON_SNAP_TARGET_COLUMN] = snaps[
            phase_columns
        ].fillna(0).sum(axis=1)
        annual_frames.append(
            snaps.groupby("pfr_player_id", as_index=False)[
                config.FIRST_SEASON_SNAP_TARGET_COLUMN
            ].sum().rename(columns={"pfr_player_id": "pfr_id"}).assign(
                **{config.DRAFT_YEAR_COLUMN: int(year)}
            )
        )
    annual_snaps = pd.concat(annual_frames, ignore_index=True)
    target = modeling_table[
        [config.PLAYER_ID_COLUMN, config.DRAFT_YEAR_COLUMN]
    ].merge(
        crosswalk,
        on=config.PLAYER_ID_COLUMN,
        how="left",
        validate="one_to_one",
    ).merge(
        annual_snaps,
        on=["pfr_id", config.DRAFT_YEAR_COLUMN],
        how="left",
        validate="many_to_one",
    )
    has_player_match = target["pfr_id"].notna()
    target.loc[has_player_match, config.FIRST_SEASON_SNAP_TARGET_COLUMN] = target.loc[
        has_player_match, config.FIRST_SEASON_SNAP_TARGET_COLUMN
    ].fillna(0)
    result = modeling_table.merge(
        target[
            [
                config.PLAYER_ID_COLUMN,
                config.DRAFT_YEAR_COLUMN,
                config.FIRST_SEASON_SNAP_TARGET_COLUMN,
            ]
        ],
        on=[config.PLAYER_ID_COLUMN, config.DRAFT_YEAR_COLUMN],
        how="left",
        validate="one_to_one",
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    result.to_parquet(
        processed_dir / config.PROCESSED_DATA_FILES["first_season_modeling_table"],
        index=False,
    )
    return result


def build_historical_first_season_modeling_table(
    external_dir: Path = config.EXTERNAL_DIR,
    processed_dir: Path = PROCESSED_DIR,
    first_year: int = 2013,
    last_year: int = 2025,
) -> pd.DataFrame:
    """Build an expanded combine-only table with one-season snap outcomes.

    Historical combine tests come from nflverse/PFR. The cohort year is the
    combine season; the target is that year's regular-season snaps. This
    supports a time-ordered evaluation without inventing tracking features for
    older cohorts.
    """
    combine_path = external_dir / config.NFLVERSE_COMBINE_FILE
    if not combine_path.exists():
        raise FileNotFoundError(f"Missing nflverse combine file: {combine_path}")
    combine = pd.read_csv(combine_path)
    combine["season"] = pd.to_numeric(combine["season"], errors="coerce")
    combine["draft_year"] = pd.to_numeric(combine["draft_year"], errors="coerce")
    combine = combine.loc[
        combine["season"].between(first_year, last_year)
        & combine["pfr_id"].notna()
        & (combine["draft_year"].isna() | combine["draft_year"].eq(combine["season"]))
    ].copy()
    position_map = {
        "CB": "DB",
        "S": "DB",
        "SAF": "DB",
        "DB": "DB",
        "DE": "DL",
        "DT": "DL",
        "DL": "DL",
        "EDGE": "DL",
        "OT": "OL",
        "OG": "OL",
        "G": "OL",
        "C": "OL",
        "OL": "OL",
        "TE": "TE",
        "WR": "WR",
    }
    combine[config.COMBINE_POSITION_COLUMN] = combine["pos"].map(position_map)
    combine = combine.dropna(subset=[config.COMBINE_POSITION_COLUMN])
    combine["season"] = combine["season"].astype("int64")
    if combine.duplicated(["pfr_id", "season"]).any():
        raise ValueError("Historical combine data has duplicate player-season rows")

    players_path = external_dir / config.NFLVERSE_PLAYERS_FILE
    players = pd.read_csv(
        players_path,
        usecols=[
            "pfr_id", "gsis_id", "birth_date",
            "college_name", "college_conference",
        ],
    ).dropna(subset=["pfr_id"])
    if players["pfr_id"].duplicated().any():
        raise ValueError("nflverse player crosswalk has duplicate PFR IDs")
    combine = combine.merge(players, on="pfr_id", how="left", validate="many_to_one")

    birth_date = pd.to_datetime(combine["birth_date"], errors="coerce", utc=True)
    cohort_date = pd.to_datetime(combine["season"].astype(str) + "-01-01", utc=True)
    combine["age_at_combine"] = (cohort_date - birth_date).dt.days / 365.2425

    def normalized_college(value: object) -> str:
        return re.sub(r"[^a-z0-9]", "", str(value).lower()) if pd.notna(value) else ""

    def school_matches_crosswalk(school: object, colleges: object) -> bool:
        school_key = normalized_college(school)
        college_keys = {
            normalized_college(value)
            for value in str(colleges).split(";")
            if normalized_college(value)
        }
        return bool(school_key and school_key in college_keys)

    school_match = pd.Series(
        [
            school_matches_crosswalk(school, colleges)
            for school, colleges in zip(combine["school"], combine["college_name"])
        ],
        index=combine.index,
    )
    # A few PFR IDs resolve to unrelated older players in the current crosswalk.
    # Do not use their contradictory birth dates or college conferences.
    invalid_age = (combine["age_at_combine"] < 18) | (
        (combine["age_at_combine"] > 30) & ~school_match
    )
    combine.loc[invalid_age, "age_at_combine"] = np.nan
    combine.loc[~school_match, "college_conference"] = np.nan
    height_parts = combine["ht"].astype("string").str.extract(
        r"^\s*(\d+)\s*[-']\s*(\d+)\s*$"
    )
    combine[config.COMBINE_HEIGHT_COLUMN] = (
        pd.to_numeric(height_parts[0], errors="coerce") * 12
        + pd.to_numeric(height_parts[1], errors="coerce")
    )
    combine[config.COMBINE_WEIGHT_COLUMN] = pd.to_numeric(
        combine["wt"], errors="coerce"
    )
    for source, destination in (
        ("forty", config.FORTY_YARD_TIME_COLUMN),
        ("bench", config.BENCH_REPS_COLUMN),
        ("vertical", config.VERTICAL_JUMP_COLUMN),
        ("broad_jump", config.BROAD_JUMP_COLUMN),
        ("cone", config.THREE_CONE_TIME_COLUMN),
        ("shuttle", config.SHORT_SHUTTLE_TIME_COLUMN),
    ):
        combine[destination] = pd.to_numeric(combine[source], errors="coerce")

    annual_frames = []
    depth_chart_frames = []
    team_context_frames = []
    snap_columns = [
        "game_id",
        "pfr_game_id",
        "season",
        "game_type",
        "pfr_player_id",
        "position",
        "team",
        "offense_snaps",
        "offense_pct",
        "defense_snaps",
        "defense_pct",
        "st_snaps",
        "st_pct",
    ]
    for year in range(first_year, last_year + 1):
        snap_path = external_dir / config.NFLVERSE_SNAP_COUNTS_FILE_TEMPLATE.format(
            year=year
        )
        if not snap_path.exists():
            raise FileNotFoundError(f"Missing nflverse snap-count file: {snap_path}")
        snaps = pd.read_csv(snap_path, usecols=snap_columns)
        snaps = snaps.loc[
            snaps["season"].eq(year) & snaps["game_type"].eq("REG")
        ].dropna(subset=["pfr_player_id"]).copy()
        game_dates = pd.to_datetime(
            snaps["pfr_game_id"].astype("string").str.extract(r"^(\d{8})")[0],
            format="%Y%m%d",
            errors="coerce",
            utc=True,
        )
        if game_dates.isna().any():
            raise ValueError(f"Could not parse regular-season kickoff dates in {snap_path}")
        season_start = game_dates.min()
        phase_columns = ["offense_snaps", "defense_snaps", "st_snaps"]
        pct_columns = ["offense_pct", "defense_pct", "st_pct"]
        snaps[phase_columns + pct_columns] = snaps[phase_columns + pct_columns].apply(
            pd.to_numeric, errors="coerce"
        )
        if snaps[phase_columns].lt(0).any().any():
            raise ValueError(f"Negative snap counts found in {snap_path}")
        snaps[config.FIRST_SEASON_SNAP_TARGET_COLUMN] = snaps[
            phase_columns
        ].fillna(0).sum(axis=1)
        yearly = snaps.groupby("pfr_player_id", as_index=False)[
            config.FIRST_SEASON_SNAP_TARGET_COLUMN
        ].sum().rename(columns={"pfr_player_id": "pfr_id"})
        team_games = snaps[["team", "game_id"]].drop_duplicates().groupby("team")[
            "game_id"
        ].nunique()
        player_team = snaps.groupby(["pfr_player_id", "team"], as_index=False)[
            pct_columns
        ].sum()
        player_team["team_games"] = player_team["team"].map(team_games)
        player_team["team_phase_share"] = player_team[pct_columns].sum(axis=1).div(
            player_team["team_games"].replace(0, np.nan)
        )
        shares = player_team.groupby("pfr_player_id", as_index=False)[
            "team_phase_share"
        ].sum().rename(
            columns={
                "pfr_player_id": "pfr_id",
                "team_phase_share": "first_season_snap_share",
            }
        )
        yearly = yearly.merge(shares, on="pfr_id", how="left", validate="one_to_one")
        annual_frames.append(yearly.assign(season=year))

        context_position_map = {
            **position_map,
            "LB": "DL",
            "ILB": "DL",
            "OLB": "DL",
            "MLB": "DL",
            "NT": "DL",
        }
        incumbent_rows = snaps.copy()
        incumbent_rows["combine_position"] = incumbent_rows["position"].map(
            context_position_map
        )
        incumbent_rows = incumbent_rows.dropna(subset=["combine_position", "team"])
        incumbent_players = incumbent_rows.groupby(
            ["team", "combine_position", "pfr_player_id"], as_index=False
        )[config.FIRST_SEASON_SNAP_TARGET_COLUMN].sum()
        context_rows = []
        for (team, group), incumbents in incumbent_players.groupby(
            ["team", "combine_position"], sort=False
        ):
            total = incumbents[config.FIRST_SEASON_SNAP_TARGET_COLUMN].sum()
            if total <= 0:
                continue
            ordered = incumbents[config.FIRST_SEASON_SNAP_TARGET_COLUMN].sort_values(
                ascending=False
            )
            context_rows.append(
                {
                    "season": year + 1,
                    "snap_team": team,
                    "combine_position": group,
                    "prior_team_position_snap_volume": total,
                    "prior_team_position_top1_share": ordered.iloc[:1].sum() / total,
                    "prior_team_position_top3_share": ordered.iloc[:3].sum() / total,
                    "prior_team_position_incumbents_100_snaps": int(
                        incumbents[config.FIRST_SEASON_SNAP_TARGET_COLUMN].ge(100).sum()
                    ),
                }
            )
        if context_rows:
            team_context_frames.append(pd.DataFrame(context_rows))

        chart_path = external_dir / config.NFLVERSE_DEPTH_CHARTS_FILE_TEMPLATE.format(
            year=year
        )
        if chart_path.exists():
            charts = pd.read_csv(chart_path, low_memory=False)
            required_chart_columns = {
                "dt", "team", "gsis_id", "pos_rank", "pos_abb"
            }
            missing_chart_columns = required_chart_columns.difference(charts.columns)
            if missing_chart_columns:
                raise ValueError(
                    f"Depth chart file {chart_path} lacks timestamped-schema fields: "
                    f"{sorted(missing_chart_columns)}. Undated weekly archives cannot be used."
                )
            if "season" in charts:
                charts = charts.loc[pd.to_numeric(charts["season"], errors="coerce").eq(year)].copy()
            charts["dt"] = pd.to_datetime(charts["dt"], errors="coerce", utc=True)
            charts["pos_rank"] = pd.to_numeric(charts["pos_rank"], errors="coerce")
            charts = charts.dropna(subset=["dt", "team", "gsis_id", "pos_rank"])
            # Use a conservative date cutoff: before the first regular-season game date.
            charts = charts.loc[charts["dt"].lt(season_start)].copy()
            latest_team_snapshot = charts.groupby("team")["dt"].transform("max")
            charts = charts.loc[charts["dt"].eq(latest_team_snapshot)].copy()
            player_ids = players[["gsis_id", "pfr_id"]].dropna().drop_duplicates()
            player_ids = player_ids.loc[~player_ids["gsis_id"].duplicated(keep=False)]
            charts = charts.merge(player_ids, on="gsis_id", how="inner", validate="many_to_one")
            chart_features = charts.groupby("pfr_id", as_index=False).agg(
                preseason_depth_chart_rank=("pos_rank", "min"),
                preseason_depth_chart_position=("pos_abb", "first"),
                preseason_depth_chart_team=("team", "first"),
                preseason_depth_chart_snapshot_at=("dt", "max"),
            )
            chart_features["season"] = year
            depth_chart_frames.append(chart_features)
    annual_snaps = pd.concat(annual_frames, ignore_index=True)
    if team_context_frames:
        team_context = pd.concat(team_context_frames, ignore_index=True)
        team_codes = {
            "Arizona Cardinals": "ARI", "Atlanta Falcons": "ATL",
            "Baltimore Ravens": "BAL", "Buffalo Bills": "BUF",
            "Carolina Panthers": "CAR", "Chicago Bears": "CHI",
            "Cincinnati Bengals": "CIN", "Cleveland Browns": "CLE",
            "Dallas Cowboys": "DAL", "Denver Broncos": "DEN",
            "Detroit Lions": "DET", "Green Bay Packers": "GB",
            "Houston Texans": "HOU", "Indianapolis Colts": "IND",
            "Jacksonville Jaguars": "JAX", "Kansas City Chiefs": "KC",
            "Miami Dolphins": "MIA", "Minnesota Vikings": "MIN",
            "New England Patriots": "NE", "New Orleans Saints": "NO",
            "New York Giants": "NYG", "New York Jets": "NYJ",
            "Oakland Raiders": "OAK", "Las Vegas Raiders": "LV",
            "Philadelphia Eagles": "PHI", "Pittsburgh Steelers": "PIT",
            "San Diego Chargers": "SD", "Los Angeles Chargers": "LAC",
            "San Francisco 49ers": "SF", "Seattle Seahawks": "SEA",
            "St. Louis Rams": "STL", "Los Angeles Rams": "LA",
            "Tampa Bay Buccaneers": "TB", "Tennessee Titans": "TEN",
            "Washington Redskins": "WAS", "Washington Football Team": "WAS",
            "Washington Commanders": "WAS",
        }
        combine["_draft_team_code"] = combine["draft_team"].map(team_codes)
        # Match the draft-year franchise name to its prior-season snap abbreviation.
        combine.loc[
            combine["season"].eq(2017) & combine["_draft_team_code"].eq("LA"),
            "_draft_team_code",
        ] = "STL"
        combine.loc[
            combine["season"].eq(2017) & combine["_draft_team_code"].eq("LAC"),
            "_draft_team_code",
        ] = "SD"
        combine.loc[
            combine["season"].eq(2020) & combine["_draft_team_code"].eq("LV"),
            "_draft_team_code",
        ] = "OAK"
        combine = combine.merge(
            team_context,
            left_on=["season", "_draft_team_code", config.COMBINE_POSITION_COLUMN],
            right_on=["season", "snap_team", "combine_position"],
            how="left",
            validate="many_to_one",
        ).drop(columns=["_draft_team_code", "snap_team"])
    if depth_chart_frames:
        annual_depth_chart = pd.concat(depth_chart_frames, ignore_index=True)
        annual_snaps = annual_snaps.merge(
            annual_depth_chart,
            on=["pfr_id", "season"],
            how="left",
            validate="one_to_one",
        )
    combine = combine.merge(
        annual_snaps,
        on=["pfr_id", "season"],
        how="left",
        validate="one_to_one",
    )
    combine[config.FIRST_SEASON_SNAP_TARGET_COLUMN] = combine[
        config.FIRST_SEASON_SNAP_TARGET_COLUMN
    ].fillna(0)
    combine["first_season_snap_share"] = combine["first_season_snap_share"].fillna(0)
    for column in (
        "preseason_depth_chart_rank",
        "preseason_depth_chart_position",
        "preseason_depth_chart_team",
        "preseason_depth_chart_snapshot_at",
    ):
        if column not in combine:
            combine[column] = np.nan
    combine["drafted"] = combine["draft_ovr"].notna().astype("int8")
    combine = combine.rename(
        columns={
            "season": config.DRAFT_YEAR_COLUMN,
            "draft_year": "player_draft_year",
            "pfr_id": config.PLAYER_ID_COLUMN,
            "player_name": config.PLAYER_NAME_COLUMN,
            "pos": config.NFL_POSITION_COLUMN,
            "school": "college",
            "draft_round": "draft_round",
            "draft_ovr": "draft_overall_pick",
        }
    )
    processed_dir.mkdir(parents=True, exist_ok=True)
    combine.to_parquet(
        processed_dir
        / config.PROCESSED_DATA_FILES["historical_first_season_modeling_table"],
        index=False,
    )
    return combine


def build_processed_data(
    raw_dir: Path = RAW_DIR,
    processed_dir: Path = PROCESSED_DIR,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and write the player feature and merged modeling Parquet files."""
    features = build_player_features(raw_dir / config.RAW_DATA_FILES["combine_tracking"])
    table = build_modeling_table(features, raw_dir=raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    features.to_parquet(
        processed_dir / config.PROCESSED_DATA_FILES["player_features"],
        index=False,
    )
    table.to_parquet(
        processed_dir / config.PROCESSED_DATA_FILES["modeling_table"],
        index=False,
    )
    return features, table
