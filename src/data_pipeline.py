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
