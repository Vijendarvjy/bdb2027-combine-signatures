"""Reusable analysis steps called by the project notebooks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from . import config

COMBINE_MEASUREMENTS = list(config.COMBINE_MEASUREMENT_COLUMNS)
TARGET = config.PRIMARY_OUTCOME_COLUMN


def explore_traces(raw_dir: Path, figures_dir: Path) -> pd.DataFrame:
    """Summarize combine drills and save a raw-versus-smoothed trace plot."""
    tracking = pd.read_csv(
        raw_dir / config.RAW_DATA_FILES["combine_tracking"],
        usecols=config.TRACE_PLOT_COLUMNS,
        na_values=["NA"],
        low_memory=False,
    )
    tracking = tracking.loc[
        tracking[config.ENTITY_TYPE_COLUMN].eq(config.PLAYER_ENTITY_VALUE)
    ].copy()
    summary = (
        tracking.groupby(config.DRILL_NAME_COLUMN, observed=True)
        .agg(
            track_rows=(config.PLAYER_ID_COLUMN, "size"),
            players=(config.PLAYER_ID_COLUMN, "nunique"),
        )
        .sort_values("track_rows", ascending=False)
        .reset_index()
    )

    dash = tracking.loc[
        tracking[config.DRILL_NAME_COLUMN].eq(config.FORTY_YARD_DASH_DRILL)
    ]
    if dash.empty:
        raise ValueError(
            f"No {config.FORTY_YARD_DASH_DRILL} player traces found"
        )
    event = dash[
        [
            config.PLAYER_ID_COLUMN,
            config.ATTEMPT_COLUMN,
            config.EVENT_ID_COLUMN,
        ]
    ].drop_duplicates().iloc[0]
    trace = dash.loc[
        dash[config.PLAYER_ID_COLUMN].eq(event[config.PLAYER_ID_COLUMN])
        & dash[config.ATTEMPT_COLUMN].eq(event[config.ATTEMPT_COLUMN])
        & dash[config.EVENT_ID_COLUMN].eq(event[config.EVENT_ID_COLUMN])
    ].copy()
    trace[config.TIMESTAMP_COLUMN] = pd.to_datetime(
        trace[config.TIMESTAMP_COLUMN], errors="raise", utc=True
    )
    trace = trace.sort_values(config.TIMESTAMP_COLUMN)
    trace["elapsed_seconds"] = (
        trace[config.TIMESTAMP_COLUMN] - trace[config.TIMESTAMP_COLUMN].iloc[0]
    ).dt.total_seconds()
    trace["speed_smoothed"] = (
        trace[config.SPEED_COLUMN].rolling(3, center=True, min_periods=1).median()
    )
    trace["acceleration_smoothed"] = (
        trace[config.ACCELERATION_COLUMN]
        .rolling(3, center=True, min_periods=1)
        .median()
    )

    figures_dir.mkdir(parents=True, exist_ok=True)
    figure, axes = plt.subplots(2, 1, figsize=(9, 6), sharex=True)
    axes[0].plot(
        trace["elapsed_seconds"],
        trace[config.SPEED_COLUMN],
        alpha=0.45,
        label="Raw speed",
    )
    axes[0].plot(
        trace["elapsed_seconds"],
        trace["speed_smoothed"],
        label="3-frame rolling median",
    )
    axes[0].set_ylabel("Speed")
    axes[0].legend()
    axes[1].plot(
        trace["elapsed_seconds"],
        trace[config.ACCELERATION_COLUMN],
        alpha=0.45,
        label="Raw acceleration",
    )
    axes[1].plot(
        trace["elapsed_seconds"],
        trace["acceleration_smoothed"],
        label="3-frame rolling median",
    )
    axes[1].set_xlabel("Elapsed time (seconds)")
    axes[1].set_ylabel("Acceleration")
    axes[1].legend()
    figure.suptitle("Example 40-yard dash trace (raw data remains unchanged)")
    figure.tight_layout()
    figure.savefig(figures_dir / "01_forty_yard_trace.png", dpi=160)
    plt.close(figure)
    return summary


def summarize_outcomes(
    modeling_table: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Summarize career outcomes by combine and NFL position."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    by_combine_position = (
        modeling_table.groupby(config.COMBINE_POSITION_COLUMN, dropna=False)
        .agg(
            players=(config.PLAYER_ID_COLUMN, "size"),
            median_career_total_snaps=(TARGET, "median"),
            mean_career_total_snaps=(TARGET, "mean"),
            median_games_active=(config.CAREER_GAMES_ACTIVE_COLUMN, "median"),
            players_with_award=(config.CAREER_AWARD_OUTCOME_COLUMN, "sum"),
            award_rate=(config.CAREER_AWARD_OUTCOME_COLUMN, "mean"),
        )
        .reset_index()
        .sort_values(config.COMBINE_POSITION_COLUMN)
    )
    by_nfl_position = (
        modeling_table.groupby(config.NFL_POSITION_COLUMN, dropna=False)
        .agg(
            players=(config.PLAYER_ID_COLUMN, "size"),
            median_career_total_snaps=(TARGET, "median"),
            median_games_active=(config.CAREER_GAMES_ACTIVE_COLUMN, "median"),
            award_rate=(config.CAREER_AWARD_OUTCOME_COLUMN, "mean"),
        )
        .reset_index()
        .sort_values("players", ascending=False)
    )
    by_combine_position.to_csv(
        tables_dir / "outcomes_by_combine_position.csv", index=False
    )
    by_nfl_position.to_csv(tables_dir / "outcomes_by_nfl_position.csv", index=False)

    position_order = by_combine_position[config.COMBINE_POSITION_COLUMN].tolist()
    values = [
        modeling_table.loc[
            modeling_table[config.COMBINE_POSITION_COLUMN].eq(position), TARGET
        ].dropna()
        for position in position_order
    ]
    figure, axis = plt.subplots(figsize=(9, 5))
    axis.boxplot(values, tick_labels=position_order, showfliers=False)
    axis.set_title("Career total snaps by combine position")
    axis.set_xlabel("Combine position group")
    axis.set_ylabel("Career offensive + defensive + special-teams snaps")
    figure.tight_layout()
    figure.savefig(figures_dir / "02_career_snaps_by_position.png", dpi=160)
    plt.close(figure)
    return by_combine_position, by_nfl_position


def _make_model(feature_columns: list[str], frame: pd.DataFrame) -> Pipeline:
    numeric = [
        column
        for column in feature_columns
        if pd.api.types.is_numeric_dtype(frame[column])
    ]
    categorical = [column for column in feature_columns if column not in numeric]
    transformers = []
    if numeric:
        numeric_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="median")),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent")),
                ("encode", OneHotEncoder(handle_unknown="ignore")),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    preprocessing = ColumnTransformer(transformers, remainder="drop")
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("regression", Ridge(alpha=20.0)),
        ]
    )


def compare_models(
    modeling_table: pd.DataFrame,
    tables_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare combine-only and tracking-augmented models by held-out draft year."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    baseline_columns = [
        column
        for column in [
            *COMBINE_MEASUREMENTS,
            config.COMBINE_POSITION_COLUMN,
            config.NFL_POSITION_COLUMN,
        ]
        if column in modeling_table.columns
    ]
    tracking_columns = [
        column
        for column in modeling_table.columns
        if column.startswith(config.TRACE_FEATURE_PREFIX)
    ]
    if not baseline_columns or not tracking_columns:
        raise ValueError("Modeling table is missing combine or tracking features")

    frame = modeling_table.dropna(subset=[TARGET]).copy()
    metric_rows = []
    prediction_frames = []
    for position, position_frame in frame.groupby(
        config.COMBINE_POSITION_COLUMN, sort=True
    ):
        years = sorted(position_frame[config.DRAFT_YEAR_COLUMN].unique())
        if len(years) < 2:
            raise ValueError(
                f"Need at least two draft years for {position}; found {years}"
            )
        for validation_year in years:
            train = position_frame.loc[
                position_frame[config.DRAFT_YEAR_COLUMN].ne(validation_year)
            ]
            test = position_frame.loc[
                position_frame[config.DRAFT_YEAR_COLUMN].eq(validation_year)
            ]
            if train.empty or test.empty:
                continue
            predictions = test[
                [
                    config.DRAFT_YEAR_COLUMN,
                    config.PLAYER_ID_COLUMN,
                    config.PLAYER_NAME_COLUMN,
                    config.COMBINE_POSITION_COLUMN,
                    config.NFL_POSITION_COLUMN,
                    TARGET,
                    *[
                        column
                        for column in [
                            config.FORTY_YARD_TIME_COLUMN,
                            config.COMBINE_HEIGHT_COLUMN,
                            config.COMBINE_WEIGHT_COLUMN,
                            "trace_forty_yard_dash_speed_max",
                        ]
                        if column in test.columns
                    ],
                ]
            ].copy()
            active_baseline = [
                column for column in baseline_columns if train[column].notna().any()
            ]
            active_tracking = [
                column for column in tracking_columns if train[column].notna().any()
            ]
            for model_name, columns in (
                ("baseline", active_baseline),
                ("augmented", [*active_baseline, *active_tracking]),
            ):
                model = _make_model(columns, train)
                model.fit(train[columns], train[TARGET])
                estimate = np.maximum(model.predict(test[columns]), 0)
                predictions[f"predicted_{model_name}"] = estimate
                metric_rows.append(
                    {
                        "combine_position": position,
                        "validation_draft_year": validation_year,
                        "model": model_name,
                        "players": len(test),
                        "features": len(columns),
                        "tracking_features": (
                            len(active_tracking) if model_name == "augmented" else 0
                        ),
                        "mae": mean_absolute_error(test[TARGET], estimate),
                        "rmse": np.sqrt(mean_squared_error(test[TARGET], estimate)),
                        "r2": (
                            r2_score(test[TARGET], estimate)
                            if len(test) > 1
                            else np.nan
                        ),
                    }
                )
            prediction_frames.append(predictions)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = (
        metrics.groupby(["combine_position", "model"], as_index=False)
        .agg(
            validation_years=("validation_draft_year", "nunique"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
        )
        .sort_values(["combine_position", "model"])
    )
    metrics.to_csv(tables_dir / "baseline_vs_augmented_by_year.csv", index=False)
    summary.to_csv(tables_dir / "baseline_vs_augmented_summary.csv", index=False)
    predictions.to_csv(tables_dir / "out_of_fold_predictions.csv", index=False)
    return metrics, summary, predictions


def build_flags_and_cards(
    predictions: pd.DataFrame,
    tables_dir: Path,
    figures_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Flag positive out-of-fold tracking lifts and create retrospective cards."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    flagged = predictions.copy()
    flagged["prediction_lift"] = (
        flagged["predicted_augmented"] - flagged["predicted_baseline"]
    )
    threshold = flagged.groupby(config.COMBINE_POSITION_COLUMN)[
        "prediction_lift"
    ].transform("quantile", q=0.75)
    flagged["tracking_lift_flag"] = (
        flagged["prediction_lift"].gt(0) & flagged["prediction_lift"].ge(threshold)
    )
    flagged["baseline_absolute_error"] = (
        flagged[TARGET] - flagged["predicted_baseline"]
    ).abs()
    flagged["augmented_absolute_error"] = (
        flagged[TARGET] - flagged["predicted_augmented"]
    ).abs()
    flagged["absolute_error_reduction"] = (
        flagged["baseline_absolute_error"] - flagged["augmented_absolute_error"]
    )

    evaluation_rows = []
    for position, group in flagged.groupby(
        config.COMBINE_POSITION_COLUMN, sort=True
    ):
        candidates = group.loc[group["tracking_lift_flag"]]
        others = group.loc[~group["tracking_lift_flag"]]
        evaluation_rows.append(
            {
                "combine_position": position,
                "flagged_players": len(candidates),
                "other_players": len(others),
                "median_snaps_flagged": candidates[TARGET].median(),
                "median_snaps_other": others[TARGET].median(),
                "mean_error_reduction_flagged": candidates[
                    "absolute_error_reduction"
                ].mean(),
                "mean_error_reduction_other": others[
                    "absolute_error_reduction"
                ].mean(),
            }
        )
    evaluation = pd.DataFrame(evaluation_rows)
    flagged.to_csv(tables_dir / "scouting_flags.csv", index=False)
    evaluation.to_csv(tables_dir / "flag_evaluation.csv", index=False)

    cards = flagged.loc[flagged["tracking_lift_flag"]].nlargest(
        4, "prediction_lift"
    )
    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, (_, player) in zip(axes.flat, cards.iterrows()):
        axis.axis("off")
        forty = player.get("forty", np.nan)
        axis.text(
            0.04,
            0.96,
            "\n".join(
                [
                    str(player["display_name"]),
                    f"{player['nfl_position']} / {player['combine_position']} | "
                    f"draft {int(player['draft_year'])}",
                    f"40-yard dash: {forty:.2f} s" if pd.notna(forty) else "40-yard dash: n/a",
                    f"Baseline projection: {player['predicted_baseline']:.0f} snaps",
                    f"Tracking projection: {player['predicted_augmented']:.0f} snaps",
                    f"Projection lift: +{player['prediction_lift']:.0f} snaps",
                    f"Observed career snaps (retrospective): {player[TARGET]:.0f}",
                ]
            ),
            va="top",
            fontsize=11,
            bbox={"boxstyle": "round,pad=0.8", "facecolor": "#f2f5f8"},
        )
    for axis in axes.flat[len(cards) :]:
        axis.axis("off")
    figure.suptitle("Largest positive out-of-fold tracking projection lifts")
    figure.tight_layout()
    figure.savefig(figures_dir / "04_scouting_cards.png", dpi=160)
    plt.close(figure)
    return flagged, evaluation
