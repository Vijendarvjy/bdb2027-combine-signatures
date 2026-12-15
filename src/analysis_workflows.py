"""Reusable analysis steps called by the project notebooks."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import (
    AdaBoostRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import ElasticNet, LogisticRegression, Ridge, TweedieRegressor
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

from . import config

COMBINE_MEASUREMENTS = list(config.COMBINE_MEASUREMENT_COLUMNS)
TARGET = config.PRIMARY_OUTCOME_COLUMN
PRIMARY_MODEL_SELECTION_METRIC = "neg_mean_absolute_error"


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


def _make_model(
    feature_columns: list[str],
    frame: pd.DataFrame,
    estimator: object,
    dense_categorical: bool = False,
) -> Pipeline:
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
                ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
                ("scale", StandardScaler()),
            ]
        )
        transformers.append(("numeric", numeric_pipeline, numeric))
    if categorical:
        categorical_pipeline = Pipeline(
            [
                ("impute", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
                (
                    "encode",
                    OneHotEncoder(
                        handle_unknown="ignore", sparse_output=not dense_categorical
                    ),
                ),
            ]
        )
        transformers.append(("categorical", categorical_pipeline, categorical))
    preprocessing = ColumnTransformer(
        transformers,
        remainder="drop",
        sparse_threshold=0.0 if dense_categorical else 0.3,
    )
    return Pipeline(
        [
            ("preprocess", preprocessing),
            ("regression", estimator),
        ]
    )


def compare_models(
    modeling_table: pd.DataFrame,
    tables_dir: Path,
    target_column: str = TARGET,
    output_prefix: str = "baseline_vs_augmented",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Tune and compare regressors using nested draft-year holdouts and MAE.

    Hyperparameters are selected on training draft years only. The outer held-
    out draft year is used once for evaluation. MAE selects hyperparameters;
    R-squared is retained as a secondary diagnostic metric.
    """
    tables_dir.mkdir(parents=True, exist_ok=True)
    baseline_columns = [
        column
        for column in [
            *COMBINE_MEASUREMENTS,
            config.COMBINE_POSITION_COLUMN,
            config.NFL_POSITION_COLUMN,
            # Draft year is known at prediction time and adjusts for unequal
            # career exposure in the cumulative career-to-date target.
            config.DRAFT_YEAR_COLUMN,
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

    if target_column not in modeling_table.columns:
        raise ValueError(f"Modeling table is missing target column {target_column!r}")
    frame = modeling_table.dropna(subset=[target_column]).copy()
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
                    target_column,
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
            feature_sets = (
                ("baseline", active_baseline),
                ("augmented", [*active_baseline, *active_tracking]),
            )
            model_specs = {
                "ridge": (
                    Ridge(),
                    {"regression__alpha": [0.1, 1.0, 10.0, 100.0, 1000.0]},
                ),
                "elastic_net": (
                    ElasticNet(max_iter=20000),
                    {
                        "regression__alpha": [0.01, 0.1, 1.0],
                        "regression__l1_ratio": [0.2, 0.8],
                    },
                ),
                "random_forest": (
                    RandomForestRegressor(random_state=42, n_jobs=1),
                    {
                        "regression__n_estimators": [80],
                        "regression__max_depth": [None, 8],
                        "regression__min_samples_leaf": [5],
                        "regression__max_features": [0.5],
                    },
                ),
                "extra_trees": (
                    ExtraTreesRegressor(random_state=42, n_jobs=1),
                    {
                        "regression__n_estimators": [80],
                        "regression__max_depth": [None, 8],
                        "regression__min_samples_leaf": [5],
                        "regression__max_features": [0.5],
                    },
                ),
            }
            inner_groups = train[config.DRAFT_YEAR_COLUMN].to_numpy()
            inner_cv = GroupKFold(n_splits=min(2, len(np.unique(inner_groups))))
            for feature_set, columns in feature_sets:
                for target_scenario in ("raw", "log1p"):
                    for estimator_name, (estimator, parameter_grid) in model_specs.items():
                        model_name = f"{feature_set}_{estimator_name}_{target_scenario}"
                        pipeline = _make_model(columns, train, estimator)
                        if target_scenario == "log1p":
                            pipeline = TransformedTargetRegressor(
                                regressor=pipeline,
                                func=np.log1p,
                                inverse_func=np.expm1,
                            )
                            parameter_grid = {
                                f"regressor__{key}": values
                                for key, values in parameter_grid.items()
                            }
                        if estimator_name in {"ridge", "elastic_net"}:
                            scale_key = "preprocess__numeric__scale"
                            if target_scenario == "log1p":
                                scale_key = f"regressor__{scale_key}"
                            parameter_grid = {
                                **parameter_grid,
                                scale_key: [StandardScaler(), RobustScaler()],
                            }
                        search = GridSearchCV(
                            pipeline,
                            parameter_grid,
                            scoring=PRIMARY_MODEL_SELECTION_METRIC,
                            cv=inner_cv,
                            n_jobs=1,
                            refit=True,
                            error_score="raise",
                        )
                        search.fit(
                            train[columns], train[target_column], groups=inner_groups
                        )
                        estimate = np.maximum(search.predict(test[columns]), 0)
                        predictions[f"predicted_{model_name}"] = estimate
                        metric_rows.append(
                            {
                                "combine_position": position,
                                "validation_draft_year": validation_year,
                                "model": model_name,
                                "feature_set": feature_set,
                                "algorithm": estimator_name,
                                "target_scenario": target_scenario,
                                "best_params": str(search.best_params_),
                                "inner_cv_mae": -search.best_score_,
                                "players": len(test),
                                "features": len(columns),
                                "tracking_features": (
                                    len(active_tracking) if feature_set == "augmented" else 0
                                ),
                                "mae": mean_absolute_error(test[target_column], estimate),
                                "rmse": np.sqrt(mean_squared_error(test[target_column], estimate)),
                                "r2": (
                                    r2_score(test[target_column], estimate)
                                    if len(test) > 1
                                    else np.nan
                                ),
                            }
                        )
            prediction_frames.append(predictions)

    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    # Keep the original Ridge aliases for the scouting-card workflow.
    predictions["predicted_baseline"] = predictions["predicted_baseline_ridge_raw"]
    predictions["predicted_augmented"] = predictions["predicted_augmented_ridge_raw"]
    summary = (
        metrics.groupby(["combine_position", "model"], as_index=False)
        .agg(
            validation_years=("validation_draft_year", "nunique"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
            minimum_r2=("r2", "min"),
        )
        .sort_values(["combine_position", "mean_mae"])
    )
    metrics.to_csv(tables_dir / f"{output_prefix}_by_year.csv", index=False)
    summary.to_csv(tables_dir / f"{output_prefix}_summary.csv", index=False)
    predictions.to_csv(tables_dir / f"{output_prefix}_predictions.csv", index=False)
    return metrics, summary, predictions


def compare_historical_first_season_models(
    modeling_table: pd.DataFrame,
    tables_dir: Path,
    first_year: int = 2013,
    last_year: int = 2025,
    output_prefix: str = "historical_first_season",
    target_column: str | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate historical combine models using expanding, forward-only splits.

    Each validation window contains two future draft classes. Hyperparameters
    are selected with grouped CV on earlier classes only. Pre-draft scenarios
    use combine, age, position, and college features; post-draft scenarios also
    use draft capital.
    """
    target = target_column or config.FIRST_SEASON_SNAP_TARGET_COLUMN
    required = {
        target,
        config.DRAFT_YEAR_COLUMN,
        config.COMBINE_POSITION_COLUMN,
        config.PLAYER_ID_COLUMN,
        config.PLAYER_NAME_COLUMN,
    }
    missing = required.difference(modeling_table.columns)
    if missing:
        raise ValueError(f"Historical modeling table is missing columns: {sorted(missing)}")

    physical_features = [
        config.COMBINE_HEIGHT_COLUMN,
        config.COMBINE_WEIGHT_COLUMN,
        config.FORTY_YARD_TIME_COLUMN,
        config.BENCH_REPS_COLUMN,
        config.VERTICAL_JUMP_COLUMN,
        config.BROAD_JUMP_COLUMN,
        config.THREE_CONE_TIME_COLUMN,
        config.SHORT_SHUTTLE_TIME_COLUMN,
        "age_at_combine",
        config.DRAFT_YEAR_COLUMN,
    ]
    pre_draft_features = [
        *physical_features,
        config.COMBINE_POSITION_COLUMN,
        config.NFL_POSITION_COLUMN,
        "college",
        "college_conference",
    ]
    post_draft_features = [
        *pre_draft_features,
        "draft_round",
        "draft_overall_pick",
        "drafted",
        "draft_team",
        "preseason_depth_chart_rank",
        "preseason_depth_chart_position",
        "preseason_depth_chart_team",
        "prior_team_position_snap_volume",
        "prior_team_position_top1_share",
        "prior_team_position_top3_share",
        "prior_team_position_incumbents_100_snaps",
    ]
    feature_sets = {
        "pre_draft": [c for c in pre_draft_features if c in modeling_table],
        "post_draft": [c for c in post_draft_features if c in modeling_table],
    }
    model_specs = {
        "median_baseline": (DummyRegressor(strategy="median"), {}),
        "ridge": (Ridge(), {"regression__alpha": [0.1, 10.0, 1000.0]}),
        "elastic_net": (
            ElasticNet(max_iter=20000),
            {
                "regression__alpha": [0.01, 0.1, 1.0],
                "regression__l1_ratio": [0.2, 0.8],
            },
        ),
        "random_forest": (
            RandomForestRegressor(random_state=42, n_jobs=1),
            {
                "regression__n_estimators": [100],
                "regression__max_depth": [None, 8],
                "regression__min_samples_leaf": [5],
                "regression__max_features": [0.5],
            },
        ),
        "extra_trees": (
            ExtraTreesRegressor(random_state=42, n_jobs=1),
            {
                "regression__n_estimators": [100],
                "regression__max_depth": [None, 8],
                "regression__min_samples_leaf": [5],
                "regression__max_features": [0.5],
            },
        ),
    }
    validation_windows = [
        (2017, 2018, 2019),
        (2019, 2020, 2021),
        (2021, 2022, 2023),
        (2023, 2024, 2025),
    ]
    validation_windows = [
        window
        for window in validation_windows
        if window[0] >= first_year and window[2] <= last_year
    ]
    if not validation_windows:
        raise ValueError("No forward validation windows fit the available years")

    frame = modeling_table.dropna(subset=[target]).copy()
    metric_rows = []
    prediction_frames = []
    for position, position_frame in frame.groupby(
        config.COMBINE_POSITION_COLUMN, sort=True
    ):
        for train_end, validation_start, validation_end in validation_windows:
            train = position_frame.loc[
                position_frame[config.DRAFT_YEAR_COLUMN].between(first_year, train_end)
            ]
            test = position_frame.loc[
                position_frame[config.DRAFT_YEAR_COLUMN].between(
                    validation_start, validation_end
                )
            ]
            train_years = train[config.DRAFT_YEAR_COLUMN].nunique()
            if train.empty or test.empty or train_years < 3:
                continue
            groups = train[config.DRAFT_YEAR_COLUMN].to_numpy()
            inner_cv = GroupKFold(n_splits=min(3, train_years))
            prediction = test[
                [
                    config.DRAFT_YEAR_COLUMN,
                    config.PLAYER_ID_COLUMN,
                    config.PLAYER_NAME_COLUMN,
                    config.COMBINE_POSITION_COLUMN,
                    config.NFL_POSITION_COLUMN,
                    target,
                    *(["drafted"] if "drafted" in test else []),
                ]
            ].copy()
            for feature_set, candidate_columns in feature_sets.items():
                columns = [
                    c for c in candidate_columns if train[c].notna().any()
                ]
                for algorithm, (estimator, parameter_grid) in model_specs.items():
                    model_name = f"{feature_set}_{algorithm}"
                    search = GridSearchCV(
                        _make_model(columns, train, estimator),
                        parameter_grid,
                        scoring=PRIMARY_MODEL_SELECTION_METRIC,
                        cv=inner_cv,
                        n_jobs=1,
                        refit=True,
                        error_score="raise",
                    )
                    search.fit(train[columns], train[target], groups=groups)
                    estimate = np.maximum(search.predict(test[columns]), 0)
                    prediction[f"predicted_{model_name}"] = estimate
                    metric_rows.append(
                        {
                            "combine_position": position,
                            "model": model_name,
                            "feature_set": feature_set,
                            "algorithm": algorithm,
                            "train_through_year": train_end,
                            "validation_start_year": validation_start,
                            "validation_end_year": validation_end,
                            "evaluation_role": (
                                "final_holdout"
                                if validation_start == max(w[1] for w in validation_windows)
                                else "development"
                            ),
                            "validation_years": validation_end - validation_start + 1,
                            "players": len(test),
                            "features": len(columns),
                            "best_params": str(search.best_params_),
                            "inner_cv_mae": -search.best_score_,
                            "mae": mean_absolute_error(test[target], estimate),
                            "rmse": np.sqrt(mean_squared_error(test[target], estimate)),
                            "r2": (
                                r2_score(test[target], estimate)
                                if len(test) > 1
                                else np.nan
                            ),
                        }
                    )
            prediction_frames.append(prediction)

    if not metric_rows:
        raise ValueError("No historical rows were available for forward validation")
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = (
        metrics.groupby(["combine_position", "model"], as_index=False)
        .agg(
            validation_windows=("validation_start_year", "nunique"),
            mean_mae=("mae", "mean"),
            mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"),
            minimum_r2=("r2", "min"),
        )
        .sort_values(["combine_position", "mean_mae"])
    )
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tables_dir / f"{output_prefix}_by_window.csv", index=False)
    summary.to_csv(tables_dir / f"{output_prefix}_summary.csv", index=False)
    development = metrics.loc[metrics["evaluation_role"].eq("development")]
    final_holdout = metrics.loc[metrics["evaluation_role"].eq("final_holdout")]
    development_summary = (
        development.groupby(["combine_position", "model"], as_index=False)
        .agg(
            validation_windows=("validation_start_year", "nunique"),
            mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"),
            mean_r2=("r2", "mean"), minimum_r2=("r2", "min"),
        )
        .sort_values(["combine_position", "mean_mae"])
    )
    development_summary.to_csv(
        tables_dir / f"{output_prefix}_development_summary.csv", index=False
    )
    final_holdout.to_csv(
        tables_dir / f"{output_prefix}_final_holdout.csv", index=False
    )
    predictions.to_csv(tables_dir / f"{output_prefix}_predictions.csv", index=False)
    error_rows, error_summary = _summarize_forward_prediction_errors(
        metrics, predictions, target
    )
    error_rows.to_csv(tables_dir / f"{output_prefix}_error_rows.csv", index=False)
    error_summary.to_csv(tables_dir / f"{output_prefix}_error_analysis.csv", index=False)
    return metrics, summary, predictions


def _summarize_forward_prediction_errors(
    metrics: pd.DataFrame, predictions: pd.DataFrame, target: str
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Select each fold's model from inner CV, then summarize future errors."""
    fold_columns = [
        "combine_position", "train_through_year", "validation_start_year",
        "validation_end_year",
    ]
    selected = []
    for _, fold_metrics in metrics.groupby(fold_columns, dropna=False):
        best = fold_metrics.sort_values("inner_cv_mae").iloc[0]
        column = f"predicted_{best['model']}"
        fold_rows = predictions.loc[
            predictions["combine_position"].eq(best["combine_position"])
            & predictions[config.DRAFT_YEAR_COLUMN].between(
                best["validation_start_year"], best["validation_end_year"]
            )
        ].copy()
        if column not in fold_rows:
            continue
        fold_rows["selected_model"] = best["model"]
        fold_rows["train_through_year"] = best["train_through_year"]
        fold_rows["selected_prediction"] = fold_rows[column]
        selected.append(fold_rows)
    if not selected:
        return pd.DataFrame(), pd.DataFrame()

    rows = pd.concat(selected, ignore_index=True)
    rows["residual_actual_minus_predicted"] = (
        rows[target] - rows["selected_prediction"]
    )
    rows["absolute_error"] = rows["residual_actual_minus_predicted"].abs()
    rows["actual_snap_bucket"] = pd.cut(
        rows[target],
        bins=[-np.inf, 0, 99, 499, np.inf],
        labels=["zero", "1_to_99", "100_to_499", "500_plus"],
    )
    dimensions = [
        ("all_players", None),
        ("combine_position", "combine_position"),
        ("nfl_position", config.NFL_POSITION_COLUMN),
        ("draft_status", "drafted"),
        ("actual_snap_bucket", "actual_snap_bucket"),
    ]
    summary_rows = []
    for dimension, column in dimensions:
        groups = [("all", rows)] if column is None else rows.groupby(column, dropna=False)
        for value, group in groups:
            summary_rows.append(
                {
                    "segment_dimension": dimension,
                    "segment": str(value),
                    "players": len(group),
                    "mae": mean_absolute_error(
                        group[target], group["selected_prediction"]
                    ),
                    "rmse": np.sqrt(
                        mean_squared_error(group[target], group["selected_prediction"])
                    ),
                    "mean_signed_error": group["residual_actual_minus_predicted"].mean(),
                    "median_absolute_error": group["absolute_error"].median(),
                }
            )
    return rows, pd.DataFrame(summary_rows)


def compare_historical_count_tuning(
    modeling_table: pd.DataFrame,
    tables_dir: Path,
    first_year: int = 2013,
    last_year: int = 2025,
    output_prefix: str = "historical_first_season_count_tuning",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare wider tree tuning and count/target-loss scenarios forward in time."""
    target = config.FIRST_SEASON_SNAP_TARGET_COLUMN
    post_draft_features = [
        config.COMBINE_HEIGHT_COLUMN,
        config.COMBINE_WEIGHT_COLUMN,
        config.FORTY_YARD_TIME_COLUMN,
        config.BENCH_REPS_COLUMN,
        config.VERTICAL_JUMP_COLUMN,
        config.BROAD_JUMP_COLUMN,
        config.THREE_CONE_TIME_COLUMN,
        config.SHORT_SHUTTLE_TIME_COLUMN,
        "age_at_combine",
        config.DRAFT_YEAR_COLUMN,
        config.COMBINE_POSITION_COLUMN,
        config.NFL_POSITION_COLUMN,
        "college",
        "college_conference",
        "draft_round",
        "draft_overall_pick",
        "drafted",
        "draft_team",
        "prior_team_position_snap_volume",
        "prior_team_position_top1_share",
        "prior_team_position_top3_share",
        "prior_team_position_incumbents_100_snaps",
        "preseason_depth_chart_rank",
        "preseason_depth_chart_position",
        "preseason_depth_chart_team",
    ]
    feature_columns = [c for c in post_draft_features if c in modeling_table]
    model_specs = {
        "median_baseline": (DummyRegressor(strategy="median"), {}),
        "extra_trees_reference": (
            ExtraTreesRegressor(random_state=42, n_jobs=1),
            {
                "regression__n_estimators": [100],
                "regression__max_depth": [None, 8],
                "regression__min_samples_leaf": [5],
                "regression__max_features": [0.5],
            },
        ),
        "hist_poisson_boost": (
            HistGradientBoostingRegressor(
                loss="poisson", max_iter=100, random_state=42,
                early_stopping=False,
            ),
            {
                "regression__max_leaf_nodes": [7, 15],
                "regression__l2_regularization": [5.0],
            },
        ),
        "huber_gradient_boost": (
            GradientBoostingRegressor(
                loss="huber", n_estimators=100, learning_rate=0.05,
                min_samples_leaf=10, random_state=42,
            ),
            {"regression__max_depth": [2, 3]},
        ),
        "tweedie_log": (
            TweedieRegressor(power=1.5, link="log", max_iter=1000),
            {"regression__power": [1.5], "regression__alpha": [0.1, 10.0]},
        ),
        "svr_rbf": (
            SVR(kernel="rbf", gamma="scale", max_iter=10000),
            {
                "regression__C": [1.0, 100.0],
                "regression__epsilon": [100.0],
            },
        ),
        "knn": (
            KNeighborsRegressor(n_jobs=1),
            {
                "regression__n_neighbors": [5, 15],
                "regression__weights": ["distance"],
            },
        ),
        "adaboost": (
            AdaBoostRegressor(
                estimator=DecisionTreeRegressor(max_depth=2, random_state=42),
                n_estimators=100,
                random_state=42,
            ),
            {
                "regression__learning_rate": [0.03, 0.1],
                "regression__loss": ["linear"],
            },
        ),
        "random_forest_absolute_error": (
            RandomForestRegressor(
                criterion="absolute_error", n_estimators=80,
                random_state=42, n_jobs=1,
            ),
            {
                "regression__max_depth": [None],
                "regression__min_samples_leaf": [5, 15],
                "regression__max_features": [0.5],
            },
        ),
    }
    windows = [
        (2017, 2018, 2019), (2019, 2020, 2021),
        (2021, 2022, 2023), (2023, 2024, 2025),
    ]
    windows = [w for w in windows if w[0] >= first_year and w[2] <= last_year]
    if not windows:
        raise ValueError("No forward validation windows fit the available years")
    frame = modeling_table.dropna(subset=[target]).copy()
    metric_rows, prediction_frames = [], []
    for position, position_frame in frame.groupby(config.COMBINE_POSITION_COLUMN, sort=True):
        for train_end, validation_start, validation_end in windows:
            train = position_frame[position_frame[config.DRAFT_YEAR_COLUMN].between(first_year, train_end)]
            test = position_frame[position_frame[config.DRAFT_YEAR_COLUMN].between(validation_start, validation_end)]
            train_years = train[config.DRAFT_YEAR_COLUMN].nunique()
            if train.empty or test.empty or train_years < 3:
                continue
            columns = [c for c in feature_columns if train[c].notna().any()]
            groups = train[config.DRAFT_YEAR_COLUMN].to_numpy()
            cv = GroupKFold(n_splits=min(2, train_years))
            prediction = test[
                [config.DRAFT_YEAR_COLUMN, config.PLAYER_ID_COLUMN,
                 config.PLAYER_NAME_COLUMN, config.COMBINE_POSITION_COLUMN,
                 config.NFL_POSITION_COLUMN, target,
                 *( ["drafted"] if "drafted" in test else [] )]
            ].copy()
            for algorithm, (estimator, parameter_grid) in model_specs.items():
                model_name = f"post_draft_{algorithm}"
                dense_categorical = isinstance(
                    estimator,
                    (HistGradientBoostingRegressor, GradientBoostingRegressor),
                )
                search = GridSearchCV(
                    _make_model(
                        columns, train, estimator,
                        dense_categorical=dense_categorical,
                    ),
                    parameter_grid,
                    scoring=PRIMARY_MODEL_SELECTION_METRIC,
                    cv=cv,
                    n_jobs=1,
                    refit=True,
                    error_score="raise",
                )
                search.fit(train[columns], train[target], groups=groups)
                estimate = np.maximum(search.predict(test[columns]), 0)
                prediction[f"predicted_{model_name}"] = estimate
                metric_rows.append(
                    {
                        "combine_position": position,
                        "model": model_name,
                        "algorithm": algorithm,
                        "train_through_year": train_end,
                        "validation_start_year": validation_start,
                        "validation_end_year": validation_end,
                        "evaluation_role": (
                            "final_holdout"
                            if validation_start == max(w[1] for w in windows)
                            else "development"
                        ),
                        "players": len(test),
                        "features": len(columns),
                        "inner_cv_mae": -search.best_score_,
                        "best_params": str(search.best_params_),
                        "mae": mean_absolute_error(test[target], estimate),
                        "rmse": np.sqrt(mean_squared_error(test[target], estimate)),
                        "r2": r2_score(test[target], estimate) if len(test) > 1 else np.nan,
                    }
                )
            prediction_frames.append(prediction)
    if not metric_rows:
        raise ValueError("No historical rows were available for count tuning")
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = metrics.groupby(["combine_position", "model"], as_index=False).agg(
        validation_windows=("validation_start_year", "nunique"),
        mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"),
        mean_r2=("r2", "mean"), minimum_r2=("r2", "min"),
    ).sort_values(["combine_position", "mean_mae"])
    development_summary = metrics.loc[metrics.evaluation_role.eq("development")].groupby(
        ["combine_position", "model"], as_index=False
    ).agg(
        validation_windows=("validation_start_year", "nunique"),
        mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"), mean_r2=("r2", "mean"),
    ).sort_values(["combine_position", "mean_mae"])
    final_holdout = metrics.loc[metrics.evaluation_role.eq("final_holdout")].copy()
    error_rows, error_summary = _summarize_forward_prediction_errors(metrics, predictions, target)
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tables_dir / f"{output_prefix}_by_window.csv", index=False)
    summary.to_csv(tables_dir / f"{output_prefix}_summary.csv", index=False)
    development_summary.to_csv(tables_dir / f"{output_prefix}_development_summary.csv", index=False)
    final_holdout.to_csv(tables_dir / f"{output_prefix}_final_holdout.csv", index=False)
    predictions.to_csv(tables_dir / f"{output_prefix}_predictions.csv", index=False)
    error_rows.to_csv(tables_dir / f"{output_prefix}_error_rows.csv", index=False)
    error_summary.to_csv(tables_dir / f"{output_prefix}_error_analysis.csv", index=False)
    return metrics, summary, predictions


def compare_historical_two_stage_models(
    modeling_table: pd.DataFrame,
    tables_dir: Path,
    first_year: int = 2013,
    last_year: int = 2025,
    output_prefix: str = "historical_first_season_two_stage",
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Evaluate P(any snaps) × E(snaps | positive) on forward-only cohorts."""
    target = config.FIRST_SEASON_SNAP_TARGET_COLUMN
    feature_columns = [
        config.COMBINE_HEIGHT_COLUMN, config.COMBINE_WEIGHT_COLUMN,
        config.FORTY_YARD_TIME_COLUMN, config.BENCH_REPS_COLUMN,
        config.VERTICAL_JUMP_COLUMN, config.BROAD_JUMP_COLUMN,
        config.THREE_CONE_TIME_COLUMN, config.SHORT_SHUTTLE_TIME_COLUMN,
        "age_at_combine", config.DRAFT_YEAR_COLUMN, config.COMBINE_POSITION_COLUMN,
        config.NFL_POSITION_COLUMN, "college", "college_conference", "draft_round",
        "draft_overall_pick", "drafted", "draft_team",
        "preseason_depth_chart_rank", "preseason_depth_chart_position",
        "preseason_depth_chart_team", "prior_team_position_snap_volume",
        "prior_team_position_top1_share", "prior_team_position_top3_share",
        "prior_team_position_incumbents_100_snaps",
    ]
    feature_columns = [c for c in feature_columns if c in modeling_table]
    windows = [(2017, 2018, 2019), (2019, 2020, 2021),
               (2021, 2022, 2023), (2023, 2024, 2025)]
    windows = [w for w in windows if w[0] >= first_year and w[2] <= last_year]
    metric_rows, prediction_frames = [], []
    frame = modeling_table.dropna(subset=[target]).copy()
    for position, pos_frame in frame.groupby(config.COMBINE_POSITION_COLUMN, sort=True):
        columns = [c for c in feature_columns if pos_frame[c].notna().any()]
        for train_end, val_start, val_end in windows:
            train = pos_frame[pos_frame[config.DRAFT_YEAR_COLUMN].between(first_year, train_end)]
            test = pos_frame[pos_frame[config.DRAFT_YEAR_COLUMN].between(val_start, val_end)]
            if train.empty or test.empty or train[config.DRAFT_YEAR_COLUMN].nunique() < 3:
                continue
            groups = train[config.DRAFT_YEAR_COLUMN].to_numpy()
            cv = GroupKFold(n_splits=min(3, len(np.unique(groups))))
            inner_positive = train[train[target] > 0]
            if inner_positive[config.DRAFT_YEAR_COLUMN].nunique() < 2:
                continue
            positive_cv = GroupKFold(n_splits=min(3, inner_positive[config.DRAFT_YEAR_COLUMN].nunique()))
            prediction = test[[config.DRAFT_YEAR_COLUMN, config.PLAYER_ID_COLUMN,
                               config.PLAYER_NAME_COLUMN, target]].copy()
            for classifier_name, classifier in [
                ("logistic", LogisticRegression(max_iter=3000, class_weight="balanced")),
            ]:
                classifier_search = GridSearchCV(
                    _make_model(columns, train, classifier),
                    {"regression__C": [0.1, 1.0, 10.0]}, scoring="roc_auc",
                    cv=cv, n_jobs=1, refit=True, error_score="raise",
                )
                classifier_search.fit(train[columns], (train[target] > 0).astype(int), groups=groups)
                p_any = classifier_search.predict_proba(test[columns])[:, 1]
                regression = ExtraTreesRegressor(random_state=42, n_jobs=1)
                reg_search = GridSearchCV(
                    _make_model(columns, inner_positive, regression),
                    {"regression__n_estimators": [100],
                     "regression__max_depth": [None, 8],
                     "regression__min_samples_leaf": [5, 10],
                     "regression__max_features": [0.5]},
                    scoring=PRIMARY_MODEL_SELECTION_METRIC,
                    cv=positive_cv, n_jobs=1, refit=True,
                    error_score="raise",
                )
                reg_search.fit(inner_positive[columns], inner_positive[target],
                                groups=inner_positive[config.DRAFT_YEAR_COLUMN].to_numpy())
                conditional = np.maximum(reg_search.predict(test[columns]), 0)
                estimate = p_any * conditional
                model_name = f"{classifier_name}_extra_trees"
                prediction[f"predicted_{model_name}"] = estimate
                metric_rows.append({
                    "combine_position": position, "model": model_name,
                    "train_through_year": train_end, "validation_start_year": val_start,
                    "validation_end_year": val_end, "players": len(test),
                    "positive_rate": float((test[target] > 0).mean()),
                    "classifier_inner_auc": classifier_search.best_score_,
                    "conditional_inner_mae": -reg_search.best_score_,
                    "best_classifier_params": str(classifier_search.best_params_),
                    "best_regressor_params": str(reg_search.best_params_),
                    "mae": mean_absolute_error(test[target], estimate),
                    "rmse": np.sqrt(mean_squared_error(test[target], estimate)),
                    "r2": r2_score(test[target], estimate) if len(test) > 1 else np.nan,
                    "any_snaps_auc": roc_auc_score((test[target] > 0).astype(int), p_any)
                    if test[target].nunique() > 1 else np.nan,
                })
            prediction_frames.append(prediction)
    if not metric_rows:
        raise ValueError("No eligible folds for two-stage evaluation")
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    summary = metrics.groupby(["combine_position", "model"], as_index=False).agg(
        validation_windows=("validation_start_year", "nunique"),
        mean_mae=("mae", "mean"), mean_rmse=("rmse", "mean"),
        mean_r2=("r2", "mean"), minimum_r2=("r2", "min"),
        mean_any_snaps_auc=("any_snaps_auc", "mean"),
    ).sort_values(["combine_position", "mean_mae"])
    tables_dir.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(tables_dir / f"{output_prefix}_by_window.csv", index=False)
    summary.to_csv(tables_dir / f"{output_prefix}_summary.csv", index=False)
    predictions.to_csv(tables_dir / f"{output_prefix}_predictions.csv", index=False)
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
