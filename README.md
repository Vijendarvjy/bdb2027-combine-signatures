# BDB 2027: Combine Signatures

An exploratory study of whether NFL Combine drill-tracking features add predictive information about players' career-to-date NFL snaps beyond conventional combine measurements.

## Current findings

The analysis covers 510 players from the 2023-2025 draft classes and creates 560 player-level features from traces across 56 drill names. In the original Ridge-only leave-one-draft-year-out comparison, the tracking-augmented model had lower mean absolute error (MAE) in four of five combine position groups, but performed worse for defensive linemen. Mean held-out R-squared was negative for every group, so that comparison did not establish reliable predictive value.

| Combine group | Baseline MAE | Tracking-augmented MAE | Augmented mean R-squared |
| --- | ---: | ---: | ---: |
| DB | 576.6 | 539.8 | -0.19 |
| DL | 567.4 | 771.8 | -4.19 |
| OL | 647.6 | 641.8 | -0.24 |
| TE | 607.5 | 489.4 | -0.44 |
| WR | 610.0 | 547.8 | -0.84 |

MAE is measured in career snaps. The outcome is cumulative career-to-date snaps, not snaps over a fixed exposure window, so cross-cohort comparisons are exploratory.

The expanded nested, draft-year-held-out comparison tunes Ridge, ElasticNet, Random Forest, and Extra Trees across combine-only and tracking-augmented features, raw and log-transformed targets, and standard versus robust scaling for regularized models. Draft year is included as a known-at-draft feature to account for unequal career exposure in cumulative snaps. Hyperparameters are selected by MAE in grouped inner CV; R-squared is a secondary diagnostic. MAE-selected models had mean held-out MAEs of DB 493.7, DL 412.9, OL 549.5, TE 502.4, and WR 502.3 snaps. Tracking augmentation reduced MAE only for tight ends in this small cohort. The largest residuals are concentrated in the 2023 cohort, whose players have had more seasons to accumulate snaps; their high outcomes are valid records, not data errors, so they are retained. Detailed fold metrics and tuned parameters are written to `outputs/tables/baseline_vs_augmented_by_year.csv` and `outputs/tables/baseline_vs_augmented_summary.csv`.

## Data and method

The analysis uses the Kaggle Big Data Bowl 2027 files `combine_tracking.csv`, `combine_results.csv`, `players.csv`, and `player_career_successes.csv`. For the fixed-exposure target it also uses nflverse's player-game snap counts and player ID crosswalk. Raw competition data, external data, processed Parquet tables, and generated outputs are not published. The larger game-tracking and play files are not joined to this target because they do not record every player's snap participation.

For each player, drill, and attempt, the feature pipeline summarizes speed, acceleration, recorded distance, x-y path length, duration, and frame count; attempt-level summaries are aggregated by player and drill. The baseline uses combine measurements and position. The augmented models add tracking features. Model comparison tunes Ridge, ElasticNet, Random Forest, and Extra Trees within training draft years and compares raw and log-transformed snap targets. Validation holds out each draft class in turn. MAE is the primary model-selection metric; R-squared is retained for context.

The fixed target is each player's offensive + defensive + special-teams snaps during the regular season of their draft year. It uses [nflverse/PFR game-level snap counts](https://nflreadr.nflverse.com/articles/dictionary_snap_counts.html) joined to the [nflverse player ID crosswalk](https://nflreadr.nflverse.com/articles/dictionary_players.html). Place `nflverse_players.csv` and `nflverse_snap_counts_2023.csv` through `nflverse_snap_counts_2025.csv` in `data/external/`; the files are available from the [nflverse data releases](https://github.com/nflverse/nflverse-data/releases). Players without a crosswalk match are excluded from this target's model evaluation. Matched players without a rookie-year snap row receive zero. Of the 510 combine participants, 508 had a crosswalk match. Lowest mean held-out MAEs by position were DB 239.9 (Ridge), DL 167.7 (Ridge), OL 259.4 (Random Forest), TE 215.9 (Random Forest), and WR 199.8 snaps (ElasticNet). Tracking augmentation did not lower MAE in these cohorts. Detailed results are in `outputs/tables/first_season_snaps_by_year.csv` and `outputs/tables/first_season_snaps_summary.csv`.

The historical evaluation uses [nflverse's combine records](https://nflreadr.nflverse.com/reference/load_combine.html) and regular-season snap counts for combine cohorts 2013–2025: 2,848 players over 13 classes. It compares pre-draft with post-draft prediction scenarios. Post-draft features add draft capital, team, and prior-season positional snap context: team position-group snap volume, top-one/top-three incumbent snap shares, and the count of incumbents with at least 100 snaps. These context features use each historical snap row's own position and only the prior team season; 2013 has no prior-year file. Four forward-only windows train on earlier classes and test on the next two classes. Across the three development windows, lowest post-draft MAEs by position were DB 210.8, DL 149.6, OL 234.4, TE 168.3, and WR 153.2 snaps; pre-draft-only MAEs ranged from 196.1 to 320.9 snaps. On the 2024–2025 window, models selected by inner-CV MAE had MAEs of DB 212.9, DL 141.7, OL 192.6, TE 172.1, and WR 146.8 snaps. The final window has been inspected in earlier exploratory work, so it is not a blind holdout. R-squared remains available in the result tables as a secondary diagnostic. Three contradictory age values from ID crosswalk mismatches were set to missing; their players and snap outcomes were retained. Results are in `outputs/tables/historical_first_season_by_window.csv`, `outputs/tables/historical_first_season_development_summary.csv`, and `outputs/tables/historical_first_season_final_holdout.csv`.

The two-stage model uses prior-team position context and estimates the chance of any snaps multiplied by expected snaps among players with snaps. Its mean MAE by position was DB 212.2, DL 145.7, OL 220.8, TE 172.4, and WR 152.2 snaps; it improved over direct regression on MAE for OL and marginally for DL/WR, but not DB/TE. The alternate target, `first_season_snap_share`, sums a player's weekly offensive, defensive, and special-teams participation percentages and normalizes by their team's regular-season games. Its lowest mean MAEs by position were DB 0.248, DL 0.182, OL 0.217, TE 0.207, and WR 0.160 share units. Share-target MAE is on a different scale from raw-snap MAE. Outputs are in `outputs/tables/historical_first_season_two_stage_*.csv` and `outputs/tables/historical_first_season_share_*.csv`.

A two-fold grouped-CV screen compared Extra Trees with Huber and Poisson boosting, Tweedie regression, RBF Support Vector Regression, K-Nearest Neighbors, AdaBoost, and an absolute-error Random Forest. MAE-selected absolute-error Random Forests led development performance in DB (200.2 snaps), DL (143.2), OL (210.0), and WR (144.1); Extra Trees led TE (168.4). In the 2024–2025 check, the MAE-selected candidates had MAEs from 141.4 to 208.1 snaps. This screen uses fewer inner folds than the primary evaluation and is exploratory. Results are in `outputs/tables/historical_first_season_count_tuning_*.csv`.

College production information exists in the recent combine data through the NGS college-production score and is already part of the recent-cohort combine feature set. A consistent historical college player-stat panel is not present locally; the CollegeFootballData player-stat API requires an API credential and prospect-level ID reconciliation, so those stats are not added to the historical panel yet. nflverse depth-chart rows from before 2025 are weekly without row timestamps; these cannot satisfy the strict pre-Week-1 cutoff. The code accepts the timestamped (`dt`) depth-chart schema and filters before the first regular-season game date, but no such input file was present during this evaluation. The third-party historical weekly captures we located do not restore source timestamps, so they are not used. See [nflverse's depth-chart data dictionary](https://nflreadr.nflverse.com/articles/dictionary_depth_charts.html) and [availability schedule](https://github.com/nflverse/nflreadr/blob/main/vignettes/articles/nflverse_data_schedule.Rmd#L621-L625).

The historical snap comparison writes fold-selected residual rows and error summaries grouped by combine position, NFL position, draft status, and actual snap bucket. The selected regressors overpredict the zero-snap group by an average of about 121 snaps and the 1–99 snap group by about 192 snaps; they underpredict the 500-plus snap group by about 256 snaps. This regression-to-the-mean pattern is a priority for future modeling, but valid high snap outcomes are retained. Model selection for each fold uses inner training-year CV; held-out outcomes are used only for reporting those errors. The final 2024–2025 window is exported separately from the earlier development windows. It has been inspected in previous exploratory iterations, so it is not an untouched blind holdout. These files are `historical_first_season_error_rows.csv`, `historical_first_season_error_analysis.csv`, `historical_first_season_development_summary.csv`, and `historical_first_season_final_holdout.csv`.

## Reproduce locally

To reproduce the analysis, clone this repository, download the competition files from Kaggle into `data/raw/`, and leave the raw files unchanged. The `.gitignore` excludes competition data and generated outputs; do not force-add them.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Local prediction frontend

Start the HTML/CSS prediction interface from the repository root after preparing the historical modeling table:

```bash
source .venv/bin/activate
python src/prediction_app.py
```

Open `http://127.0.0.1:8000`. The app fits the best development-MAE model family for each combine position, tunes its settings with grouped draft-year CV, and orders the displayed inputs by that fitted model's feature importance. The estimate is first-season regular-season snaps. Inputs omitted in the form use position-specific historical medians or most common values. Historical MAE is shown beside the estimate as an error guide, not a guarantee. The app runs locally and does not save submitted profiles.

Download the additional snap-count source files to reproduce the first-season target:

```bash
mkdir -p data/external
curl -fL https://github.com/nflverse/nflverse-data/releases/download/players/players.csv -o data/external/nflverse_players.csv
curl -fL https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_2023.csv -o data/external/nflverse_snap_counts_2023.csv
curl -fL https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_2024.csv -o data/external/nflverse_snap_counts_2024.csv
curl -fL https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_2025.csv -o data/external/nflverse_snap_counts_2025.csv
curl -fL https://github.com/nflverse/nflverse-data/releases/download/combine/combine.csv -o data/external/nflverse_combine.csv
for year in {2013..2022}; do curl -fL "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_${year}.csv" -o "data/external/nflverse_snap_counts_${year}.csv"; done
# Optional, timestamped depth-chart input (available in the post-2024 schema)
curl -fL https://github.com/nflverse/nflverse-data/releases/download/depth_charts/depth_charts_2025.csv -o data/external/nflverse_depth_charts_2025.csv
```

In VS Code, select `.venv/bin/python` and the `Python (BDB 2027 Combine Signatures)` notebook kernel, then run notebooks `01_explore_traces.ipynb` through `04_flags_and_cases.ipynb` in order. Notebook 03 writes the player features, career-outcome modeling table, and `data/processed/first_season_snap_modeling_table.parquet`.

The exploratory scouting flags are model-disagreement prompts, not player recommendations. They have not been validated on a future draft class.

## Deploy on Render

The repository includes a Render Blueprint in `render.yaml`. Set the Render service root directory to the project root, then deploy the Blueprint. It installs dependencies from `requirements.txt`, starts the WSGI app with Gunicorn, binds to Render's `$PORT`, and checks `/api/schema`. The trained position models are packaged in `models/first_season_snap_models.joblib`, so serving does not require the ignored local Parquet tables. The artifact is tied to the scikit-learn version pinned in `requirements.txt`.

After changing the training data or model code, rebuild the packaged models locally with `python -m src.build_prediction_artifact`, review the artifact, and commit it with the code. Render deploys from the connected Git branch; it does not automatically upload changes from a local workspace.
