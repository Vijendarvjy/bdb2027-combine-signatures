# BDB 2027: Combine Signatures

An exploratory study of whether NFL Combine drill-tracking features add predictive information about players' career-to-date NFL snaps beyond conventional combine measurements.

## Current findings

The analysis covers 510 players from the 2023-2025 draft classes and creates 560 player-level features from traces across 56 drill names. In leave-one-draft-year-out validation, the tracking-augmented model had lower mean absolute error (MAE) in four of five combine position groups, but performed worse for defensive linemen. Mean held-out R-squared was negative for every group, so the results do not establish reliable predictive value.

| Combine group | Baseline MAE | Tracking-augmented MAE | Augmented mean R-squared |
| --- | ---: | ---: | ---: |
| DB | 576.6 | 539.8 | -0.19 |
| DL | 567.4 | 771.8 | -4.19 |
| OL | 647.6 | 641.8 | -0.24 |
| TE | 607.5 | 489.4 | -0.44 |
| WR | 610.0 | 547.8 | -0.84 |

MAE is measured in career snaps. The outcome is cumulative career-to-date snaps, not snaps over a fixed exposure window, so cross-cohort comparisons are exploratory.

## Data and method

The local analysis uses the Kaggle Big Data Bowl 2027 files `combine_tracking.csv`, `combine_results.csv`, `players.csv`, and `player_career_successes.csv`. Raw competition data, processed Parquet tables, and generated outputs are not published. The larger game-tracking and play files are not currently joined to the analysis.

For each player, drill, and attempt, the feature pipeline summarizes speed, acceleration, recorded distance, x-y path length, duration, and frame count; attempt-level summaries are aggregated by player and drill. The baseline uses combine measurements and position. The augmented Ridge model adds the tracking features. Validation holds out each draft class in turn.

## Reproduce locally

The public repository currently contains this README; the source code and notebooks remain in the local project directory. To reproduce the analysis, use the complete project source and download the competition files from Kaggle into `data/raw/`. Do not commit competition data.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

In VS Code, select `.venv/bin/python` and the `Python (BDB 2027 Combine Signatures)` notebook kernel, then run notebooks `01_explore_traces.ipynb` through `04_flags_and_cases.ipynb` in order. Notebook 03 writes `data/processed/player_features.parquet` and `data/processed/modeling_table.parquet`.

The exploratory scouting flags are model-disagreement prompts, not player recommendations. They have not been validated on a future draft class. See `writeup/link_to_doc.txt` for the detailed draft, results, and limitations.
