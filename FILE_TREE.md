# Project file tree

```text
vu-data-analysis/
├── .gitignore                                        # Excludes local environments, caches and LaTeX build files.
├── README.md                                         # Project overview and reproduction instructions.
├── FILE_TREE.md                                      # Annotated inventory of the submitted repository.
├── requirements.txt                                  # Python dependencies for the data and modelling pipeline.
├── requirements-lock.txt                             # Original dependency versions for Parts 1-3.
├── requirements-part4.txt                            # Part 4 dependencies, including PyTorch.
├── requirements-part4-lock.txt                       # Verified dependency versions for the full Part 5 run.
├── demo.py                                           # Part 5 entry point for daily replay, holdout and full reproduction.
├── demo_template.html                                # Offline detector viewer populated with one day's predictions.
├── part5_replay.py                                   # Runs final checkpoints on known sites and builds daily views.
├── part5_pipeline.py                                 # Rebuilds the joined data, benchmarks, EDA and neural networks.
├── part5_checks.py                                   # Compares regenerated results with the reference tables.
├── test_part5_demo.py                                # Checks lookback, CLI safeguards and the real one-day run.
├── test_part5_checks.py                              # Checks tolerance, model identity, row counts and selection.
├── models/
│   └── ann_*.pt                                      # Four bundled final Part 4 checkpoints for inference.
├── runs/                                             # Generated locally by demo.py, excluded from version control.
├── download_judu_traffic.py                          # Downloads and validates monthly JUDU traffic records.
├── download_weather.py                               # Prepares archived or newly downloaded hourly Vilnius weather.
├── prepare_part2_data.py                             # Cleans traffic, joins weather and creates quality summaries.
├── benchmark_part2.py                                # Runs chronological baseline and Ridge models.
├── part3_analysis.py                                 # Runs Part 3 EDA, quality sensitivity and feature extraction.
├── test_part3_analysis.py                            # Verifies DST coverage, exact lags and matched groups.
├── part4_data.py                                     # Builds static eligibility, features, lags and training-fitted encoders.
├── part4_model.py                                    # Trains, validates, refits, evaluates and reloads custom neural networks.
├── part4_diagnostics.py                              # Generates learning curves, residual plots and comparison tables.
├── test_part4_data.py                                # Verifies chronological splits, lag direction and preprocessing isolation.
├── test_part4_model.py                               # Verifies model fitting, metrics and checkpoint reproduction.
├── data/
│   ├── raw/
│   │   ├── judu/
│   │   │   └── judu_transporto_srautai_2025-09_to_2026-09.zip
│   │   │                                             # Validated monthly JUDU source archive.
│   │   └── weather/
│   │       ├── open_meteo_vilnius_2025-09-01_2026-09-30.json
│   │       │                                         # Original Open-Meteo response.
│   │       └── open_meteo_vilnius_metadata.json      # Weather request and processing metadata.
│   └── processed/
│       ├── judu_traffic_weather_hourly.parquet       # Final Part 2 joined modelling table.
│       └── part3_features/                           # Thirteen regenerated monthly Parquet feature tables.
├── results/
│   ├── part3/                                        # Reproducible analytical evidence, not submission prose.
│   │   ├── analysis_run.json                         # Input hash, settings, versions and rain comparison results.
│   │   ├── input_schema.csv                          # Input dtypes and missing-value counts.
│   │   ├── eligibility_waterfall.csv                 # Our sequential Part 2 filters and exact retained-row counts.
│   │   ├── detector_month_coverage.csv               # Full detector/month grid, including absent months.
│   │   ├── monthly_coverage.csv                      # Active points and fixed-network completeness.
│   │   ├── stable_training_points.csv                # Training-only consistent-coverage cohort.
│   │   ├── training_quality_thresholds.csv           # Training median/MAD references per detector and hour.
│   │   ├── flagged_high_counts.csv                   # Contextual outlier candidates for investigation.
│   │   ├── target_distribution.csv                   # Count quantiles before/after contextual screening.
│   │   ├── target_robust_summary.csv                 # Median, IQR, MAD, skewness and kurtosis.
│   │   ├── weekday_hour_profile.csv                  # Training count patterns by weekday and hour.
│   │   ├── weather_distribution.csv                  # Weather summaries from unique training hours.
│   │   ├── weather_correlations.csv                  # Numeric weather Pearson correlation matrix.
│   │   ├── weather_pca_variance.csv                  # PCA explained and cumulative variance.
│   │   ├── weather_pca_loadings.csv                  # Standardized weather PCA component coefficients.
│   │   ├── rain_matched_*.csv                        # Audit tables for three comparison cohorts.
│   │   ├── rain_comparison_summary.csv               # Matched differences and month-block bootstrap ranges.
│   │   ├── feature_schema.csv                        # Names and dtypes of extracted features.
│   │   ├── lag_availability.csv                      # Missing exact-time lags by split.
│   │   └── *.png                                     # Eight regenerated coverage, traffic and weather plots.
│   └── part4/                                        # Neural-network experiment evidence and regenerated outputs.
│       ├── run.json                                  # Input/code hashes, settings, versions and split exclusions.
│       ├── metrics.csv                               # Validation and holdout metrics for all models.
│       ├── history.csv                               # Epoch losses, validation metrics and training times.
│       ├── validation_selection.json                 # Model and epoch choices frozen before holdout evaluation.
│       ├── feature_schema.csv                        # Explicit predictor allowlist for each model variant.
│       ├── monthly_metrics.csv                       # Holdout performance by month.
│       ├── weather_metrics.csv                       # Performance for overlapping weather conditions.
│       ├── weather_ablation.csv                      # Paired MAE differences when weather inputs are added.
│       ├── predictions.parquet                       # Regenerated row-level holdout predictions and actual counts.
│       ├── models/
│       │   ├── validation/                           # Best validation checkpoints, encoders and epoch histories.
│       │   └── final/                                # Refit checkpoints, encoders and fixed-epoch histories.
│       ├── learning_curves.png                       # Regenerated training and validation RMSE curves.
│       ├── metric_comparison.png                     # Regenerated comparison of holdout MAE, RMSE and R².
│       ├── residual_diagnostics.png                  # Regenerated diagnostics for the validation-selected model.
│       └── monthly_mae.png                           # Regenerated monthly holdout MAE comparison.
└── reports/
    ├── data_dictionary.md                            # Field definitions, units and time-handling notes.
    ├── coverage_report.csv                           # Overall data-quality summary.
    ├── coverage_by_month.csv                         # Monthly observation and detector coverage.
    ├── benchmark_metrics.csv                         # MAE, RMSE and R-squared benchmark results.
    └── benchmark_run.json                            # Train/test periods and model configuration.
```

The source tree contains the Parts 1-5 data, code and
reproducibility material. Report documents and their private generation files,
local virtual environments, caches, temporary renders and superseded datasets
are excluded.

Part 4's CSV/JSON evidence is retained for inspection. The four final weights
and fitted encoders are also available as checkpoints in the top-level `models/`
directory. The nested Part 4 model directories, predictions and plots above
are generated during training. `python demo.py --reproduce` creates the
corresponding `data/`, `reports/` and `results/` directories under
`runs/reproduction/`. The standalone ZIP omits the redundant unpacked JUDU
CSVs and generated monthly Part 3 feature tables. Both are recoverable from
the included raw archive and code.
