# Project file tree

```text
vu-data-analysis/
├── .gitignore                                      # Excludes local environments, caches and LaTeX build files.
├── README.md                                       # Project overview and reproduction instructions.
├── FILE_TREE.md                                    # Annotated inventory of the submitted repository.
├── requirements.txt                                # Python dependencies for the data and modelling pipeline.
├── requirements-lock.txt                           # Exact package versions from the verified environment.
├── download_judu_traffic.py                        # Downloads and validates monthly JUDU traffic records.
├── download_weather.py                             # Downloads hourly Vilnius weather and handles local time.
├── prepare_part2_data.py                           # Cleans traffic, joins weather and creates quality summaries.
├── benchmark_part2.py                              # Runs chronological baseline and Ridge models.
├── part3_analysis.py                               # Runs Part 3 EDA, quality sensitivity and feature extraction.
├── test_part3_analysis.py                           # Verifies DST coverage, exact lags and matched groups.
├── data/
│   ├── raw/
│   │   ├── judu/
│   │   │   └── judu_transporto_srautai_2025-09_to_2026-09.zip
│   │   │                                               # Validated monthly JUDU source archive.
│   │   └── weather/
│   │       ├── open_meteo_vilnius_2025-09-01_2026-09-30.json
│   │       │                                           # Original Open-Meteo response.
│   │       └── open_meteo_vilnius_metadata.json        # Weather request and processing metadata.
│   └── processed/
│       ├── judu_traffic_weather_hourly.parquet          # Final Part 2 joined modelling table.
│       └── part3_features/                            # Thirteen regenerated monthly Parquet feature tables.
├── results/
│   └── part3/                                       # Reproducible analytical evidence, not submission prose.
│       ├── analysis_run.json                        # Input hash, settings, versions and rain comparison results.
│       ├── input_schema.csv                         # Input dtypes and missing-value counts.
│       ├── eligibility_waterfall.csv                # Our sequential Part 2 filters and exact retained-row counts.
│       ├── detector_month_coverage.csv              # Full detector/month grid, including absent months.
│       ├── monthly_coverage.csv                     # Active points and fixed-network completeness.
│       ├── stable_training_points.csv               # Training-only consistent-coverage cohort.
│       ├── training_quality_thresholds.csv          # Training median/MAD references per detector and hour.
│       ├── flagged_high_counts.csv                  # Contextual outlier candidates for investigation.
│       ├── target_distribution.csv                  # Count quantiles before/after contextual screening.
│       ├── target_robust_summary.csv                # Median, IQR, MAD, skewness and kurtosis.
│       ├── weekday_hour_profile.csv                 # Training count patterns by weekday and hour.
│       ├── weather_distribution.csv                 # Weather summaries from unique training hours.
│       ├── weather_correlations.csv                 # Numeric weather Pearson correlation matrix.
│       ├── weather_pca_variance.csv                 # PCA explained and cumulative variance.
│       ├── weather_pca_loadings.csv                 # Standardized weather PCA component coefficients.
│       ├── rain_matched_*.csv                       # Audit tables for three comparison cohorts.
│       ├── rain_comparison_summary.csv              # Matched differences and month-block bootstrap ranges.
│       ├── feature_schema.csv                       # Names and dtypes of extracted features.
│       ├── lag_availability.csv                     # Missing exact-time lags by split.
│       └── *.png                                    # Eight regenerated coverage, traffic and weather plots.
└── reports/
    ├── data_dictionary.md                           # Field definitions, units and time-handling notes.
    ├── coverage_report.csv                          # Overall data-quality summary.
    ├── coverage_by_month.csv                        # Monthly observation and detector coverage.
    ├── benchmark_metrics.csv                        # MAE, RMSE and R-squared benchmark results.
    └── benchmark_run.json                           # Train/test periods and model configuration.
```

The submitted source tree contains the Part 1, Part 2 and Part 3 data, code and
reproducibility material. Report documents and their private generation files,
local virtual environments, caches, temporary renders and superseded datasets
are excluded.
