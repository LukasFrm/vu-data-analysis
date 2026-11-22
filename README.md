# Vilnius road traffic and weather

This repository contains Parts 1, 2 and 3 of a Vilnius University data-analysis
project. It documents dataset selection and quality analysis, then implements
the data-collection, processing and baseline-modelling workflow. The research
subject is Vilnius **road traffic**, with weather used as contemporaneous
predictive information.

See [`FILE_TREE.md`](FILE_TREE.md) for an annotated inventory of the project files.

## Data period

- JUDU traffic: 2025-09-01 through 2026-09-30
- Open-Meteo weather: the same period
- Traffic target: published hourly `count` for each measurement point

## Data pipeline

```mermaid
flowchart LR
	JUDU["JUDU ArcGIS traffic table"] --> Monthly["13 monthly CSVs<br/>7,008,072 source rows"]
	Segments["JUDU ArcGIS segment layer"] --> Lookup["Measurement-point lookup<br/>latest label and name variants"]
	Monthly --> Archive["JUDU ZIP archive"]
	Lookup --> Archive

	Archive --> TrafficPrep["Normalize and validate traffic<br/>Join segment labels by measurement point<br/>Collapse duplicate detector-hour keys<br/>Average counts only within duplicate keys"]
	TrafficPrep --> TrafficHourly["Temporary traffic Parquet<br/>7,008,069 detector-hour rows"]

	OpenMeteo["Open-Meteo hourly API"] --> RawWeather["Raw JSON response<br/>Request metadata"]
	RawWeather --> WeatherPrep["Convert UTC epochs to Vilnius local time<br/>Collapse repeated autumn hour:<br/>sum precipitation, rain, snowfall<br/>mean continuous values; max weather code"]
	WeatherPrep --> WeatherHourly["Temporary hourly weather Parquet<br/>One row per local timestamp"]

	TrafficHourly --> Merge["Left join on local timestamp<br/>Derive hour, weekday, month, time slot<br/>Set road, count, and model eligibility flags"]
	WeatherHourly --> Merge
	Merge --> Joined["Merged traffic-weather Parquet"]
	Merge --> Coverage["Overall and monthly coverage CSVs"]
	Joined --> Eligible
	Joined --> Coverage3
	Joined --> Training3
	Joined --> Features3

	subgraph Part2["Part 2: benchmark prediction"]
		Eligible["Keep model-eligible rows<br/>with non-missing counts"]
		Eligible --> Split["Chronological split: 1 July 2026<br/>Train: Sep 2025-Jun 2026<br/>Test: Jul-Sep 2026"]
		Split --> Shared["Retain 946 detectors<br/>appearing in both train and test"]
		Shared --> Benchmark["Fit training-only baselines and Ridge models<br/>Predict and evaluate test observations"]
		Benchmark --> Metrics["Benchmark metrics CSV<br/>Run metadata JSON"]
	end

	subgraph Part3["Part 3: exploration and feature preparation"]
		Coverage3["Full-period coverage audit<br/>Select 323 stable points using training only<br/>At least 80% eligible coverage in every training month"]
		Training3["Training observations before 1 July 2026<br/>Fit contextual median/MAD count thresholds"]
		Training3 --> Explore3["Training-period EDA<br/>Count distributions and weekday/hour profiles<br/>Unique-hour weather correlations and standardized PCA"]
		Training3 --> Rain3["Matched training rain/dry comparisons<br/>Original-eligible, screened and stable cohorts<br/>Month-block bootstrap sensitivity"]
		Coverage3 --> Rain3
		Features3["Export 13 monthly feature tables<br/>Cyclic time, weather and interactions<br/>Exact 1h, 24h and 168h traffic lags"]
		Training3 -->|Training-fitted quality references| Features3
		Coverage3 -->|Training-only cohort flag| Features3
		Coverage3 --> Evidence3["Part 3 CSV evidence, figures and run metadata<br/>Feature schema and lag-availability summaries"]
		Explore3 --> Evidence3
		Rain3 --> Evidence3
		Features3 --> Evidence3
	end
```

The traffic and weather Parquet files shown as temporary are removed after the
merge succeeds. The merged Parquet dataset and reports are retained.

Part 3 reads the merged dataset independently of the benchmark; it does not train
a new predictive model or overwrite Part 2 results. Its feature tables retain all
rows with explicit quality flags. Test-period lags assume a rolling prediction
setup with earlier actual counts available, not a fixed-origin quarter forecast.

## Run

Run these commands from the `vu-data-analysis/` source folder:

The checked environment uses Python 3.14.8; `requirements-lock.txt` captures its
exact installed versions. Use `pip install -r requirements-lock.txt` for that
environment, or the general dependency list below for a compatible interpreter.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_weather.py
python prepare_part2_data.py
python benchmark_part2.py
```

The validated JUDU archive is already included. To reacquire it, run
`python download_judu_traffic.py --force` before the preparation step.

Generated outputs:

- `data/processed/judu_traffic_weather_hourly.parquet`
- `reports/coverage_report.csv`
- `reports/coverage_by_month.csv`
- `reports/benchmark_metrics.csv`
- `reports/benchmark_run.json`

Included field documentation:

- `reports/data_dictionary.md`

The train/test split is chronological. Results describe predictive performance and association, not causal effects of weather.

## Part 3: exploration, transformations and features

From the existing joined dataset, run:

```bash
python part3_analysis.py
python -m unittest test_part3_analysis -v
```

The first command writes analytical evidence to `results/part3/` and 13 monthly
feature tables to `data/processed/part3_features/`. It does not overwrite Part 2
inputs or metrics. To regenerate only the evidence, use `--skip-features`.
Run the Part 2 sequence above first if the joined dataset is unavailable.
Part 3 covers source coverage and missing detector-hours, count distributions,
weekday/hour profiles, weather correlations, weather PCA and matched rain/dry
comparisons and feature extraction.

EDA and learned quality thresholds use data before 1 July 2026. Coverage audits
also display the later period, explicitly as a data-quality check. Stable points
must have at least 80% eligible coverage in **every training month**, including
months with no records; this is stricter than Part 2's shared-ID filter.
The threshold is configurable with `--minimum-coverage`.

The contextual count screen uses each detector/local hour's training log-count
median and MAD. It flags high values above `max(1000, exp(median + 8 *
max(1.4826 * MAD, 0.1)) - 1)`. These are investigation candidates, not confirmed
sensor errors: original counts remain, and rain comparisons are reported both
with and without this screen. A 10,000-count cutoff is inherited from Part 2
and remains an assumption, not a lane-capacity finding.

Rain comparisons match detector, calendar month, weekday and clock hour, exclude
snow, require at least two rainy and two dry observations in each matched group,
and weight groups equally. Uncertainty is explored by resampling entire calendar
months, keeping all detectors together within a month, rather than pretending
each detector experienced independent weather. The bootstrap holds matching
fixed and has few month blocks, so its ranges are approximate descriptive
sensitivity measures. Holidays, events, roadworks and other weather remain
uncontrolled. Source outages remain unexplained.
### Feature definitions and availability

| Feature family | Definition / intended use |
|---|---|
| `weekday_hour` | Monday=0, then `weekday * 24 + hour`; categorical |
| `hour_sin/cos`, `weekday_sin/cos`, `annual_sin/cos` | Cyclic time features; annual cycle uses 365.2425 days |
| `is_weekend` | Saturday or Sunday |
| `is_morning_peak`, `is_evening_peak` | Weekdays at hours 7-9 and 16-18 inclusive; chosen calendar definitions |
| `is_rain`, `is_snow`, `is_freezing` | Rain >0; snowfall/depth >0; temperature <=0; preserve missing weather |
| `rain_x_*` | Rain interactions with temperature and peak-hour flags |
| `count_lag_1h/24h/168h` | Same point's eligible count at an exact earlier local-clock key; missing keys stay missing |
| `log1p_vehicle_count` | Optional transformed **target**, not an input feature; inverse predictions with `expm1` |
| `part3_eligible` | Outcome-quality flag, for filtering only, never a predictor |
| `stable_training_point`, `partition` | Cohort and chronological split metadata, not prediction inputs |

Lag features are for a rolling next-hour setup where the previous hour's count is
already known, not a fixed-origin forecast of the entire test quarter. Local-clock
lags inherit Part 2's collapsed autumn hour. Observed weather is contemporaneous
information, not a weather forecast. Any future model's imputer, scaler, encoder,
feature selection and tuning must be fitted within training/validation folds.
Keep July-September as the holdout; no new model is fitted or scored in Part 3.
Weather PCA is fitted to unique training weather hours, excludes categorical WMO
codes, and is exploratory rather than evidence that components predict traffic.

`analysis_run.json` records settings, dependency versions and the input SHA-256;
CSV tables retain matching counts and quality thresholds, and PNGs can be
regenerated by the script. No external API access is needed to run Part 3.
