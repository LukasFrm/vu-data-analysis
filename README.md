# Vilnius road traffic and weather

Does knowing the weather improve hourly traffic predictions in Vilnius once we
know the detector and time of week? This Vilnius University Data Analysis
project follows the question from dataset selection through a working model
demo (Parts 1-5). Each JUDU count measures vehicle passages at one detector
during one hour. A vehicle can cross several detectors, so adding the counts
would overstate the number of distinct vehicles.

**Result.** In the July-September 2026 test period, the neural network with
time, detector and recent counts achieved a mean absolute error (MAE) of
**30.20 passages per detector-hour**. Adding weather increased it to **31.07**.
[All nine test results](#recorded-results) use the same 1,775,683 observations.

## Part 5 quick start

If you have the project ZIP, extract it, open the folder containing `demo.py`
and skip the clone step. For a Git checkout of [the project](https://github.com/LukasFrm/vu-data-analysis),
use the following commands and check that your version includes `demo.py`.

```bash
git clone https://github.com/LukasFrm/vu-data-analysis.git
cd vu-data-analysis
```

From that directory, create a fresh environment. The commands below use
macOS/Linux and the tested Python 3.14.8 environment. The Part 4 lock file
includes the dependencies for **all five parts**.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-part4-lock.txt
python demo.py
```

In Windows PowerShell, use `py -3.14 -m venv .venv` and
`.\.venv\Scripts\Activate.ps1` for the first two commands. If the exact wheels
are unavailable for your platform, try `python -m pip install -r requirements.txt`
in a new environment. The unpinned versions may give different results. After
installation all three modes work offline on CPU. No API key, GPU or separate
training step is needed for the two replay modes.

### Explore a day

Open **`runs/2026-07-01/demo.html`** in a browser. Select a street or detector
ID and switch between the four fitted networks. The chart and hourly table
show that detector. The score table covers the entire day at all
eligible sites. Gaps mark hours without an eligible reading. The viewer embeds its data and
needs no server.

- The first day has **11,814 detector-hours at 663 sites**. The history
  network's MAE is **43.25** for that day. Its full-quarter MAE is **30.20**.
- At detector **1**, 08:00, the observed count is **1,282**. The history model
  predicts **1,015.24** using earlier counts of **859**, **999** and **174**
  from 1, 24 and 168 hours before. Inspect `predictions.csv` in the same folder
  for those lags, rainfall, observations and all four predictions.
- To see how the plot handles missing hours, run
  `python demo.py --date 2026-08-27`. Choose any day from 1 July through
  30 September 2026. Each date gets its own directory.

### Check the full experiment

| Command | What it does | Default output |
|---|---|---|
| `python demo.py` | Read the joined data with seven days of lookback and score 1 July with the four included checkpoints | `runs/2026-07-01/` with HTML and CSV files |
| `python demo.py --holdout` | Recompute four networks' predictions for the quarter and check row counts, MAE, RMSE and R² | `runs/holdout/metrics.csv` and `predictions.parquet` |
| `python demo.py --reproduce` | Rebuild from the archived JUDU ZIP and weather JSON, rerun Parts 2-4 and check results | `runs/reproduction/` with data, reports, analysis, trained models and predictions |
| `python -m unittest discover -v` | Test features, chronological splitting, training, checkpoint replay, the demo and result comparisons | Terminal |

Both replays took under 10 seconds on the tested Mac after installation.
Allow about 10 minutes on a similar CPU for full retraining. The full run uses seed 42, four CPU threads
and a batch size of 8,192. It builds its own joined table and trains fresh
networks without reading the bundled model weights. Existing reference data
and results remain untouched.

Replay modes refresh their default outputs. For a second full run use
`python demo.py --reproduce --output runs/second`. Any explicit output must
be empty or new. Run `python demo.py --help` for the available options.

### What gets verified

The full command finishes with `Reproduction checks passed` after comparing
the following files with the reference results. A mismatch raises an error and
keeps the outputs for inspection. Counts, labels, selected model and epoch
numbers must match exactly. Floating-point comparisons use absolute and
relative tolerances of `1e-5`. Elapsed times and file encoding can vary.
Different CPUs or package versions may change optimization and the selected
epoch. For a failed comparison, check the versions and split counts in the
new `results/part4/run.json` first.

| Evidence inside the run directory | Check |
|---|---|
| `reports/coverage_report.csv`, `reports/benchmark_metrics.csv` | 7,008,072 source records, 7,008,069 merged rows and four benchmark scores |
| `results/part3/analysis_run.json`, `rain_comparison_summary.csv`, `weather_pca_variance.csv` | 323 consistently reporting sites, matched rain comparisons and explained variance |
| `results/part4/metrics.csv`, `validation_selection.json`, `weather_ablation.csv` | Nine validation and test scores, four selected epochs, the selected network and paired weather differences |

The training curves, residual plots and monthly comparisons are in the new
`results/part4/` directory. The fitted networks in `models/` at the project
root are copies of the final Part 4 checkpoints. Each carries its own fitted
encoder and target scale. The demo retains eligible rows at training-known
sites and forms lag features **before** trimming the requested time window.
Earlier observed test counts can inform later predictions. Historical weather
comes from the target hour, so this is a retrospective replay.

See [the annotated file tree](FILE_TREE.md) for code and evidence locations.
The remaining sections describe the data, methods and individual stage commands.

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
	Joined --> Inputs4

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

	subgraph Part4["Part 4: neural-network training and evaluation"]
		Inputs4["Static eligibility and finite nonnegative counts<br/>Regenerate time/weather features and exact past lags<br/>Do not reuse Part 3 learned quality/cohort flags"]
		Inputs4 --> Fit4["Fit: Sep 2025-Mar 2026<br/>Training-only encoding, imputation and scaling<br/>Four ANN variants with/without weather and history"]
		Fit4 --> Validation4["Validate: Apr-Jun 2026 at known sites<br/>Select epoch per model by validation MAE<br/>Freeze model choices"]
		Validation4 --> Refit4["Refit: Sep 2025-Jun 2026<br/>Fresh preprocessing and networks<br/>Fixed selected epoch count"]
		Refit4 --> Test4["Evaluate: Jul-Sep 2026 at known sites<br/>Compare ANNs and refitted baselines on identical rows"]
		Test4 --> Evidence4["Metrics, losses, paired weather comparisons<br/>Residual diagnostics, predictions and checkpoints"]
	end
```

The traffic and weather Parquet files shown as temporary are removed after the
merge succeeds. The merged Parquet dataset and reports are retained.

Part 3 reads the merged dataset independently of the benchmark; it does not train
a new predictive model or overwrite Part 2 results. Its feature tables retain all
rows with explicit quality flags. Test-period lags assume a rolling prediction
setup with earlier actual counts available, not a fixed-origin quarter forecast.

## Part 2 processing and benchmarks

For a standalone rebuild in the project directory, use the activated environment
above. These individual commands replace the joined table and benchmark reports.
The Part 5 full run instead places them in its own directory.

```bash
python download_weather.py --offline
python prepare_part2_data.py
python benchmark_part2.py
```

The validated JUDU archive and original weather response are included.
To request new source data, run `python download_judu_traffic.py --force` and
omit `--offline` when running `download_weather.py`. Live sources may change.
The older `requirements-lock.txt` records the environment for Parts 1-3.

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

The first two principal components explain 52.06% of the variance in the
eight standardized weather variables. The first loads most strongly on
precipitation and rain. The second contrasts warmer hours with greater snow
depth. Six components capture 96.93% of the variance. The networks use the
original weather fields to keep the input comparison interpretable.
For the original eligible cohort, 94,076 matched groups give a mean rainy
minus dry difference of 0.32 passages per detector-hour. The month-block
range spans -10.33 to 10.62, so the direction is uncertain.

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

## Part 4: neural-network modelling

Part 4 uses a custom PyTorch ANN (artificial neural network), with detector and
weekday-hour embeddings, two hidden layers of 64 and 32 units, and a nonnegative
output. Four predefined variants separate the contributions of weather and
recent traffic:

| Model | Inputs beyond detector and time |
|---|---|
| `ann_time_site` | None |
| `ann_time_site_weather` | Nine weather variables, condition flags and rain interactions |
| `ann_time_site_history` | `log1p` counts at exact 1 h, 24 h and 168 h local-clock lags |
| `ann_time_site_weather_history` | Both weather and traffic history |

The pipeline reads the Part 2 merged table and regenerates deterministic Part 3
features. It retains `model_eligible` rows with finite, nonnegative targets.
Part 3 used April-June data to set outlier thresholds and identify consistently
reporting detectors. Reusing those decisions would let the Part 4 validation
period influence which September-March rows entered training. Part 4 uses the
inherited eligibility rules. Missing lags remain missing before training-fitted
imputation.

Training uses September 2025-March 2026. April-June validation selects the epoch
with the lowest MAE (mean absolute error) for each variant and the model used for
detailed diagnostics. Category mappings, medians and scaling are fitted only on
training rows. Each variant is then refitted from scratch on September-June for
its selected number of epochs, before evaluating July-September. Evaluation
retains sites present in the corresponding training period; training sites are
not selected using the evaluation data. Excluded rows and sites are recorded in
`run.json`.

The full training loop uses a PyTorch `TensorDataset` and `DataLoader` with
shuffled minibatches, normalized-target MSE (mean squared error), backpropagation,
AdamW and saved checkpoints. Validation and testing read contiguous batches in
evaluation order. Validation runs use early stopping. Refitting uses the selected
epoch count. All models are evaluated on the same eligible holdout rows using
MAE, RMSE (root mean squared error), R² and signed mean error. The baselines use
the same training data. They include a global mean, a detector/weekday-hour
historical mean, 1-hour and 24-hour persistence with historical-mean fallbacks,
and linear regression on the raw 1-, 24- and 168-hour lags. The linear regression
uses training-median imputation and missingness indicators. Its predictions have
a zero lower bound.

Weather ablations compare paired errors with and without weather, both overall
and for rainy/dry observations. Historical weather supports retrospective,
contemporaneous prediction; Open-Meteo supplies gridded reanalysis/model data,
not a local station's direct readings ([source](https://open-meteo.com/en/docs/historical-weather-api)).
History variants also assume earlier actual counts are available in
a rolling setup. These are predictive comparisons, not estimates of a causal
weather effect. April-June was explored in Part 3 and July-September was already
tested in Part 2, so these reused periods are not a fresh external evaluation.
The run uses one random seed and one holdout period, with uneven
detector coverage; holidays, events and roadworks remain outside these models.

### Recorded results

All nine models were evaluated on the same **1,775,683 detector-hour rows** in
July-September 2026. MAE and RMSE are in vehicle passages per detector-hour.

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| Global mean | 266.23 | 369.45 | -0.001 |
| Detector/weekday-hour historical mean | 60.15 | 125.96 | 0.884 |
| 1-hour persistence | 62.88 | 127.16 | 0.881 |
| 24-hour persistence | 65.93 | 153.27 | 0.828 |
| Linear lag regression | 49.33 | 103.26 | 0.922 |
| ANN: time/site | 61.73 | 125.87 | 0.884 |
| ANN: time/site + weather | 64.13 | 131.05 | 0.874 |
| ANN: time/site + history | 30.20 | 71.68 | 0.962 |
| ANN: time/site + weather/history | 31.07 | 72.91 | 0.961 |

The history-only ANN was selected by validation MAE and achieved the lowest
holdout error. In the pair without history, weather lowered validation MAE from
**58.26** to **58.05** and raised holdout MAE from **61.73** to **64.13**. In the pair
with history, weather raised holdout MAE by **0.87**. The rainy comparison spans
**615 distinct clock hours**. Full values and paired comparisons are in
`results/part4/metrics.csv` and `results/part4/weather_ablation.csv`.

### Reproduce training and evaluation

Skip environment creation if you already completed the Part 5 quick start.
The Part 4 lock file records the checked Python 3.14.8 environment with PyTorch
2.15.0. From the source folder:

```bash
python3.14 -m venv .venv-part4
source .venv-part4/bin/activate
pip install -r requirements-part4-lock.txt
python -m unittest test_part4_data test_part4_model -v
```

If `data/processed/judu_traffic_weather_hourly.parquet` is missing, rebuild it
before training. Prepare the hourly weather parquet from the committed
Open-Meteo JSON, then merge it with the bundled JUDU archive. Both steps run
offline.

```bash
python download_weather.py --offline
python prepare_part2_data.py
```

Train and evaluate the models using the joined input.

```bash
python part4_model.py --output results/part4_reproduction
```

The training command uses CPU, four threads and seed 42 by default. It writes to
`results/part4_reproduction/`. Choose a new output directory for another run.
Use `--overwrite` to replace an existing run. A small pipeline check can use
`--smoke-rows 30000 --epochs 3 --output results/part4_smoke`; its sampled results
are not comparable to the full-data evaluation.

The output includes metrics and epoch histories, split and environment metadata,
feature definitions, validation choices, final and validation checkpoints,
holdout predictions, monthly/weather comparisons and four diagnostic figures.
The repository includes compact CSV/JSON evidence and final checkpoints.
Training regenerates the predictions, figures and both sets of checkpoints.

### Use a saved model

For example, predict one day using the fitted weather/history variant:

```bash
python part4_model.py \
  --predict-checkpoint results/part4_reproduction/models/final/ann_time_site_weather_history.pt \
  --prediction-start 2026-07-01 --prediction-end 2026-07-02 \
  --output results/part4_prediction_day.parquet
```

Each checkpoint contains model weights, feature preprocessing and target scaling.
Provide the merged input, including preceding hours needed for history, through
`--input` when using another file. Prediction mode returns rows in the requested
date range; it does not apply the evaluation cohort restriction. Unknown
categories use the reserved encoding; their predictions fall outside the
known-site evaluation scope. Filter `evaluation_eligible` and match detector-hour
keys to reproduce the reported holdout predictions.
