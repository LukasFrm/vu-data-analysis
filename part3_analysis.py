#!/usr/bin/env python3
"""Reproduce Part 3 EDA, quality sensitivity checks and hourly features."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler


BASE_DIR = Path(__file__).resolve().parent
SPLIT = pd.Timestamp("2026-07-01")
WEATHER = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "rain",
    "snowfall", "snow_depth", "cloud_cover", "wind_speed_10m", "weather_code",
]
INPUT_COLUMNS = [
    "measurementpoint", "timestamp_local", "vehicle_count", "segment_name",
    "model_eligible", *WEATHER,
]


def expected_hours(start: pd.Timestamp, end: pd.Timestamp) -> pd.DatetimeIndex:
    """Unique local-clock keys: omit the spring gap, collapse autumn repeats."""
    return pd.date_range(
        start.tz_localize("Europe/Vilnius"),
        end.tz_localize("Europe/Vilnius"), freq="h",
    ).tz_localize(None).unique()


def detector_coverage(data: pd.DataFrame) -> pd.DataFrame:
    start = data.timestamp_local.min().to_period("M").start_time
    end = data.timestamp_local.max().to_period("M").end_time.floor("h")
    months = pd.period_range(start, end, freq="M")
    points = np.sort(data.measurementpoint.unique())
    keys = pd.MultiIndex.from_product([points, months], names=["measurementpoint", "period"])
    counts = data.assign(period=data.timestamp_local.dt.to_period("M")).groupby(
        ["measurementpoint", "period"], observed=True,
    ).agg(observed_hours=("timestamp_local", "size"), eligible_hours=("model_eligible", "sum"))
    result = counts.reindex(keys, fill_value=0).reset_index()
    denominators = {m: len(expected_hours(m.start_time, m.end_time.floor("h"))) for m in months}
    result["expected_hours"] = result.period.map(denominators).astype(int)
    result["coverage"] = result.observed_hours / result.expected_hours
    result["eligible_coverage"] = result.eligible_hours / result.expected_hours
    result["period"] = result.period.astype(str)
    return result


def quality_thresholds(train: pd.DataFrame) -> pd.DataFrame:
    frame = train.loc[train.model_eligible & train.vehicle_count.ge(0), [
        "measurementpoint", "timestamp_local", "vehicle_count",
    ]].copy()
    frame["hour"] = frame.timestamp_local.dt.hour
    frame["log_count"] = np.log1p(frame.vehicle_count)
    group = frame.groupby(["measurementpoint", "hour"], observed=True)
    frame["centre"] = group.log_count.transform("median")
    frame["absolute_deviation"] = (frame.log_count - frame.centre).abs()
    result = frame.groupby(["measurementpoint", "hour"], observed=True).agg(
        log_median=("log_count", "median"), log_mad=("absolute_deviation", "median"),
        reference_rows=("vehicle_count", "size"),
    ).reset_index()
    result["upper_count_threshold"] = np.maximum(
        1000, np.expm1(result.log_median + 8 * np.maximum(1.4826 * result.log_mad, 0.1)),
    )
    return result


def eligibility_waterfall(data: pd.DataFrame) -> pd.DataFrame:
    """Reconstruct our Part 2 rule, sequentially, without double-counting removals."""
    keep = pd.Series(True, index=data.index)
    steps = [("Joined unique detector-hours", keep.copy()),
             ("Require segment label", data.segment_name.notna()),
             ("Exclude labels containing mygtuk", ~data.segment_name.str.contains("mygtuk", case=False, na=False)),
             ("Require count <= 10000", data.vehicle_count.le(10000)),
             ("Require at least one weather value", ~data[WEATHER].isna().all(axis=1))]
    rows = []
    for label, criterion in steps:
        previous = int(keep.sum())
        keep &= criterion.fillna(False)
        rows.append({"step": label, "removed_at_step": previous-int(keep.sum()),
                     "remaining_rows": int(keep.sum()), "rule_owner": "project preprocessing"})
    if not np.array_equal(keep.to_numpy(dtype=bool), data.model_eligible.to_numpy(dtype=bool)):
        raise ValueError("Reconstructed eligibility differs from Part 2 model_eligible")
    return pd.DataFrame(rows)


def rain_comparison(frame: pd.DataFrame, subset: str) -> tuple[pd.DataFrame, dict]:
    valid = frame.loc[
        frame.rain.notna() & frame.snowfall.eq(0) & frame.snow_depth.eq(0),
        ["measurementpoint", "timestamp_local", "vehicle_count", "rain"],
    ].copy()
    valid["month"] = valid.timestamp_local.dt.to_period("M").astype(str)
    valid["weekday_hour"] = valid.timestamp_local.dt.day_of_week * 24 + valid.timestamp_local.dt.hour
    valid["rainy"] = valid.rain.gt(0)
    strata = ["measurementpoint", "month", "weekday_hour"]
    groups = valid.groupby(strata + ["rainy"], observed=True).vehicle_count.agg(["mean", "size"])
    dry = groups.xs(False, level="rainy").rename(columns={"mean": "dry_mean", "size": "dry_rows"}) if False in groups.index.get_level_values("rainy") else pd.DataFrame(columns=["dry_mean", "dry_rows"], index=pd.MultiIndex.from_tuples([], names=strata))
    wet = groups.xs(True, level="rainy").rename(columns={"mean": "rain_mean", "size": "rain_rows"}) if True in groups.index.get_level_values("rainy") else pd.DataFrame(columns=["rain_mean", "rain_rows"], index=pd.MultiIndex.from_tuples([], names=strata))
    matched = dry.join(wet, how="inner").reset_index()
    matched = matched.loc[matched.dry_rows.ge(2) & matched.rain_rows.ge(2)].copy()
    matched["difference"] = matched.rain_mean - matched.dry_mean
    matched["subset"] = subset
    dry_mean = float(matched.dry_mean.mean()) if len(matched) else None
    wet_mean = float(matched.rain_mean.mean()) if len(matched) else None
    summary = {
        "subset": subset, "matched_strata": len(matched),
        "dry_mean_equal_stratum_weight": dry_mean,
        "rain_mean_equal_stratum_weight": wet_mean,
        "rain_minus_dry": wet_mean - dry_mean if dry_mean is not None else None,
        "difference_pct": 100 * (wet_mean / dry_mean - 1) if dry_mean else None,
        "matched_dry_rows": int(matched.dry_rows.sum()),
        "matched_rain_rows": int(matched.rain_rows.sum()),
        "distinct_weather_hours": int(valid.timestamp_local.nunique()),
    }
    blocks = matched.groupby("month").difference.agg(["sum", "size"])
    summary["month_blocks"] = len(blocks)
    summary["bootstrap_difference_low"] = None
    summary["bootstrap_difference_high"] = None
    if len(blocks) >= 3:
        rng = np.random.default_rng(42)
        indices = rng.integers(0, len(blocks), size=(2000, len(blocks)))
        differences = blocks["sum"].to_numpy()[indices].sum(axis=1) / blocks["size"].to_numpy()[indices].sum(axis=1)
        low, high = np.quantile(differences, [.025, .975])
        summary["bootstrap_difference_low"] = float(low)
        summary["bootstrap_difference_high"] = float(high)
    return matched, summary


def feature_frame(data: pd.DataFrame, stable: set[int]) -> pd.DataFrame:
    frame = data[["measurementpoint", "timestamp_local", "vehicle_count", *WEATHER]].copy()
    stamp = frame.timestamp_local
    hour = stamp.dt.hour
    weekday = stamp.dt.day_of_week
    frame["weekday_hour"] = (weekday * 24 + hour).astype("int16")
    frame["is_weekend"] = weekday.ge(5)
    frame["is_morning_peak"] = weekday.lt(5) & hour.between(7, 9)
    frame["is_evening_peak"] = weekday.lt(5) & hour.between(16, 18)
    frame["hour_sin"] = np.sin(2 * np.pi * hour / 24).astype("float32")
    frame["hour_cos"] = np.cos(2 * np.pi * hour / 24).astype("float32")
    frame["weekday_sin"] = np.sin(2 * np.pi * weekday / 7).astype("float32")
    frame["weekday_cos"] = np.cos(2 * np.pi * weekday / 7).astype("float32")
    frame["annual_sin"] = np.sin(2 * np.pi * (stamp.dt.day_of_year - 1) / 365.2425).astype("float32")
    frame["annual_cos"] = np.cos(2 * np.pi * (stamp.dt.day_of_year - 1) / 365.2425).astype("float32")
    frame["is_rain"] = frame.rain.gt(0).where(frame.rain.notna()).astype("boolean")
    frame["is_snow"] = (frame.snowfall.gt(0) | frame.snow_depth.gt(0)).where(
        frame.snowfall.notna() & frame.snow_depth.notna(),
    ).astype("boolean")
    frame["is_freezing"] = frame.temperature_2m.le(0).where(frame.temperature_2m.notna()).astype("boolean")
    frame["rain_x_temperature"] = frame.rain * frame.temperature_2m
    frame["rain_x_morning_peak"] = frame.rain * frame.is_morning_peak
    frame["rain_x_evening_peak"] = frame.rain * frame.is_evening_peak
    frame["log1p_vehicle_count"] = np.log1p(frame.vehicle_count.where(data.part3_eligible))
    frame["part3_eligible"] = data.part3_eligible
    frame["stable_training_point"] = frame.measurementpoint.isin(stable)
    frame["partition"] = np.where(stamp < SPLIT, "train", "test")
    lookup = pd.Series(
        frame.vehicle_count.where(frame.part3_eligible).to_numpy(),
        index=pd.MultiIndex.from_frame(frame[["measurementpoint", "timestamp_local"]]),
    )
    for hours in (1, 24, 168):
        keys = pd.MultiIndex.from_arrays([frame.measurementpoint, stamp - pd.Timedelta(hours=hours)])
        frame[f"count_lag_{hours}h"] = lookup.reindex(keys).to_numpy(dtype="float32")
    return frame


def save_plot(path: Path) -> None:
    plt.tight_layout()
    plt.savefig(path, dpi=160, bbox_inches="tight")
    plt.close()


def run(input_path: Path, output: Path, features: Path, threshold: float, skip_features: bool) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.figsize": (9, 4.5)})
    print("Reading the joined hourly dataset...", flush=True)
    data = pd.read_parquet(input_path, columns=INPUT_COLUMNS)
    if data.duplicated(["measurementpoint", "timestamp_local"]).any():
        raise ValueError("Duplicate detector-hour keys in input")
    data = data.sort_values(["measurementpoint", "timestamp_local"]).reset_index(drop=True)
    eligibility_waterfall(data).to_csv(output / "eligibility_waterfall.csv", index=False)
    if data.timestamp_local.min() >= SPLIT or data.timestamp_local.max() < SPLIT:
        raise ValueError("Input must contain observations on both sides of the fixed split")
    pd.DataFrame({"column": data.columns, "dtype": data.dtypes.astype(str).to_numpy(),
                  "missing_rows": data.isna().sum().to_numpy()}).to_csv(output / "input_schema.csv", index=False)
    coverage = detector_coverage(data)
    if coverage.coverage.gt(1).any():
        raise ValueError("Monthly coverage exceeds expected local-clock hours")
    coverage.to_csv(output / "detector_month_coverage.csv", index=False)
    train_coverage = coverage[coverage.period < "2026-07"]
    minimum = train_coverage.groupby("measurementpoint").eligible_coverage.min()
    stable = set(minimum[minimum >= threshold].index)
    pd.DataFrame({"measurementpoint": minimum.index, "minimum_training_month_coverage": minimum.values,
                  "stable_training_point": minimum.index.isin(stable)}).to_csv(output / "stable_training_points.csv", index=False)
    monthly = coverage.groupby("period").agg(
        active_points=("observed_hours", lambda x: int(x.gt(0).sum())),
        observed_hours=("observed_hours", "sum"), expected_hours_per_point=("expected_hours", "first"),
    )
    monthly["fixed_network_coverage"] = monthly.observed_hours / (monthly.expected_hours_per_point * data.measurementpoint.nunique())
    monthly.to_csv(output / "monthly_coverage.csv")
    fig, ax = plt.subplots()
    ax.plot(monthly.index, monthly.active_points, marker="o")
    ax.set(xlabel="Month", ylabel="Points with at least one record", title="Source coverage audit: all periods")
    ax.tick_params(axis="x", rotation=45)
    save_plot(output / "monthly_coverage.png")
    grid = coverage.pivot(index="measurementpoint", columns="period", values="coverage")
    fig, ax = plt.subplots(figsize=(10, 6))
    im = ax.imshow(grid.to_numpy(), aspect="auto", vmin=0, vmax=1, cmap="viridis")
    ax.set_xticks(range(len(grid.columns)), grid.columns, rotation=45, ha="right")
    ax.set(xlabel="Month", ylabel="Measurement points (sorted by ID)", title="Observed / expected local-clock hours")
    fig.colorbar(im, ax=ax, label="Coverage")
    save_plot(output / "coverage_heatmap.png")
    reference = data[data.timestamp_local < SPLIT]
    thresholds = quality_thresholds(reference)
    thresholds.to_csv(output / "training_quality_thresholds.csv", index=False)
    data["hour"] = data.timestamp_local.dt.hour
    data = data.merge(thresholds[["measurementpoint", "hour", "upper_count_threshold"]],
                      on=["measurementpoint", "hour"], how="left", validate="many_to_one")
    data["contextual_high_count"] = data.vehicle_count.gt(data.upper_count_threshold).fillna(False)
    data["part3_eligible"] = data.model_eligible & data.vehicle_count.ge(0) & ~data.contextual_high_count
    data.loc[data.contextual_high_count, ["measurementpoint", "timestamp_local", "segment_name",
             "vehicle_count", "upper_count_threshold", "model_eligible"]].to_csv(output / "flagged_high_counts.csv", index=False)
    train = data[data.timestamp_local < SPLIT]
    analysis = train[train.part3_eligible]
    pd.DataFrame({
        "part2_eligible_training": train.loc[train.model_eligible, "vehicle_count"].describe(percentiles=[.01,.5,.95,.99,.999]),
        "part3_screened_training": analysis.vehicle_count.describe(percentiles=[.01,.5,.95,.99,.999]),
    }).to_csv(output / "target_distribution.csv")
    values = analysis.vehicle_count.astype("float64")
    pd.DataFrame([{
        "rows": len(values), "mean": values.mean(), "median": values.median(),
        "iqr": values.quantile(.75) - values.quantile(.25),
        "mad": (values-values.median()).abs().median(),
        "skewness": values.skew(), "excess_kurtosis": values.kurt(),
        "log1p_skewness": np.log1p(values).skew(),
    }]).to_csv(output / "target_robust_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].hist(analysis.vehicle_count, bins=60)
    axes[0].set(xlabel="Vehicle passages per detector-hour", ylabel="Rows", title="Screened training counts")
    axes[1].hist(np.log1p(analysis.vehicle_count), bins=60)
    axes[1].set(xlabel="log(1 + count)", ylabel="Rows", title="Target transformation")
    save_plot(output / "target_distribution.png")
    fig, ax = plt.subplots()
    quantiles = np.linspace(0, 1, 1001)
    ax.plot(values.quantile(quantiles), quantiles)
    ax.set(xlabel="Vehicle passages per detector-hour", ylabel="Cumulative fraction",
           title="Training count distribution: ECDF at 1,001 quantiles")
    save_plot(output / "target_ecdf.png")
    profile = analysis.assign(weekday=analysis.timestamp_local.dt.day_of_week).groupby(["weekday", "hour"]).vehicle_count.agg(["mean", "median", "size"])
    profile.to_csv(output / "weekday_hour_profile.csv")
    fig, ax = plt.subplots()
    for days, label in [([0,1,2,3,4], "Weekdays"), ([5,6], "Weekends")]:
        subset = analysis[analysis.timestamp_local.dt.day_of_week.isin(days)]
        ax.plot(subset.groupby("hour").vehicle_count.mean(), label=label)
    ax.set(xlabel="Local clock hour", ylabel="Mean passages per detector-hour", title="Training traffic profile (available observations)")
    ax.legend()
    save_plot(output / "hourly_profile.png")
    weather = train[["timestamp_local", *WEATHER]].drop_duplicates("timestamp_local")
    weather = weather.sort_values("timestamp_local")
    weather[WEATHER].describe().to_csv(output / "weather_distribution.csv")
    corr = weather[[x for x in WEATHER if x != "weather_code"]].corr()
    corr.to_csv(output / "weather_correlations.csv")
    fig, ax = plt.subplots(figsize=(9, 7))
    im = ax.imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    ax.set_xticks(range(len(corr)), corr.columns, rotation=60, ha="right")
    ax.set_yticks(range(len(corr)), corr.columns)
    ax.set_title("Weather correlations: one row per training hour")
    fig.colorbar(im, ax=ax, label="Pearson correlation")
    save_plot(output / "weather_correlations.png")
    weather_numeric = [x for x in WEATHER if x != "weather_code"]
    matrix = SimpleImputer(strategy="median").fit_transform(weather[weather_numeric])
    scaler = StandardScaler()
    scaled = scaler.fit_transform(matrix)
    pca = PCA().fit(scaled)
    scores = pca.transform(scaled)
    pd.DataFrame({"component": np.arange(1, len(weather_numeric)+1),
                  "explained_variance_ratio": pca.explained_variance_ratio_,
                  "cumulative_variance": np.cumsum(pca.explained_variance_ratio_)}).to_csv(output / "weather_pca_variance.csv", index=False)
    pd.DataFrame(pca.components_.T, index=weather_numeric,
                 columns=[f"PC{x+1}" for x in range(len(weather_numeric))]).to_csv(output / "weather_pca_loadings.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    axes[0].plot(np.arange(1, len(weather_numeric)+1), np.cumsum(pca.explained_variance_ratio_), marker="o")
    axes[0].set(xlabel="Number of components", ylabel="Cumulative explained variance", ylim=(0,1), title="PCA of standardized training weather")
    scatter = axes[1].scatter(scores[:,0], scores[:,1], c=weather.temperature_2m, s=7, alpha=.4, cmap="coolwarm")
    axes[1].set(xlabel="PC1", ylabel="PC2", title="One observation per weather hour")
    fig.colorbar(scatter, ax=axes[1], label="Temperature (°C)")
    save_plot(output / "weather_pca.png")
    comparisons = []
    for frame, label in [(train[train.model_eligible & train.vehicle_count.ge(0)], "part2_eligible"),
                         (analysis, "context_screened"),
                         (analysis[analysis.measurementpoint.isin(stable)], "stable_training_points")]:
        matched, summary = rain_comparison(frame, label)
        matched.to_csv(output / f"rain_matched_{label}.csv", index=False)
        comparisons.append(summary)
    pd.DataFrame(comparisons).to_csv(output / "rain_comparison_summary.csv", index=False)
    fig, ax = plt.subplots()
    for index, result in enumerate(comparisons):
        if result["matched_strata"]:
            ax.bar(index - .18, result["dry_mean_equal_stratum_weight"], width=.36, color="#4776b4", label="Dry" if index==0 else None)
            ax.bar(index + .18, result["rain_mean_equal_stratum_weight"], width=.36, color="#dd9145", label="Rain" if index==0 else None)
    ax.set_xticks(range(3), ["Part 2 eligible", "Context screened", "Stable training points"])
    ax.set(ylabel="Equal-stratum mean passages / detector-hour", title="Rain vs dry: matched detector, month, weekday and hour")
    ax.legend()
    save_plot(output / "rain_comparison.png")
    feature_missing = []
    if not skip_features:
        print("Building exact-time lags and engineered features...", flush=True)
        engineered = feature_frame(data, stable)
        features.mkdir(parents=True, exist_ok=True)
        for period, group in engineered.groupby(engineered.timestamp_local.dt.to_period("M")):
            group.to_parquet(features / f"features_{period}.parquet", index=False, compression="zstd")
        pd.DataFrame({"feature": engineered.columns, "dtype": engineered.dtypes.astype(str).to_numpy()}).to_csv(output / "feature_schema.csv", index=False)
        for partition, group in engineered.groupby("partition"):
            for column in ["count_lag_1h", "count_lag_24h", "count_lag_168h"]:
                eligible = group[group.part3_eligible]
                feature_missing.append({"partition": partition, "feature": column, "eligible_rows": len(eligible),
                                        "missing_rows": int(eligible[column].isna().sum()), "missing_pct": float(100 * eligible[column].isna().mean())})
        pd.DataFrame(feature_missing).to_csv(output / "lag_availability.csv", index=False)
    with input_path.open("rb") as handle:
        input_hash = hashlib.file_digest(handle, "sha256").hexdigest()
    metadata = {
        "input_sha256": input_hash,
        "analysis_period": "training only; coverage audit also includes the test period",
        "split_timestamp": str(SPLIT), "input_rows": len(data),
        "training_rows_part2_eligible": int(train.model_eligible.sum()),
        "training_rows_part3_eligible": len(analysis),
        "stable_training_points": len(stable), "minimum_coverage_every_training_month": threshold,
        "quality_rule": "Training detector-hour log median + 8 scaled MAD; minimum upper threshold 1000; flags retained, no input overwritten",
        "rain_matching": "Rain > 0 vs rain = 0; snow-free hours; same detector, year-month, weekday and hour; at least 2 rows in each arm; equal stratum weights",
        "uncertainty": "95% percentile month-block bootstrap range, 2000 resamples, seed 42; matching and quality rules held fixed; few months, seasonality and selection limit calibration; not a causal confidence interval",
        "rain_results": comparisons,
        "inference_limit": "Descriptive associations, not causal effects or independent detector replications; weather shared across points and autocorrelated",
        "feature_exported": not skip_features,
        "lag_interpretation": "Exact local-clock offsets; invalid/missing source counts produce missing lags; test lags assume observed past counts in rolling one-hour prediction, not fixed-origin multi-hour forecasts",
        "weather_interpretation": "Observed contemporaneous weather; forecast deployment requires weather forecasts",
        "unseen_quality_reference": "No contextual flag when detector-hour absent from training; base eligibility still applies",
        "dependencies": {"pandas": pd.__version__, "numpy": np.__version__, "matplotlib": matplotlib.__version__},
    }
    with (output / "analysis_run.json").open("w") as handle:
        json.dump(metadata, handle, indent=2, allow_nan=False)
    print(json.dumps({"stable_training_points": len(stable), "rain_results": comparisons}, indent=2), flush=True)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=BASE_DIR / "data/processed/judu_traffic_weather_hourly.parquet")
    parser.add_argument("--output", type=Path, default=BASE_DIR / "results/part3")
    parser.add_argument("--features", type=Path, default=BASE_DIR / "data/processed/part3_features")
    parser.add_argument("--minimum-coverage", type=float, default=.8)
    parser.add_argument("--skip-features", action="store_true")
    args = parser.parse_args()
    if not 0 <= args.minimum_coverage <= 1:
        parser.error("minimum coverage must be between zero and one")
    run(args.input, args.output, args.features, args.minimum_coverage, args.skip_features)


if __name__ == "__main__":
    main()
