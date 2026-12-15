"""Create Part 4 diagnostics from exported holdout predictions and training history."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import r2_score


MODELS = (
    "global_mean", "historical_mean", "lag1", "lag24", "linear_lags", "ann_time_site",
    "ann_time_site_weather", "ann_time_site_history", "ann_time_site_weather_history",
)
ANN_MODELS = tuple(model for model in MODELS if model.startswith("ann_"))
LABELS = {
    "global_mean": "Global mean",
    "historical_mean": "Historical mean",
    "lag1": "Lag 1 h",
    "lag24": "Lag 24 h",
    "linear_lags": "Linear lag model",
    "ann_time_site": "ANN: time/site",
    "ann_time_site_weather": "ANN: +weather",
    "ann_time_site_history": "ANN: +history",
    "ann_time_site_weather_history": "ANN: +weather/history",
}
COLORS = dict(zip(
    MODELS,
    ("#777777", "#a15b2f", "#676144", "#7b55a1", "#405979", "#2878b5", "#1c9a87", "#d89b25", "#c54e56"),
    strict=True,
))


def _metrics(actual: np.ndarray, prediction: np.ndarray) -> dict:
    """Evaluate finite pairs; positive mean error denotes overprediction."""
    valid = np.isfinite(actual) & np.isfinite(prediction)
    actual, prediction = actual[valid], prediction[valid]
    count = len(actual)
    if count == 0:
        return {"rows": 0, "mae": np.nan, "rmse": np.nan, "r2": np.nan,
                "mse": np.nan, "mean_error": np.nan}
    residual = prediction - actual
    mse = float(np.mean(residual ** 2))
    return {
        "rows": count,
        "mae": float(np.mean(np.abs(residual))),
        "rmse": float(np.sqrt(mse)),
        "r2": float(r2_score(actual, prediction)) if count >= 2 else np.nan,
        "mse": mse,
        "mean_error": float(np.mean(residual)),
    }


def _save(fig: plt.Figure, path: Path) -> None:
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def _learning_curves(history: pd.DataFrame, output: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(10, 7), constrained_layout=True)
    for model, ax in zip(ANN_MODELS, axes.flat):
        rows = history.loc[
            history["model"].eq(model) & history["phase"].eq("validation")
        ].sort_values("epoch")
        ax.set_title(LABELS[model])
        ax.set(xlabel="Epoch", ylabel="RMSE (passages per detector-hour)")
        if rows.empty:
            ax.text(0.5, 0.5, "No validation history", ha="center", transform=ax.transAxes)
        else:
            ax.plot(rows["epoch"], rows["train_rmse"], label="Training batches", color="#2878b5")
            ax.plot(rows["epoch"], rows["validation_rmse"], label="Validation", color="#c54e56")
            ax.legend(frameon=False)
        ax.grid(alpha=0.2)
    fig.suptitle("ANN learning curves: model-selection runs")
    _save(fig, output / "learning_curves.png")


def _metric_comparison(metrics: pd.DataFrame, selected: str, models: list[str], output: Path) -> None:
    test = metrics.loc[metrics["phase"].eq("test")].set_index("model")
    if test.index.duplicated().any():
        raise ValueError("metrics.csv contains duplicate test rows for a model")
    missing = set(models) - set(test.index)
    if missing:
        raise ValueError(f"Missing test metrics for {sorted(missing)}")
    test = test.reindex(models)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.7), sharey=True, constrained_layout=True)
    positions = np.arange(len(models))
    for key, ax in zip(("mae", "rmse", "r2"), axes):
        values = test[key].to_numpy(dtype=float)
        bars = ax.barh(positions, values, color=[COLORS[m] for m in models], alpha=0.9)
        for model, bar in zip(models, bars):
            if model == selected:
                bar.set_edgecolor("black")
                bar.set_linewidth(1.8)
        ax.set_title({"mae": "MAE", "rmse": "RMSE", "r2": "$R^2$"}[key])
        ax.set_xlabel("Passages per detector-hour" if key != "r2" else "$R^2$")
        ax.axvline(0, color="black", linewidth=0.6)
        ax.grid(axis="x", alpha=0.2)
        ax.set_axisbelow(True)
        ax.margins(x=0.18)
        ax.bar_label(bars, fmt="%.2f", padding=3, fontsize=8)
    axes[0].set_yticks(positions, [LABELS[m] for m in models])
    axes[0].invert_yaxis()
    fig.suptitle("Holdout metrics; outlined model selected by validation MAE")
    _save(fig, output / "metric_comparison.png")


def _residual_diagnostics(frame: pd.DataFrame, selected: str, output: Path) -> None:
    actual = frame["vehicle_count"].to_numpy(dtype=float)
    prediction = frame[f"prediction_{selected}"].to_numpy(dtype=float)
    valid = np.isfinite(actual) & np.isfinite(prediction)
    indices = np.flatnonzero(valid)
    if len(indices) == 0:
        raise ValueError(f"No finite predictions for selected model {selected}")
    sample = np.random.default_rng(42).choice(indices, min(25_000, len(indices)), replace=False)
    residual = prediction[valid] - actual[valid]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), constrained_layout=True)
    ax = axes[0, 0]
    ax.scatter(actual[sample], prediction[sample], s=4, alpha=0.12, rasterized=True, color="#2878b5")
    low = min(float(actual[sample].min()), float(prediction[sample].min()), 0)
    high = max(float(actual[sample].max()), float(prediction[sample].max()), low + 1)
    ax.plot([low, high], [low, high], color="#c54e56", linewidth=1)
    ax.set(xlabel="Actual count", ylabel="Predicted count", title=f"Actual vs predicted (fixed sample n={len(sample):,})")
    ax = axes[0, 1]
    ax.hist(residual, bins=80, color="#2878b5", alpha=0.9)
    ax.set_yscale("log")
    ax.axvline(0, color="#c54e56", linewidth=1)
    ax.set(xlabel="Residual", ylabel="Detector-hours (log scale)", title="Residual distribution (all evaluated rows)")
    ax = axes[1, 0]
    ax.scatter(prediction[sample], prediction[sample] - actual[sample], s=4, alpha=0.12,
               rasterized=True, color="#2878b5")
    ax.axhline(0, color="#c54e56", linewidth=1)
    ax.set(xlabel="Predicted count", ylabel="Residual", title="Residual vs predicted (same fixed sample)")
    by_hour = pd.DataFrame({
        "hour": frame.loc[valid, "timestamp_local"].dt.hour.to_numpy(),
        "residual": residual,
    }).groupby("hour", observed=True)["residual"].agg(["mean", "median"])
    ax = axes[1, 1]
    ax.plot(by_hour.index, by_hour["mean"], marker="o", markersize=3, label="Mean", color="#2878b5")
    ax.plot(by_hour.index, by_hour["median"], marker="s", markersize=3, label="Median", color="#1c9a87")
    ax.axhline(0, color="#c54e56", linewidth=1)
    ax.set(xlabel="Local clock hour", ylabel="Residual", title="Residual by hour (all evaluated rows)", xticks=range(0, 24, 3))
    ax.legend(frameon=False)
    for ax in axes.flat:
        ax.grid(alpha=0.15)
    fig.suptitle(f"{LABELS[selected]}: holdout diagnostics\nResidual = prediction - actual; positive values indicate overprediction")
    _save(fig, output / "residual_diagnostics.png")


def _monthly_metrics(frame: pd.DataFrame, models: list[str], output: Path) -> None:
    periods = frame["timestamp_local"].dt.strftime("%Y-%m")
    rows = []
    for period, positions in periods.groupby(periods, observed=True).indices.items():
        month = frame.iloc[positions]
        actual = month["vehicle_count"].to_numpy(dtype=float)
        for model in models:
            prediction = month[f"prediction_{model}"].to_numpy(dtype=float)
            rows.append({"period": period, "model": model, "condition_rows": len(positions),
                         **_metrics(actual, prediction)})
    monthly = pd.DataFrame(rows)
    monthly.to_csv(output / "monthly_metrics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.8), constrained_layout=True)
    for model in models:
        subset = monthly.loc[monthly["model"].eq(model)].sort_values("period")
        for ax in (axes if model in ANN_MODELS else axes[:1]):
            ax.plot(subset["period"], subset["mae"], marker="o", color=COLORS[model],
                    linestyle="-" if model in ANN_MODELS else "--", label=LABELS[model])
    for ax, title in zip(axes, ("All models", "ANN models")):
        ax.set(title=title, xlabel="Holdout month", ylabel="MAE (passages per detector-hour)")
        ax.grid(alpha=0.2)
        ax.legend(frameon=False, fontsize=8)
    fig.suptitle("Monthly holdout MAE")
    _save(fig, output / "monthly_mae.png")


def _weather_masks(frame: pd.DataFrame) -> dict[str, tuple[np.ndarray, str]]:
    rain = frame["rain"].to_numpy(dtype=float)
    temperature = frame["temperature_2m"].to_numpy(dtype=float)
    snowfall = frame["snowfall"].to_numpy(dtype=float)
    snow_depth = frame["snow_depth"].to_numpy(dtype=float)
    return {
        "overall": (np.ones(len(frame), dtype=bool), "all holdout observations"),
        "rain": (np.isfinite(rain) & (rain > 0), "rain > 0 mm; no snow exclusion"),
        "dry": (np.isfinite(rain) & (rain == 0), "rain = 0 mm; no snow exclusion"),
        "snow": ((np.isfinite(snowfall) & (snowfall > 0)) |
                 (np.isfinite(snow_depth) & (snow_depth > 0)), "snowfall > 0 or snow_depth > 0"),
        "freezing": (np.isfinite(temperature) & (temperature <= 0), "temperature_2m <= 0 degrees C"),
        "above_freezing": (np.isfinite(temperature) & (temperature > 0), "temperature_2m > 0 degrees C"),
        "rain_missing": (~np.isfinite(rain), "rain missing or nonfinite"),
    }


def _weather_metrics(frame: pd.DataFrame, models: list[str], output: Path) -> None:
    actual = frame["vehicle_count"].to_numpy(dtype=float)
    rows = []
    for condition, (mask, definition) in _weather_masks(frame).items():
        for model in models:
            prediction = frame[f"prediction_{model}"].to_numpy(dtype=float)
            rows.append({"model": model, "condition": condition, "definition": definition,
                         "conditions_overlap": True, "condition_rows": int(mask.sum()),
                         **_metrics(actual[mask], prediction[mask])})
    pd.DataFrame(rows).to_csv(output / "weather_metrics.csv", index=False)


def _weather_ablation(frame: pd.DataFrame, output: Path) -> None:
    actual = frame["vehicle_count"].to_numpy(dtype=float)
    masks = _weather_masks(frame)
    pairs = (
        ("time_site", "ann_time_site", "ann_time_site_weather"),
        ("time_site_history", "ann_time_site_history", "ann_time_site_weather_history"),
    )
    rows = []
    for pair, reduced, full in pairs:
        if f"prediction_{reduced}" not in frame or f"prediction_{full}" not in frame:
            continue
        reduced_pred = frame[f"prediction_{reduced}"].to_numpy(dtype=float)
        full_pred = frame[f"prediction_{full}"].to_numpy(dtype=float)
        finite = np.isfinite(actual) & np.isfinite(reduced_pred) & np.isfinite(full_pred)
        for condition in ("overall", "rain", "dry"):
            mask, definition = masks[condition]
            common = mask & finite
            reduced_metrics = _metrics(actual[common], reduced_pred[common])
            full_metrics = _metrics(actual[common], full_pred[common])
            delta = full_metrics["mae"] - reduced_metrics["mae"]
            rows.append({
                "pair": pair, "reduced_model": reduced, "full_model": full,
                "condition": condition, "definition": definition, "rows": int(common.sum()),
                "distinct_clock_hours": int(frame.loc[common, "timestamp_local"].nunique()),
                "reduced_mae": reduced_metrics["mae"], "full_mae": full_metrics["mae"],
                "delta_mae_full_minus_reduced": delta,
                "interpretation": "negative delta favours weather; predictive comparison, not causal",
            })
    pd.DataFrame(rows).to_csv(output / "weather_ablation.csv", index=False)


def create_diagnostics(output: Path, selected_model: str) -> dict[str, str]:
    """Render diagnostics; the caller selects the model using validation MAE only."""
    output = Path(output)
    metrics = pd.read_csv(output / "metrics.csv")
    history = pd.read_csv(output / "history.csv")
    frame = pd.read_parquet(output / "predictions.parquet")
    required = {"measurementpoint", "timestamp_local", "vehicle_count", "rain",
                "temperature_2m", "snowfall", "snow_depth"}
    if missing := required - set(frame.columns):
        raise ValueError(f"Missing prediction fields: {sorted(missing)}")
    models = [model for model in MODELS if f"prediction_{model}" in frame]
    if selected_model not in models:
        raise ValueError(f"Missing predictions for selected model {selected_model}")
    if frame.empty:
        raise ValueError("No holdout predictions to diagnose")
    frame["timestamp_local"] = pd.to_datetime(frame["timestamp_local"], errors="raise")
    if frame["timestamp_local"].isna().any():
        raise ValueError("Holdout timestamps contain missing values")
    with plt.rc_context({"font.size": 10, "axes.titlesize": 11, "figure.titlesize": 13}):
        _learning_curves(history, output)
        _metric_comparison(metrics, selected_model, models, output)
        _residual_diagnostics(frame, selected_model, output)
        _monthly_metrics(frame, models, output)
        _weather_metrics(frame, models, output)
        _weather_ablation(frame, output)
    names = ("learning_curves.png", "metric_comparison.png", "residual_diagnostics.png",
             "monthly_metrics.csv", "monthly_mae.png", "weather_metrics.csv", "weather_ablation.csv")
    return {name: str(output / name) for name in names}
