"""Prepare Part 4 inputs from the merged Part 2 table.

Primary eligibility is static: ``model_eligible`` and a finite, nonnegative
count. No Part 3 contextual screen, stable-cohort selection or learned feature
export is reused. History features use only statically eligible counts at exact
earlier local-clock keys and assume those counts are available at prediction.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


TIME_NUMERIC = [
    "hour_sin", "hour_cos", "weekday_sin", "weekday_cos", "annual_sin",
    "annual_cos", "is_weekend", "is_morning_peak", "is_evening_peak",
]
RAW_WEATHER_NUMERIC = [
    "temperature_2m", "relative_humidity_2m", "precipitation", "rain",
    "snowfall", "snow_depth", "cloud_cover", "wind_speed_10m",
]
WEATHER_NUMERIC = [
    *RAW_WEATHER_NUMERIC, "is_rain", "is_snow", "is_freezing",
    "rain_x_temperature", "rain_x_morning_peak", "rain_x_evening_peak",
]
LAG_HOURS = (1, 24, 168)
RAW_LAG_COLUMNS = [f"count_lag_{hours}h" for hours in LAG_HOURS]
LAG_COLUMNS = [f"log1p_count_lag_{hours}h" for hours in LAG_HOURS]
INPUT_COLUMNS = [
    "measurementpoint", "timestamp_local", "vehicle_count", "model_eligible",
    *RAW_WEATHER_NUMERIC, "weather_code",
]


def base_eligible(frame: pd.DataFrame) -> pd.Series:
    """Return static eligibility without a learned contextual or cohort filter."""
    counts = frame["vehicle_count"].to_numpy(dtype=np.float64, na_value=np.nan)
    eligible = frame["model_eligible"].fillna(False).to_numpy(dtype=bool)
    return pd.Series(
        eligible & np.isfinite(counts) & (counts >= 0), index=frame.index,
        name="base_eligible",
    )


def _validate_time_keys(frame: pd.DataFrame) -> None:
    stamp = frame["timestamp_local"]
    if not pd.api.types.is_datetime64_any_dtype(stamp.dtype):
        raise ValueError("timestamp_local must contain datetime values")
    if stamp.dt.tz is not None:
        raise ValueError("timestamp_local must use prepared naive local-clock keys")
    if stamp.isna().any() or frame["measurementpoint"].isna().any():
        raise ValueError("Detector IDs and timestamps must not be missing")
    if not stamp.eq(stamp.dt.floor("h")).all():
        raise ValueError("timestamp_local values must be aligned to whole hours")
    if frame.duplicated(["measurementpoint", "timestamp_local"]).any():
        raise ValueError("Duplicate detector-hour keys in merged input")


def load_data(
    path: str | Path, *, start: pd.Timestamp | None = None, end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Build deterministic features and exact-time lags for [start, end).

    The returned table retains source eligibility and original counts, sorted by
    detector and local time. Omitting both bounds reads the full dataset.
    No cohort or eligibility filter is applied to the returned rows. Raw lag
    columns support persistence diagnostics. Only their log1p versions enter
    the encoder.
    """
    # Include the longest lookback even when replaying only one day.
    filters = []
    if start is not None:
        filters.append(("timestamp_local", ">=", start - pd.Timedelta(hours=max(LAG_HOURS))))
    if end is not None:
        filters.append(("timestamp_local", "<", end))
    frame = pd.read_parquet(path, columns=INPUT_COLUMNS, filters=filters or None)
    _validate_time_keys(frame)
    frame = frame.sort_values(["measurementpoint", "timestamp_local"]).reset_index(drop=True)
    stamp = frame["timestamp_local"]
    hour = stamp.dt.hour.to_numpy(dtype=np.int8)
    weekday = stamp.dt.day_of_week.to_numpy(dtype=np.int8)
    frame["hour"] = hour
    frame["weekday"] = weekday
    frame["month"] = stamp.dt.month.to_numpy(dtype=np.int8)
    frame["weekday_hour"] = weekday.astype(np.int16) * 24 + hour
    frame["time_slot"] = frame["weekday_hour"]
    frame["is_weekend"] = weekday >= 5
    frame["is_morning_peak"] = (weekday < 5) & (hour >= 7) & (hour <= 9)
    frame["is_evening_peak"] = (weekday < 5) & (hour >= 16) & (hour <= 18)
    for name, value, period in [
        ("hour", hour, 24),
        ("weekday", weekday, 7),
        ("annual", stamp.dt.day_of_year.to_numpy() - 1, 365.2425),
    ]:
        angle = 2 * np.pi * value / period
        frame[f"{name}_sin"] = np.sin(angle).astype(np.float32)
        frame[f"{name}_cos"] = np.cos(angle).astype(np.float32)
    for column in RAW_WEATHER_NUMERIC:
        frame[column] = frame[column].astype(np.float32)
    rain = frame["rain"].to_numpy()
    snowfall = frame["snowfall"].to_numpy()
    depth = frame["snow_depth"].to_numpy()
    temperature = frame["temperature_2m"].to_numpy()
    frame["is_rain"] = np.where(np.isfinite(rain), rain > 0, np.nan).astype(np.float32)
    frame["is_snow"] = np.where(
        np.isfinite(snowfall) & np.isfinite(depth), (snowfall > 0) | (depth > 0), np.nan,
    ).astype(np.float32)
    frame["is_freezing"] = np.where(
        np.isfinite(temperature), temperature <= 0, np.nan,
    ).astype(np.float32)
    frame["rain_x_temperature"] = frame["rain"] * frame["temperature_2m"]
    frame["rain_x_morning_peak"] = frame["rain"] * frame["is_morning_peak"]
    frame["rain_x_evening_peak"] = frame["rain"] * frame["is_evening_peak"]

    counts = frame["vehicle_count"].to_numpy(dtype=np.float32, na_value=np.nan)
    source = np.where(base_eligible(frame).to_numpy(), counts, np.nan)
    lookup = pd.Series(
        source, index=pd.MultiIndex.from_frame(frame[["measurementpoint", "timestamp_local"]]),
    )
    for hours, raw, logged in zip(LAG_HOURS, RAW_LAG_COLUMNS, LAG_COLUMNS, strict=True):
        keys = pd.MultiIndex.from_arrays([
            frame["measurementpoint"], stamp - pd.Timedelta(hours=hours),
        ])
        lag = lookup.reindex(keys).to_numpy(dtype=np.float32, na_value=np.nan)
        frame[raw] = lag
        frame[logged] = np.log1p(lag).astype(np.float32)
    if start is not None:
        frame = frame.loc[stamp >= start].reset_index(drop=True)
    return frame


def _cutoff(value: str | pd.Timestamp) -> pd.Timestamp:
    result = pd.Timestamp(value)
    if pd.isna(result) or result.tz is not None:
        raise ValueError("Split cutoffs must be nonmissing naive local timestamps")
    return result


def temporal_split(
    frame: pd.DataFrame,
    fit_end: str | pd.Timestamp,
    evaluation_end: str | pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    """Split statically eligible rows and evaluate only training-known detectors.

    Training observations are never selected using evaluation detector IDs.
    ``fit_end`` and ``evaluation_end`` are exclusive upper bounds for the fit
    and evaluation intervals, respectively. Learned preprocessing is not fitted
    here; callers fit a new encoder on the returned training table.
    """
    cutoff = _cutoff(fit_end)
    end = _cutoff(evaluation_end) if evaluation_end is not None else None
    if end is not None and end <= cutoff:
        raise ValueError("evaluation_end must be later than fit_end")
    stamp = frame["timestamp_local"]
    train_period = stamp < cutoff
    evaluation_period = stamp >= cutoff
    if end is not None:
        evaluation_period &= stamp < end
    eligible = base_eligible(frame)
    train_mask = train_period & eligible
    known = frame.loc[train_mask, "measurementpoint"].unique()
    if len(known) == 0:
        raise ValueError("No statically eligible training observations before fit_end")
    evaluation_eligible = evaluation_period & eligible
    known_sites = frame["measurementpoint"].isin(known)
    evaluation_mask = evaluation_eligible & known_sites
    train = frame.loc[train_mask].copy()
    evaluation = frame.loc[evaluation_mask].copy()
    audit = {
        "eligibility_rule": "model_eligible & finite(vehicle_count) & vehicle_count >= 0; no contextual screen or stable-cohort restriction",
        "fit_end_exclusive": cutoff.isoformat(),
        "evaluation_end_exclusive": end.isoformat() if end is not None else None,
        "input_rows": len(frame),
        "training_candidate_rows": int(train_period.sum()),
        "training_excluded_ineligible": int((train_period & ~eligible).sum()),
        "train_rows": len(train),
        "training_sites": len(known),
        "evaluation_candidate_rows": int(evaluation_period.sum()),
        "evaluation_excluded_ineligible": int((evaluation_period & ~eligible).sum()),
        "evaluation_eligible_rows": int(evaluation_eligible.sum()),
        "evaluation_excluded_unknown_sites": int((evaluation_eligible & ~known_sites).sum()),
        "evaluation_rows": len(evaluation),
        "evaluation_sites": int(evaluation["measurementpoint"].nunique()),
        "rows_after_evaluation_end": int((stamp >= end).sum()) if end is not None else 0,
        "train_start": train["timestamp_local"].min().isoformat(),
        "train_last_timestamp": train["timestamp_local"].max().isoformat(),
        "evaluation_start": evaluation["timestamp_local"].min().isoformat() if len(evaluation) else None,
        "evaluation_last_timestamp": evaluation["timestamp_local"].max().isoformat() if len(evaluation) else None,
    }
    return train, evaluation, audit


def _native(value: Any) -> Any:
    return value.item() if isinstance(value, np.generic) else value


class FeatureEncoder:
    """Training-fitted categorical vocabularies and numeric preprocessing.

    Every selected numeric input has a missingness indicator. Nonfinite inputs
    are median-imputed and standardized using fit rows only; indicators remain
    binary. Category index 0 is reserved for missing or unseen values. The input
    allowlist excludes current counts, outcome-derived flags and source labels.
    """

    def __init__(self, weather: bool = False, history: bool = False) -> None:
        self.weather = bool(weather)
        self.history = bool(history)
        self.numeric_columns = [
            *TIME_NUMERIC,
            *(WEATHER_NUMERIC if self.weather else []),
            *(LAG_COLUMNS if self.history else []),
        ]
        self.categories: dict[str, list[Any]] = {}
        self.medians: list[float] = []
        self.means: list[float] = []
        self.scales: list[float] = []
        self.fitted = False

    @property
    def numeric_names(self) -> list[str]:
        return self.numeric_columns + [f"{column}_missing" for column in self.numeric_columns]

    @property
    def category_sizes(self) -> dict[str, int]:
        self._require_fitted()
        return {key: len(values) + 1 for key, values in self.categories.items()}

    def _require_fitted(self) -> None:
        if not self.fitted:
            raise ValueError("FeatureEncoder must be fitted before transformation or serialization")

    def fit(self, train: pd.DataFrame) -> FeatureEncoder:
        if train.empty:
            raise ValueError("Cannot fit preprocessing on an empty training table")
        categories = {"site": "measurementpoint", "slot": "weekday_hour"}
        if self.weather:
            categories["weather"] = "weather_code"
        self.categories = {"site": [], "slot": [], "weather": []}
        for key, column in categories.items():
            values = train[column].dropna().unique()
            self.categories[key] = [_native(x) for x in sorted(values)]
        self.medians, self.means, self.scales = [], [], []
        for column in self.numeric_columns:
            values = train[column].to_numpy(dtype=np.float32, na_value=np.nan)
            observed = np.isfinite(values)
            median = float(np.median(values[observed])) if observed.any() else 0.0
            filled = np.where(observed, values, median)
            mean = float(np.mean(filled, dtype=np.float64))
            scale = float(np.std(filled, dtype=np.float64))
            self.medians.append(median)
            self.means.append(mean)
            self.scales.append(scale if np.isfinite(scale) and scale > 0 else 1.0)
        self.fitted = True
        return self

    def transform(self, frame: pd.DataFrame) -> dict[str, np.ndarray]:
        self._require_fitted()
        encoded: dict[str, np.ndarray] = {}
        for key, column in [("site", "measurementpoint"), ("slot", "weekday_hour")]:
            encoded[key] = pd.Index(self.categories[key]).get_indexer(frame[column]).astype(np.int64) + 1
        encoded["weather"] = (
            pd.Index(self.categories["weather"]).get_indexer(frame["weather_code"]).astype(np.int64) + 1
            if self.weather else np.zeros(len(frame), dtype=np.int64)
        )
        width = len(self.numeric_columns)
        numeric = np.empty((len(frame), 2 * width), dtype=np.float32)
        for index, column in enumerate(self.numeric_columns):
            values = frame[column].to_numpy(dtype=np.float32, na_value=np.nan)
            missing = ~np.isfinite(values)
            filled = np.where(missing, self.medians[index], values)
            numeric[:, index] = (filled - self.means[index]) / self.scales[index]
            numeric[:, index + width] = missing
        if not np.isfinite(numeric).all():
            raise ValueError("Numeric preprocessing produced nonfinite values")
        encoded["numeric"] = numeric
        return encoded

    def to_dict(self) -> dict[str, Any]:
        self._require_fitted()
        return {
            "version": 1, "weather": self.weather, "history": self.history,
            "numeric_columns": list(self.numeric_columns),
            "numeric_names": self.numeric_names,
            "categories": {key: list(values) for key, values in self.categories.items()},
            "medians": list(self.medians), "means": list(self.means), "scales": list(self.scales),
        }

    @classmethod
    def from_dict(cls, state: dict[str, Any]) -> FeatureEncoder:
        if state.get("version") != 1:
            raise ValueError("Unsupported FeatureEncoder state version")
        encoder = cls(weather=state["weather"], history=state["history"])
        if state["numeric_columns"] != encoder.numeric_columns or state["numeric_names"] != encoder.numeric_names:
            raise ValueError("Saved numeric inputs differ from the supported feature allowlist")
        if set(state["categories"]) != {"site", "slot", "weather"}:
            raise ValueError("Saved category vocabularies are incomplete")
        encoder.categories = {key: list(values) for key, values in state["categories"].items()}
        width = len(encoder.numeric_columns)
        for key in ["medians", "means", "scales"]:
            values = np.asarray(state[key], dtype=np.float64)
            if values.shape != (width,) or not np.isfinite(values).all():
                raise ValueError(f"Invalid saved {key}")
            setattr(encoder, key, values.tolist())
        if any(scale <= 0 for scale in encoder.scales):
            raise ValueError("Saved scales must be positive")
        encoder.fitted = True
        return encoder
