"""Checks for temporal separation, feature provenance and encoder persistence."""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import pandas as pd

from part4_data import (
    FeatureEncoder, LAG_COLUMNS, RAW_LAG_COLUMNS, RAW_WEATHER_NUMERIC,
    TIME_NUMERIC, WEATHER_NUMERIC, base_eligible, load_data, temporal_split,
)


def source_frame(rows: list[tuple[int, str, float, bool]]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=["measurementpoint", "timestamp_local", "vehicle_count", "model_eligible"])
    frame["timestamp_local"] = pd.to_datetime(frame["timestamp_local"])
    frame["model_eligible"] = frame["model_eligible"].astype("boolean")
    for column in RAW_WEATHER_NUMERIC:
        frame[column] = 0.0
    frame["temperature_2m"] = 10.0
    frame["relative_humidity_2m"] = 70.0
    frame["cloud_cover"] = 10.0
    frame["weather_code"] = pd.Series([0] * len(frame), dtype="Int16")
    return frame


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "input.parquet"
        frame.to_parquet(path, index=False)
        return load_data(path)


class DataTests(unittest.TestCase):
    def test_lags_use_exact_times_and_eligible_past_sources(self):
        frame = prepare(source_frame([
            (2, "2026-03-01 02:00", 400, True),
            (1, "2026-03-01 00:00", 10, True),
            (2, "2026-03-01 00:00", 200, True),
            (1, "2026-03-01 02:00", 30, True),
            (1, "2026-03-01 03:00", 40, False),
            (1, "2026-03-01 04:00", 50, True),
            (1, "2026-03-02 00:00", 60, True),
            (1, "2026-03-08 00:00", 70, True),
        ]))
        keys = frame.set_index(["measurementpoint", "timestamp_local"])
        self.assertEqual(len(frame), 8)
        self.assertTrue(np.isnan(keys.loc[(1, pd.Timestamp("2026-03-01 02:00")), "count_lag_1h"]))
        self.assertEqual(keys.loc[(1, pd.Timestamp("2026-03-01 03:00")), "count_lag_1h"], 30)
        self.assertTrue(np.isnan(keys.loc[(1, pd.Timestamp("2026-03-01 04:00")), "count_lag_1h"]))
        self.assertEqual(keys.loc[(1, pd.Timestamp("2026-03-02")), "count_lag_24h"], 10)
        self.assertEqual(keys.loc[(1, pd.Timestamp("2026-03-08")), "count_lag_168h"], 10)
        np.testing.assert_allclose(frame[LAG_COLUMNS].to_numpy(), np.log1p(frame[RAW_LAG_COLUMNS].to_numpy()), equal_nan=True)
        self.assertTrue(all(frame[column].dtype == np.float32 for column in [*RAW_LAG_COLUMNS, *LAG_COLUMNS]))

    def test_split_keeps_training_only_sites_and_drops_unknown_evaluation_sites(self):
        frame = prepare(source_frame([
            (1, "2026-03-31 22:00", 10, True),
            (2, "2026-03-31 23:00", 20, True),
            (1, "2026-04-01 00:00", 30, True),
            (3, "2026-04-01 00:00", 40, True),
            (1, "2026-04-01 01:00", 50, False),
            (1, "2026-07-01 00:00", 60, True),
        ]))
        train, evaluation, audit = temporal_split(frame, "2026-04-01", "2026-07-01")
        self.assertEqual(set(train.measurementpoint), {1, 2})
        self.assertEqual(evaluation.vehicle_count.tolist(), [30])
        self.assertLess(train.timestamp_local.max(), evaluation.timestamp_local.min())
        self.assertEqual(audit["evaluation_excluded_unknown_sites"], 1)
        self.assertEqual(audit["evaluation_excluded_ineligible"], 1)
        self.assertEqual(audit["rows_after_evaluation_end"], 1)

    def test_fit_statistics_and_vocabularies_ignore_later_rows(self):
        raw = source_frame([
            (1, "2026-03-31 22:00", 10, True),
            (2, "2026-03-31 23:00", 20, True),
            (1, "2026-04-01 00:00", 30, True),
        ])
        raw["temperature_2m"] = [10.0, 20.0, 1_000_000.0]
        raw["weather_code"] = pd.Series([0, 1, 99], dtype="Int16")
        frame = prepare(raw)
        train, evaluation, _ = temporal_split(frame, "2026-04-01")
        encoder = FeatureEncoder(weather=True).fit(train)
        column = encoder.numeric_columns.index("temperature_2m")
        self.assertEqual(encoder.medians[column], 15)
        self.assertEqual(encoder.means[column], 15)
        self.assertEqual(encoder.scales[column], 5)
        before = json.dumps(encoder.to_dict(), allow_nan=False, sort_keys=True)
        encoded = encoder.transform(evaluation)
        self.assertEqual(encoded["weather"].tolist(), [0])
        self.assertEqual(json.dumps(encoder.to_dict(), allow_nan=False, sort_keys=True), before)
        self.assertAlmostEqual(float(encoded["numeric"][0, column]), (1_000_000 - 15) / 5, places=2)

    def test_unknown_categories_and_json_roundtrip(self):
        train = prepare(source_frame([(1, "2026-03-02 08:00", 10, True), (2, "2026-03-02 09:00", 20, True)]))
        encoder = FeatureEncoder(weather=True, history=True).fit(train)
        future = train.iloc[:1].copy()
        future["measurementpoint"] = 999
        future["weekday_hour"] = 167
        future["weather_code"] = 99
        encoded = encoder.transform(future)
        for key in ["site", "slot", "weather"]:
            self.assertEqual(encoded[key].dtype, np.int64)
            self.assertEqual(encoded[key].tolist(), [0])
        restored = FeatureEncoder.from_dict(json.loads(json.dumps(encoder.to_dict(), allow_nan=False)))
        self.assertEqual(restored.category_sizes, encoder.category_sizes)
        for key, values in encoded.items():
            np.testing.assert_array_equal(restored.transform(future)[key], values)

    def test_all_missing_constant_and_nonfinite_numeric_inputs(self):
        raw = source_frame([(1, "2026-03-02 08:00", 10, True), (1, "2026-03-02 09:00", 20, True)])
        raw["temperature_2m"] = np.nan
        raw["snow_depth"] = np.nan
        frame = prepare(raw)
        self.assertTrue(frame.is_freezing.isna().all())
        self.assertTrue(frame.is_snow.isna().all())
        encoder = FeatureEncoder(weather=True, history=True).fit(frame)
        encoded = encoder.transform(frame)["numeric"]
        self.assertTrue(np.isfinite(encoded).all())
        self.assertEqual(encoded.dtype, np.float32)
        temp = encoder.numeric_names.index("temperature_2m")
        missing = encoder.numeric_names.index("temperature_2m_missing")
        np.testing.assert_array_equal(encoded[:, temp], [0, 0])
        np.testing.assert_array_equal(encoded[:, missing], [1, 1])
        future = frame.iloc[:1].copy()
        future["temperature_2m"] = 7.0
        future["cloud_cover"] = np.inf
        changed = encoder.transform(future)["numeric"]
        self.assertEqual(changed[0, temp], 7)
        self.assertEqual(changed[0, missing], 0)
        self.assertEqual(changed[0, encoder.numeric_names.index("cloud_cover_missing")], 1)

    def test_allowlist_ignores_target_quality_and_labels(self):
        frame = prepare(source_frame([(1, "2026-03-02 08:00", 10, True), (1, "2026-03-02 09:00", 20, True)]))
        for weather in [False, True]:
            for history in [False, True]:
                encoder = FeatureEncoder(weather=weather, history=history).fit(frame)
                changed = frame.copy()
                changed["vehicle_count"] = 999999
                changed["model_eligible"] = False
                changed["part3_eligible"] = False
                changed["stable_training_point"] = True
                changed["log1p_vehicle_count"] = 100
                changed["segment_name"] = "changed label"
                changed["partition"] = "test"
                for key, values in encoder.transform(frame).items():
                    np.testing.assert_array_equal(encoder.transform(changed)[key], values)
                expected = len(TIME_NUMERIC) + (len(WEATHER_NUMERIC) if weather else 0) + (len(LAG_COLUMNS) if history else 0)
                self.assertEqual(len(encoder.numeric_names), 2 * expected)
                if not weather:
                    np.testing.assert_array_equal(encoder.transform(changed)["weather"], np.zeros(len(frame)))

    def test_static_eligibility_rejects_missing_nonfinite_negative_counts(self):
        frame = pd.DataFrame({"vehicle_count": [0, 4, -1, np.nan, np.inf, 5, 6],
                              "model_eligible": pd.Series([True, True, True, True, True, False, None], dtype="boolean")})
        self.assertEqual(base_eligible(frame).tolist(), [True, True, False, False, False, False, False])

    def test_invalid_time_keys_fail(self):
        original = source_frame([(1, "2026-03-02 08:00", 10, True)])
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            prepare(pd.concat([original, original], ignore_index=True))
        aware = original.copy()
        aware["timestamp_local"] = aware.timestamp_local.dt.tz_localize("UTC")
        with self.assertRaisesRegex(ValueError, "naive"):
            prepare(aware)
        partial = original.copy()
        partial["timestamp_local"] += pd.Timedelta(minutes=1)
        with self.assertRaisesRegex(ValueError, "whole hours"):
            prepare(partial)


if __name__ == "__main__":
    unittest.main()
