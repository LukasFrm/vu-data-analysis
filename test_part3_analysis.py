"""Checks for time alignment, missing observations and matched comparisons."""

import unittest

import numpy as np
import pandas as pd

from part3_analysis import WEATHER, detector_coverage, eligibility_waterfall, expected_hours, feature_frame, rain_comparison


class Part3Checks(unittest.TestCase):
    def test_eligibility_sequential_rules_and_owner(self):
        data = pd.DataFrame({"segment_name": pd.Series([None, "Mygtukams", "Street", "Street", "Street"], dtype="string"),
                             "vehicle_count": [20000., 20000., 20000., 5., 5.],
                             "model_eligible": [False, False, False, False, True],
                             **{column: [0., 0., 0., np.nan, 0.] for column in WEATHER}})
        result = eligibility_waterfall(data)
        self.assertEqual(result.remaining_rows.tolist(), [5, 4, 3, 2, 1])
        self.assertEqual(result.removed_at_step.sum(), 4)
        data.loc[4, "model_eligible"] = False
        with self.assertRaises(ValueError):
            eligibility_waterfall(data)

    def test_spring_clock_gap(self):
        hours = expected_hours(pd.Timestamp("2026-03-01"), pd.Timestamp("2026-03-31 23:00"))
        self.assertEqual(len(hours), 743)
        self.assertNotIn(pd.Timestamp("2026-03-29 03:00"), hours)

    def test_autumn_clock_repeat(self):
        hours = expected_hours(pd.Timestamp("2025-10-01"), pd.Timestamp("2025-10-31 23:00"))
        self.assertEqual(len(hours), 744)
        self.assertTrue(hours.is_unique)

    def test_coverage_includes_absent_point_months(self):
        data = pd.DataFrame({"measurementpoint": [1, 2], "timestamp_local": pd.to_datetime([
            "2026-01-01", "2026-02-01",
        ]), "model_eligible": [True, True]})
        coverage = detector_coverage(data)
        self.assertEqual(len(coverage), 4)
        absent = coverage[(coverage.measurementpoint == 1) & (coverage.period == "2026-02")]
        self.assertEqual(absent.iloc[0].coverage, 0)

    def test_exact_lags_never_cross_missing_hour_or_detector(self):
        data = pd.DataFrame({
            "measurementpoint": [1, 1, 1, 2],
            "timestamp_local": pd.to_datetime(["2026-06-30 23:00", "2026-07-01 01:00",
                                                "2026-07-01 02:00", "2026-07-01 02:00"]),
            "vehicle_count": [10., 20., 30., 999.], "part3_eligible": [True]*4,
            **{column: [0.]*4 for column in WEATHER},
        })
        result = feature_frame(data, {1})
        self.assertTrue(np.isnan(result.iloc[1].count_lag_1h))
        self.assertEqual(result.iloc[2].count_lag_1h, 20)
        self.assertTrue(np.isnan(result.iloc[3].count_lag_1h))
        self.assertEqual(result.iloc[0].partition, "train")
        self.assertEqual(result.iloc[1].partition, "test")
        data.loc[1, "part3_eligible"] = False
        result = feature_frame(data, {1})
        self.assertTrue(np.isnan(result.iloc[2].count_lag_1h))
        self.assertTrue(np.isnan(result.iloc[1].log1p_vehicle_count))

    def test_rain_matches_time_site_and_month(self):
        data = pd.DataFrame({
            "measurementpoint": [1]*4,
            "timestamp_local": pd.to_datetime(["2026-06-01 08:00", "2026-06-08 08:00",
                                                "2026-06-15 08:00", "2026-06-22 08:00"]),
            "vehicle_count": [100., 100., 80., 80.], "rain": [0., 0., 1., 2.],
            "snowfall": [0.]*4, "snow_depth": [0.]*4,
        })
        matched, summary = rain_comparison(data, "fixture")
        self.assertEqual(len(matched), 1)
        self.assertEqual(summary["rain_minus_dry"], -20)
        self.assertAlmostEqual(summary["difference_pct"], -20)
        data.loc[3, "timestamp_local"] = pd.Timestamp("2026-06-23 08:00")
        matched, _ = rain_comparison(data, "fixture")
        self.assertEqual(len(matched), 0)

    def test_no_rain_does_not_create_fake_comparison(self):
        data = pd.DataFrame({"measurementpoint": [1], "timestamp_local": pd.to_datetime(["2026-06-01"]),
                             "vehicle_count": [100.], "rain": [0.], "snowfall": [0.], "snow_depth": [0.]})
        matched, summary = rain_comparison(data, "fixture")
        self.assertTrue(matched.empty)
        self.assertIsNone(summary["rain_minus_dry"])


if __name__ == "__main__":
    unittest.main()
