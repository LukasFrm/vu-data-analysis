"""Regression tests for the Part 5 comparisons against the checked-in evidence."""

import json
from pathlib import Path
import shutil
import tempfile
import unittest

import pandas as pd

from part5_checks import verify_holdout, verify_reproduction

ROOT = Path(__file__).resolve().parent


class ReproductionTests(unittest.TestCase):
    def test_holdout_tolerates_rounding_and_row_order_but_checks_identity(self):
        scores = pd.read_csv(ROOT / "results/part4/metrics.csv")
        mask = scores.phase.eq("test") & scores.model.str.startswith("ann_")
        metrics = scores.loc[mask, ["model", "rows", "mae", "rmse", "r2"]].iloc[::-1].copy()
        metrics["mae"] += 1e-6
        verify_holdout(metrics, ROOT)
        for column, change in [("rows", 1), ("mae", 0.1), ("r2", 0.001), ("model", "_other")]:
            with self.subTest(column=column), self.assertRaises(AssertionError):
                verify_holdout(metrics.assign(**{column: metrics[column] + change}), ROOT)
        with self.assertRaises(AssertionError):
            verify_holdout(metrics.iloc[1:], ROOT)

    def test_full_check_ignores_timing_but_detects_a_changed_epoch(self):
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder)
            for path in ["reports/coverage_report.csv", "reports/benchmark_metrics.csv",
                         "results/part3/analysis_run.json", "results/part3/rain_comparison_summary.csv",
                         "results/part3/weather_pca_variance.csv", "results/part4/metrics.csv",
                         "results/part4/weather_ablation.csv", "results/part4/validation_selection.json"]:
                (output / path).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(ROOT / path, output / path)
            benchmark = output / "reports/benchmark_metrics.csv"
            pd.read_csv(benchmark).assign(fit_and_predict_seconds=12.3).to_csv(benchmark, index=False)
            verify_reproduction(output, ROOT)
            selection = output / "results/part4/validation_selection.json"
            data = json.loads(selection.read_text(encoding="utf-8"))
            data["models"][data["selected_model"]]["selected_epoch"] += 1
            selection.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaisesRegex(AssertionError, "selected_epoch"):
                verify_reproduction(output, ROOT)


if __name__ == "__main__":
    unittest.main()
