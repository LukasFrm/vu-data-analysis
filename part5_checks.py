"""Compare regenerated results with the compact evidence shipped in the project."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def _compare(actual: pd.DataFrame, expected: pd.DataFrame, keys: list[str], name: str) -> None:
    """Match rows by identity. Only floating-point measurements get a tolerance."""
    missing = expected.columns.difference(actual.columns)
    if len(missing):
        raise AssertionError(f"{name} is missing columns {missing.tolist()}")
    if keys:
        actual = actual.sort_values(keys).reset_index(drop=True)
        expected = expected.sort_values(keys).reset_index(drop=True)

    floats = expected.select_dtypes(include="floating").columns
    exact = expected.columns.difference(floats)
    pd.testing.assert_frame_equal(actual[exact], expected[exact], obj=name,
                                  check_dtype=False, check_exact=True)
    pd.testing.assert_frame_equal(actual[floats], expected[floats], obj=name,
                                  check_dtype=False, check_exact=False, rtol=1e-5, atol=1e-5)


def verify_holdout(metrics: pd.DataFrame, reference: Path) -> None:
    """Check all four saved networks on the complete Part 4 test cohort."""
    scores = pd.read_csv(reference / "results/part4/metrics.csv")
    mask = scores.phase.eq("test") & scores.model.str.startswith("ann_")
    expected = scores.loc[mask, ["model", "rows", "mae", "rmse", "r2"]]
    _compare(metrics, expected, ["model"], "ANN holdout scores")


def verify_reproduction(output: Path, reference: Path) -> None:
    """Check Parts 2–4 without relying on timings, file hashes or library versions."""
    tables = {
        "reports/coverage_report.csv": [],
        "reports/benchmark_metrics.csv": ["model"],
        "results/part3/rain_comparison_summary.csv": ["subset"],
        "results/part3/weather_pca_variance.csv": ["component"],
        "results/part4/metrics.csv": ["phase", "model"],
        "results/part4/weather_ablation.csv": ["pair", "condition"],
    }
    for path, keys in tables.items():
        expected = pd.read_csv(reference / path).drop(columns="fit_and_predict_seconds", errors="ignore")
        _compare(pd.read_csv(output / path), expected, keys, path)

    analysis = "results/part3/analysis_run.json"
    actual_run = json.loads((output / analysis).read_text(encoding="utf-8"))
    expected_run = json.loads((reference / analysis).read_text(encoding="utf-8"))
    for field in ("input_rows", "training_rows_part2_eligible", "training_rows_part3_eligible",
                  "stable_training_points", "feature_exported"):
        if actual_run.get(field) != expected_run[field]:
            raise AssertionError(f"{analysis} {field}: got {actual_run.get(field)}, expected {expected_run[field]}")

    selection = "results/part4/validation_selection.json"
    actual = json.loads((output / selection).read_text(encoding="utf-8"))
    expected = json.loads((reference / selection).read_text(encoding="utf-8"))
    if actual.get("selected_model") != expected["selected_model"]:
        raise AssertionError(f"{selection} selected_model: got {actual.get('selected_model')}, "
                             f"expected {expected['selected_model']}")
    actual_models = pd.DataFrame.from_dict(actual.get("models", {}), orient="index")
    expected_models = pd.DataFrame.from_dict(expected["models"], orient="index")
    _compare(actual_models.reset_index(names="model"), expected_models.reset_index(names="model"),
             ["model"], selection)
