"""Checks for count predictions, actual fitting and validation checkpoint selection."""

from __future__ import annotations

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
import torch

from part4_data import FeatureEncoder, LAG_COLUMNS, TIME_NUMERIC, WEATHER_NUMERIC
from part4_model import (
    NetworkConfig, TrafficMLP, baseline_predictions, load_checkpoint, predict, regression_metrics,
    save_checkpoint, seed_everything, tensors, train_network,
)


def toy_frame(rows: int = 64) -> pd.DataFrame:
    x = np.linspace(-1, 1, rows, dtype=np.float32)
    frame = pd.DataFrame({
        "measurementpoint": np.where(np.arange(rows) % 2, 10, 20),
        "weekday_hour": np.where(np.arange(rows) % 2, 8, 9),
        "vehicle_count": 30 + 10 * x,
        "weather_code": np.where(np.arange(rows) % 2, 0, 61),
    })
    for column in [*TIME_NUMERIC, *WEATHER_NUMERIC, *LAG_COLUMNS]:
        frame[column] = np.zeros(rows, dtype=np.float32)
    frame["hour_sin"] = x
    frame["temperature_2m"] = 10 + 5 * x
    frame.loc[frame.index[::5], "temperature_2m"] = np.nan
    return frame


def training_args(**overrides) -> SimpleNamespace:
    values = {
        "seed": 42, "threads": 1, "device": "cpu", "learning_rate": 0.03,
        "weight_decay": 0.0, "batch_size": 16, "minimum_improvement": 0.0,
        "patience": 40,
    }
    values.update(overrides)
    return SimpleNamespace(**values)


def small_config() -> NetworkConfig:
    return NetworkConfig(
        hidden=(8, 4), site_embedding=2, slot_embedding=2,
        weather_embedding=2, dropout=0.0,
    )


class ModelTests(unittest.TestCase):
    def setUp(self):
        seed_everything(42, 1)

    def test_history_baselines_use_earlier_counts_and_training_fallback(self):
        train = pd.DataFrame({
            "measurementpoint": [10] * 4,
            "hour": [8] * 4,
            "weekday_hour": [8] * 4,
            "vehicle_count": [3.0, 7.0, 11.0, 7.0],
            "count_lag_1h": [3.0, 5.0, 7.0, np.nan],
            "count_lag_24h": [12.0] * 4,
            "count_lag_168h": [4.0] * 4,
        })
        evaluation = pd.DataFrame({
            "measurementpoint": [10] * 3,
            "hour": [8] * 3,
            "weekday_hour": [8] * 3,
            "count_lag_1h": [4.0, np.nan, 0.0],
            "count_lag_24h": [12.0, np.nan, 12.0],
            "count_lag_168h": [4.0, np.nan, 4.0],
        })
        predictions = baseline_predictions(train, evaluation)
        np.testing.assert_array_equal(predictions["lag1"], [4.0, 7.0, 0.0])
        np.testing.assert_array_equal(predictions["lag24"], [12.0, 7.0, 12.0])
        np.testing.assert_allclose(predictions["linear_lags"], [5.0, 7.0, 0.0])

    def test_metrics_use_count_units_and_predicted_minus_actual_bias(self):
        metrics = regression_metrics([1, 2, 3, 4], [0, 4, 2, 2])
        self.assertEqual(metrics["rows"], 4)
        self.assertEqual(metrics["mae"], 1.5)
        self.assertEqual(metrics["mse"], 2.5)
        self.assertAlmostEqual(metrics["rmse"], np.sqrt(2.5))
        self.assertEqual(metrics["r2"], -1.0)
        self.assertEqual(metrics["mean_error"], -0.5)
        constant = regression_metrics([2, 2], [2, 2])
        self.assertIsNone(constant["r2"])
        self.assertEqual(constant["mae"], 0)

    def test_metrics_reject_invalid_inputs(self):
        for actual, predicted in [([], []), ([1], [1, 2]), ([np.nan], [1]), ([1], [np.inf])]:
            with self.subTest(actual=actual, predicted=predicted), self.assertRaises(ValueError):
                regression_metrics(actual, predicted)

    def test_forward_predictions_are_finite_nonnegative_and_batched(self):
        for weather in [False, True]:
            with self.subTest(weather=weather):
                model = TrafficMLP({"site": 4, "slot": 10, "weather": 3}, 5, weather, small_config()).eval()
                inputs = {
                    "site": torch.tensor([0, 1, 2, 3, 1]),
                    "slot": torch.tensor([0, 8, 9, 1, 2]),
                    "weather": torch.tensor([0, 1, 2, 0, 1]),
                    "numeric": torch.linspace(-30, 30, 25).reshape(5, 5),
                }
                with torch.inference_mode():
                    direct = model(**inputs).numpy()
                self.assertEqual(direct.shape, (5,))
                self.assertTrue(np.isfinite(direct).all())
                self.assertTrue((direct >= 0).all())
                batched = predict(model, inputs, target_scale=10.0, batch_size=2, device="cpu")
                np.testing.assert_allclose(batched, direct * 10, rtol=1e-6)

    def test_checkpoint_restores_predictions_encoder_and_optimizer_state(self):
        frame = toy_frame(17)
        encoder = FeatureEncoder(weather=True, history=True).fit(frame)
        config = small_config()
        model = TrafficMLP(encoder.category_sizes, len(encoder.numeric_names), True, config)
        inputs = tensors(encoder.transform(frame))
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(**inputs), torch.tensor(frame.vehicle_count.to_numpy()) / 10)
        loss.backward()
        optimizer.step()
        before = predict(model, inputs, 10.0, 7, "cpu")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "nested" / "model.pt"
            save_checkpoint(path, model, encoder, config, 10.0, 3, optimizer, "toy", "2026-04-01")
            restored, saved_encoder, payload = load_checkpoint(path)
            after = predict(restored, tensors(saved_encoder.transform(frame)), payload["target_scale"], 7, "cpu")
            np.testing.assert_array_equal(before, after)
            self.assertEqual(saved_encoder.to_dict(), encoder.to_dict())
            self.assertEqual(payload["epoch"], 3)
            self.assertEqual(payload["fit_end"], "2026-04-01")
            self.assertEqual(payload["model_name"], "toy")
            self.assertTrue(payload["optimizer_state"]["state"])
            self.assertFalse(path.with_suffix(".tmp").exists())

    def test_training_updates_parameters_reduces_error_and_restores_best_epoch(self):
        train, evaluation = toy_frame(64), toy_frame(19)
        encoder = FeatureEncoder().fit(train)
        config, args = small_config(), training_args()
        seed_everything(args.seed, args.threads)
        initial = TrafficMLP(encoder.category_sizes, len(encoder.numeric_names), False, config)
        initial_state = {name: value.clone() for name, value in initial.state_dict().items()}
        scale = max(float(np.std(train.vehicle_count.to_numpy(dtype=np.float32), dtype=np.float64)), 1.0)
        inputs = tensors(encoder.transform(train))
        before = regression_metrics(train.vehicle_count, predict(initial, inputs, scale, 16, "cpu"))
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / "fit.pt"
            model, saved_encoder, payload, history = train_network(
                "toy", train, evaluation, encoder, config, args, path,
                "validation", 30, "2026-04-01",
            )
            after = regression_metrics(train.vehicle_count, predict(model, inputs, payload["target_scale"], 16, "cpu"))
            self.assertLess(after["mse"], before["mse"] * 0.5)
            self.assertTrue(any(not torch.equal(value, initial_state[name]) for name, value in model.state_dict().items()))
            best = min(history, key=lambda row: row["validation_mae"])
            self.assertEqual(payload["epoch"], best["epoch"])
            heldout = predict(model, tensors(saved_encoder.transform(evaluation)), payload["target_scale"], 16, "cpu")
            self.assertAlmostEqual(regression_metrics(evaluation.vehicle_count, heldout)["mae"], best["validation_mae"])
            self.assertEqual(len(pd.read_csv(path.with_suffix(".history.csv"))), len(history))

    def test_small_improvements_save_absolute_best_without_resetting_patience(self):
        train, evaluation = toy_frame(16), toy_frame(5)
        encoder = FeatureEncoder().fit(train)
        observed = evaluation.vehicle_count.to_numpy(dtype=np.float64)
        offsets = [5.0, 4.99, 5.01, 4.98, 1.0]
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / "fit.pt"
            with patch("part4_model.predict", side_effect=[observed + error for error in offsets]) as mocked:
                _, _, payload, history = train_network(
                    "toy", train, evaluation, encoder, small_config(),
                    training_args(minimum_improvement=0.1, patience=3),
                    path, "validation", 8, "2026-04-01",
                )
            self.assertEqual(mocked.call_count, 4)
            self.assertEqual(len(history), 4)
            self.assertEqual(payload["epoch"], 4)
            self.assertAlmostEqual(min(row["validation_mae"] for row in history), 4.98)

    def test_refit_uses_fixed_epoch_count_without_validation(self):
        train = toy_frame(16)
        encoder = FeatureEncoder().fit(train)
        with tempfile.TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            path = Path(directory) / "refit.pt"
            with patch("part4_model.predict", side_effect=AssertionError("Refit must not inspect validation")):
                _, _, payload, history = train_network(
                    "toy", train, None, encoder, small_config(), training_args(),
                    path, "refit", 3, "2026-07-01",
                )
            self.assertEqual(payload["epoch"], 3)
            self.assertEqual(len(history), 3)
            self.assertTrue(all(row["validation_mae"] is None for row in history))


if __name__ == "__main__":
    unittest.main()
