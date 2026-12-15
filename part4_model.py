#!/usr/bin/env python3
"""Train, validate, refit and evaluate the Part 4 traffic neural networks."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from part4_data import RAW_LAG_COLUMNS, FeatureEncoder, base_eligible, load_data, temporal_split

ROOT = Path(__file__).resolve().parent
VARIANTS = {
    "ann_time_site": (False, False),
    "ann_time_site_weather": (True, False),
    "ann_time_site_history": (False, True),
    "ann_time_site_weather_history": (True, True),
}


@dataclass
class NetworkConfig:
    hidden: tuple[int, int] = (64, 32)
    site_embedding: int = 16
    slot_embedding: int = 8
    weather_embedding: int = 4
    dropout: float = 0.05


class TrafficMLP(nn.Module):
    def __init__(self, sizes: dict, numeric_dim: int, weather: bool, config: NetworkConfig):
        super().__init__()
        self.use_weather = weather
        self.site = nn.Embedding(sizes["site"], config.site_embedding, padding_idx=0)
        self.slot = nn.Embedding(sizes["slot"], config.slot_embedding, padding_idx=0)
        self.weather = nn.Embedding(sizes["weather"], config.weather_embedding, padding_idx=0) if weather else None
        width = config.site_embedding + config.slot_embedding + numeric_dim
        width += config.weather_embedding if weather else 0
        layers = []
        for hidden in config.hidden:
            layers.extend([nn.Linear(width, hidden), nn.ReLU(), nn.Dropout(config.dropout)])
            width = hidden
        layers.extend([nn.Linear(width, 1), nn.Softplus()])
        self.regressor = nn.Sequential(*layers)

    def forward(self, site, slot, weather, numeric):
        pieces = [self.site(site), self.slot(slot), numeric]
        if self.weather is not None:
            pieces.append(self.weather(weather))
        return self.regressor(torch.cat(pieces, dim=1)).squeeze(1)


def seed_everything(seed: int, threads: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def regression_metrics(actual, predicted) -> dict:
    y = np.asarray(actual, dtype=np.float64)
    p = np.asarray(predicted, dtype=np.float64)
    if y.shape != p.shape or not len(y) or not np.isfinite(y).all() or not np.isfinite(p).all():
        raise ValueError("Metric inputs must be nonempty, finite and equally shaped")
    error = p - y
    mse = float(np.mean(error * error))
    denominator = float(np.sum((y - y.mean()) ** 2))
    return {"rows": len(y), "mae": float(np.mean(np.abs(error))), "rmse": float(np.sqrt(mse)),
            "r2": float(1 - np.sum(error * error) / denominator) if denominator else None,
            "mse": mse, "mean_error": float(error.mean())}


def tensors(encoded: dict) -> dict[str, torch.Tensor]:
    return {key: torch.from_numpy(np.ascontiguousarray(value)) for key, value in encoded.items()}


def predict(model: TrafficMLP, inputs: dict, target_scale: float, batch_size: int, device: str) -> np.ndarray:
    model.eval()
    count = len(inputs["site"])
    result = np.empty(count, dtype=np.float32)
    starts = range(0, count, batch_size)
    slices = (slice(begin, min(begin + batch_size, count)) for begin in starts)
    loader = DataLoader(
        TensorDataset(*inputs.values()), batch_size=None, sampler=slices,
        generator=torch.Generator(),
    )
    with torch.inference_mode():
        for begin, values in zip(starts, loader, strict=True):
            batch = {key: value.to(device) for key, value in zip(inputs, values, strict=True)}
            result[begin:begin + len(values[0])] = (model(**batch) * target_scale).cpu().numpy()
    if not np.isfinite(result).all():
        raise FloatingPointError("Nonfinite model predictions")
    return result


def save_checkpoint(path, model, encoder, config, target_scale, epoch, optimizer, model_name, fit_end):
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": 1, "model_name": model_name, "network_config": asdict(config),
               "encoder": encoder.to_dict(), "category_sizes": encoder.category_sizes,
               "numeric_dim": len(encoder.numeric_names), "weather": encoder.weather,
               "target_scale": target_scale, "epoch": epoch, "fit_end": fit_end,
               "model_state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()},
               "optimizer_state": optimizer.state_dict()}
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def load_checkpoint(path: Path, device="cpu"):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    config = NetworkConfig(**payload["network_config"])
    encoder = FeatureEncoder.from_dict(payload["encoder"])
    model = TrafficMLP(payload["category_sizes"], payload["numeric_dim"], payload["weather"], config)
    model.load_state_dict(payload["model_state"])
    model.to(device).eval()
    return model, encoder, payload


def train_network(name, train, evaluation, encoder, config, args, checkpoint, phase, epochs, fit_end):
    checkpoint.parent.mkdir(parents=True, exist_ok=True)
    seed_everything(args.seed, args.threads)
    x_train = tensors(encoder.transform(train))
    x_eval = tensors(encoder.transform(evaluation)) if evaluation is not None else None
    y_train = train.vehicle_count.to_numpy(dtype=np.float32)
    target_scale = max(float(np.std(y_train, dtype=np.float64)), 1.0)
    target = torch.from_numpy(y_train / target_scale)
    dataset = TensorDataset(*x_train.values(), target)
    # Keep DataLoader's worker-seed bookkeeping independent of shuffle and dropout.
    loader_generator = torch.Generator()
    model = TrafficMLP(encoder.category_sizes, len(encoder.numeric_names), encoder.weather, config).to(args.device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    criterion = nn.MSELoss()
    history = []
    best_mae = float("inf")
    patience_anchor = float("inf")
    best_epoch = 0
    stale = 0
    row_count = len(train)
    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        model.train()
        order = torch.randperm(row_count)
        # Fetch each full batch from the tensors in one indexing operation.
        loader = DataLoader(
            dataset, batch_size=None, sampler=order.split(args.batch_size),
            generator=loader_generator,
        )
        total_loss = 0.0
        for *values, observed in loader:
            batch = {key: value.to(args.device) for key, value in zip(x_train, values, strict=True)}
            observed = observed.to(args.device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(**batch), observed)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss: {name}, epoch {epoch}")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            total_loss += float(loss.detach()) * len(observed)
        train_loss = total_loss / row_count
        record = {"model": name, "phase": phase, "epoch": epoch, "train_loss": train_loss,
                  "train_rmse": float(np.sqrt(train_loss) * target_scale), "validation_loss": None,
                  "validation_mae": None, "validation_rmse": None, "validation_r2": None}
        if evaluation is not None:
            predictions = predict(model, x_eval, target_scale, args.batch_size, args.device)
            metrics = regression_metrics(evaluation.vehicle_count, predictions)
            record.update({"validation_loss": metrics["mse"] / target_scale ** 2,
                           "validation_mae": metrics["mae"], "validation_rmse": metrics["rmse"],
                           "validation_r2": metrics["r2"]})
            if metrics["mae"] < best_mae:
                best_mae = metrics["mae"]
                best_epoch = epoch
                save_checkpoint(checkpoint, model, encoder, config, target_scale, epoch, optimizer, name, fit_end)
            if metrics["mae"] < patience_anchor - args.minimum_improvement:
                patience_anchor = metrics["mae"]
                stale = 0
            else:
                stale += 1
        else:
            best_epoch = epoch
        record["seconds"] = time.perf_counter() - start
        history.append(record)
        text = f"{name} {phase} epoch {epoch:02d}: train RMSE={record['train_rmse']:.3f}"
        if evaluation is not None:
            text += f", validation MAE={record['validation_mae']:.3f} RMSE={record['validation_rmse']:.3f}"
        print(text + f" ({record['seconds']:.1f}s)", flush=True)
        pd.DataFrame(history).to_csv(checkpoint.with_suffix(".history.csv"), index=False)
        if evaluation is not None and stale >= args.patience:
            break
    if evaluation is None:
        save_checkpoint(checkpoint, model, encoder, config, target_scale, best_epoch, optimizer, name, fit_end)
    del model, optimizer, x_train, x_eval, target, dataset, loader
    gc.collect()
    restored, saved_encoder, payload = load_checkpoint(checkpoint, args.device)
    return restored, saved_encoder, payload, history


def baseline_predictions(train: pd.DataFrame, evaluation: pd.DataFrame) -> dict:
    global_mean = float(train.vehicle_count.mean())
    predictions = np.full(len(evaluation), global_mean, dtype=np.float32)
    for keys in [["measurementpoint"], ["measurementpoint", "hour"], ["measurementpoint", "weekday_hour"]]:
        means = train.groupby(keys, observed=True).vehicle_count.mean()
        index = evaluation[keys[0]] if len(keys) == 1 else pd.MultiIndex.from_frame(evaluation[keys])
        estimate = means.reindex(index).to_numpy(dtype=np.float32)
        predictions = np.where(np.isfinite(estimate), estimate, predictions)
    baselines = {"global_mean": np.full(len(evaluation), global_mean, dtype=np.float32),
                 "historical_mean": predictions}
    for hours in (1, 24):
        lag = evaluation[f"count_lag_{hours}h"].to_numpy(dtype=np.float32)
        baselines[f"lag{hours}"] = np.where(np.isfinite(lag), lag, predictions)

    linear_lags = make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        LinearRegression(),
    )
    linear_lags.fit(train[RAW_LAG_COLUMNS], train.vehicle_count)
    baselines["linear_lags"] = np.maximum(linear_lags.predict(evaluation[RAW_LAG_COLUMNS]), 0.0)
    return baselines


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def run(args) -> dict:
    output = args.output
    if (output / "run.json").exists() and not args.overwrite:
        raise FileExistsError(f"Run already exists: {output}; use a new --output or --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    print("Reading joined data and regenerating deterministic Part 3 features...", flush=True)
    frame = load_data(args.input)
    fit, validation, val_audit = temporal_split(frame, args.validation_start, args.test_start)
    final_train, test, test_audit = temporal_split(frame, args.test_start, args.test_end)
    if args.smoke_rows:
        fit = fit.sample(min(args.smoke_rows, len(fit)), random_state=args.seed).sort_values("timestamp_local")
        validation = validation[validation.measurementpoint.isin(fit.measurementpoint.unique())]
        validation = validation.sample(min(args.smoke_rows // 4, len(validation)), random_state=args.seed)
        final_train = final_train.sample(min(args.smoke_rows, len(final_train)), random_state=args.seed).sort_values("timestamp_local")
        test = test[test.measurementpoint.isin(final_train.measurementpoint.unique())]
        test = test.sample(min(args.smoke_rows // 4, len(test)), random_state=args.seed)
    del frame
    gc.collect()
    if min(len(fit), len(validation), len(final_train), len(test)) == 0:
        raise ValueError("A modelling partition is empty")
    config = NetworkConfig(hidden=tuple(args.hidden), dropout=args.dropout)
    manifest = {"status": "running", "smoke_test": bool(args.smoke_rows), "input_sha256": sha256(args.input),
                "input_file": args.input.name, "validation_start": args.validation_start,
                "test_start": args.test_start, "test_end_exclusive": args.test_end,
                "validation_split": val_audit, "test_split": test_audit,
                "actual_rows": {"fit": len(fit), "validation": len(validation), "refit": len(final_train), "test": len(test)},
                "network_config": asdict(config), "seed": args.seed, "device": args.device, "threads": args.threads,
                "batch_size": args.batch_size, "max_epochs": args.epochs, "patience": args.patience,
                "minimum_improvement_mae": args.minimum_improvement, "learning_rate": args.learning_rate,
                "weight_decay": args.weight_decay, "gradient_clip_norm": 5.0,
                "training_loss": "MSE on vehicle_count / training target standard deviation",
                "selection_metric": "validation MAE on original count scale",
                "eligibility": "Inherited Part 2 model_eligible plus finite nonnegative target; contextual screen and stable cohort not used",
                "lag_quality": "Exact earlier local-clock values passing static eligibility; no full-period learned flags reused",
                "forecast_scope": "Contemporaneous weather prediction; history variants additionally require observed earlier traffic in a rolling setup",
                "interpretation": "Predictive weather increment, not a causal effect; one seed, changing detector availability and one holdout period",
                "versions": {name: importlib.metadata.version(name) for name in ["torch", "pandas", "numpy", "pyarrow", "scikit-learn", "matplotlib"]},
                "python": os.sys.version.split()[0],
                "source_sha256": {name: sha256(ROOT / name) for name in ["part4_model.py", "part4_data.py", "part4_diagnostics.py"]}}
    write_json(output / "run.json", manifest)
    metrics = []
    histories = []
    selection = {}
    feature_rows = []
    for name, estimate in baseline_predictions(fit, validation).items():
        metrics.append({"model": name, "phase": "validation", **regression_metrics(validation.vehicle_count, estimate)})
    for name in args.models:
        weather, history = VARIANTS[name]
        encoder = FeatureEncoder(weather=weather, history=history).fit(fit)
        checkpoint = output / "models" / "validation" / f"{name}.pt"
        model, encoder, payload, records = train_network(name, fit, validation, encoder, config, args,
                                                        checkpoint, "validation", args.epochs, args.validation_start)
        histories.extend(records)
        prediction = predict(model, tensors(encoder.transform(validation)), payload["target_scale"], args.batch_size, args.device)
        score = regression_metrics(validation.vehicle_count, prediction)
        metrics.append({"model": name, "phase": "validation", **score})
        selection[name] = {"selected_epoch": payload["epoch"], "validation_mae": score["mae"],
                           "weather": weather, "history": history,
                           "parameters": sum(p.numel() for p in model.parameters())}
        for column in encoder.numeric_names:
            feature_rows.append({"model": name, "feature": column, "kind": "numeric"})
        for column in ["measurementpoint", "weekday_hour"] + (["weather_code"] if weather else []):
            feature_rows.append({"model": name, "feature": column, "kind": "categorical_embedding"})
        write_json(checkpoint.with_suffix(".encoder.json"), encoder.to_dict())
        pd.DataFrame(histories).to_csv(output / "history.csv", index=False)
        pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
        del model, encoder, prediction
        gc.collect()
    selected_model = min(selection, key=lambda key: selection[key]["validation_mae"])
    frozen = {"selected_model": selected_model, "models": selection,
              "rule": "Minimum validation MAE selects an epoch per variant and the diagnostic model before holdout evaluation"}
    write_json(output / "validation_selection.json", frozen)
    pd.DataFrame(feature_rows).to_csv(output / "feature_schema.csv", index=False)
    del fit, validation
    gc.collect()
    for name in args.models:
        weather, history = VARIANTS[name]
        encoder = FeatureEncoder(weather=weather, history=history).fit(final_train)
        checkpoint = output / "models" / "final" / f"{name}.pt"
        model, encoder, payload, records = train_network(name, final_train, None, encoder, config, args,
                                                        checkpoint, "refit", selection[name]["selected_epoch"], args.test_start)
        histories.extend(records)
        write_json(checkpoint.with_suffix(".encoder.json"), encoder.to_dict())
        pd.DataFrame(histories).to_csv(output / "history.csv", index=False)
        del model, encoder
        gc.collect()
    print("All training choices frozen; evaluating July–September holdout...", flush=True)
    predictions = test[["measurementpoint", "timestamp_local", "vehicle_count", "rain", "temperature_2m", "snowfall", "snow_depth"]].copy()
    for name, estimate in baseline_predictions(final_train, test).items():
        metrics.append({"model": name, "phase": "test", **regression_metrics(test.vehicle_count, estimate)})
        predictions[f"prediction_{name}"] = estimate
    for name in args.models:
        model, encoder, payload = load_checkpoint(output / "models" / "final" / f"{name}.pt", args.device)
        estimate = predict(model, tensors(encoder.transform(test)), payload["target_scale"], args.batch_size, args.device)
        metrics.append({"model": name, "phase": "test", **regression_metrics(test.vehicle_count, estimate)})
        predictions[f"prediction_{name}"] = estimate
        del model, encoder, estimate
        gc.collect()
    pd.DataFrame(metrics).to_csv(output / "metrics.csv", index=False)
    predictions.to_parquet(output / "predictions.parquet", index=False)
    from part4_diagnostics import create_diagnostics
    create_diagnostics(output, selected_model)
    manifest.update({"status": "complete", "elapsed_seconds": time.perf_counter() - started,
                     "selected_model": selected_model, "selection": selection})
    write_json(output / "run.json", manifest)
    print(pd.DataFrame(metrics).query("phase == 'test'").to_string(index=False), flush=True)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "data/processed/judu_traffic_weather_hourly.parquet")
    parser.add_argument("--output", type=Path, default=ROOT / "results/part4")
    parser.add_argument("--validation-start", default="2026-04-01")
    parser.add_argument("--test-start", default="2026-07-01")
    parser.add_argument("--test-end", default="2026-10-01")
    parser.add_argument("--models", nargs="+", choices=VARIANTS, default=list(VARIANTS))
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--patience", type=int, default=4)
    parser.add_argument("--minimum-improvement", type=float, default=0.02)
    parser.add_argument("--hidden", type=int, nargs=2, default=[64, 32])
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--weight-decay", type=float, default=0.0001)
    parser.add_argument("--batch-size", type=int, default=8192)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-rows", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--predict-checkpoint", type=Path)
    parser.add_argument("--prediction-start")
    parser.add_argument("--prediction-end")
    args = parser.parse_args()
    if not pd.Timestamp(args.validation_start) < pd.Timestamp(args.test_start) < pd.Timestamp(args.test_end):
        parser.error("Require validation-start < test-start < test-end")
    if min(args.epochs, args.patience, args.batch_size, args.threads) < 1 or args.smoke_rows < 0:
        parser.error("Epochs, patience, batch size and threads must be positive")
    if args.predict_checkpoint:
        seed_everything(args.seed, args.threads)
        frame = load_data(args.input)
        if args.prediction_start:
            frame = frame[frame.timestamp_local >= pd.Timestamp(args.prediction_start)]
        if args.prediction_end:
            frame = frame[frame.timestamp_local < pd.Timestamp(args.prediction_end)]
        model, encoder, payload = load_checkpoint(args.predict_checkpoint, args.device)
        out = frame[["measurementpoint", "timestamp_local"]].copy()
        out["evaluation_eligible"] = base_eligible(frame) & frame.measurementpoint.isin(encoder.categories["site"])
        out["prediction"] = predict(model, tensors(encoder.transform(frame)), payload["target_scale"], args.batch_size, args.device)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        out.to_parquet(args.output, index=False)
        print(f"Saved {len(out):,} predictions to {args.output}")
    else:
        run(args)


if __name__ == "__main__":
    main()
