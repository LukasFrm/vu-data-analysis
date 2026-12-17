"""Score the four fitted networks on identical detector-hours, without refitting."""

from __future__ import annotations

from datetime import date
import json
from pathlib import Path

import pandas as pd

from part4_data import RAW_LAG_COLUMNS, base_eligible, load_data
from part4_model import VARIANTS, load_checkpoint, predict, regression_metrics, seed_everything, tensors
from part5_checks import verify_holdout

ROOT = Path(__file__).resolve().parent
JOINED = ROOT / "data/processed/judu_traffic_weather_hourly.parquet"


def score(frame: pd.DataFrame, models: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Retain the original known-site cohort, even for a single day."""
    seed_everything(seed=42, threads=4)
    known = None
    metrics = []
    for name in VARIANTS:
        model, encoder, state = load_checkpoint(models / f"{name}.pt")
        if state["model_name"] != name or pd.Timestamp(state["fit_end"]) != pd.Timestamp("2026-07-01"):
            raise ValueError(f"{name} must be the final model refitted through June 2026")
        if known is None:
            known = encoder.categories["site"]
            frame = frame.loc[base_eligible(frame) & frame.measurementpoint.isin(known)]
            if frame.empty:
                raise ValueError("No eligible observations at known detectors in this period")
            columns = ["measurementpoint", "timestamp_local", "vehicle_count", "rain", *RAW_LAG_COLUMNS]
            predictions = frame[columns].copy()
        elif encoder.categories["site"] != known:
            raise ValueError(f"{name} has a different training detector vocabulary")

        inputs = tensors(encoder.transform(frame))
        values = predict(model, inputs, state["target_scale"], batch_size=8192, device="cpu")
        predictions[f"prediction_{name}"] = values
        metrics.append({"model": name, **regression_metrics(frame.vehicle_count, values)})
    return predictions, pd.DataFrame(metrics)


def write_viewer(path: Path, day: date, predictions: pd.DataFrame, metrics: pd.DataFrame) -> None:
    """Embed a single day's results and display labels in a portable offline file."""
    start = pd.Timestamp(day)
    labels = pd.read_parquet(
        JOINED, columns=["measurementpoint", "segment_name"],
        filters=[("timestamp_local", ">=", start), ("timestamp_local", "<", start + pd.Timedelta(days=1))],
    ).drop_duplicates("measurementpoint").set_index("measurementpoint").segment_name
    columns = ["hour", "vehicle_count", *(f"prediction_{name}" for name in VARIANTS), "rain"]
    sites = []
    table = predictions.assign(hour=predictions.timestamp_local.dt.hour)
    for point, group in table.groupby("measurementpoint", sort=True):
        values = group[columns].to_json(orient="values", double_precision=5)
        sites.append({"id": int(point), "label": str(labels.loc[point]), "values": json.loads(values)})
    payload = {"date": day.isoformat(), "rows": len(table), "sites": sites,
               "metrics": json.loads(metrics.to_json(orient="records"))}
    # Keep road names as data even if they contain HTML delimiters.
    data = json.dumps(payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    template = (ROOT / "demo_template.html").read_text(encoding="utf-8")
    path.write_text(template.replace("__DEMO_DATA__", data), encoding="utf-8")


def replay(output: Path, start: date, end: date, *, check: bool) -> None:
    print(f"Running four fitted networks on {start} to {end} (exclusive)...", flush=True)
    frame = load_data(JOINED, start=pd.Timestamp(start), end=pd.Timestamp(end))
    predictions, metrics = score(frame, ROOT / "models")
    metrics.to_csv(output / "metrics.csv", index=False)
    print(f"{len(predictions):,} detector-hours at {predictions.measurementpoint.nunique():,} known detectors")
    print(metrics[["model", "mae", "rmse", "r2"]].to_string(index=False, float_format="{:.4f}".format))
    if check:
        predictions.to_parquet(output / "predictions.parquet", index=False, compression="zstd")
        verify_holdout(metrics, ROOT)
        print(f"All four holdout scores match the reference. Results saved in {output}")
    else:
        predictions.to_csv(output / "predictions.csv", index=False)
        write_viewer(output / "demo.html", start, predictions, metrics)
        print(f"One day only. Open {output / 'demo.html'} to explore the predictions.")
