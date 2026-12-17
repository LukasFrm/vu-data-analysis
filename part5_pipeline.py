"""Rebuild Parts 2-4 offline in a separate run directory."""

from __future__ import annotations

from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parent


def rebuild_data(output: Path) -> Path:
    """Use the archived weather response and traffic ZIP, never the live APIs."""
    import download_weather as weather
    import prepare_part2_data as traffic

    processed = output / "data" / "processed"
    processed.mkdir(parents=True, exist_ok=True)
    reports = output / "reports"
    joined = processed / traffic.MERGED_PATH.name
    with TemporaryDirectory(dir=processed) as tmp:
        weather_path = Path(tmp) / weather.OUTPUT_PATH.name
        traffic_path = Path(tmp) / traffic.TRAFFIC_PATH.name
        weather.prepare_archived_weather(weather_path)
        summary = traffic.write_traffic_parquet(traffic_path)
        coverage = traffic.merge_weather(
            summary, traffic_path=traffic_path, weather_path=weather_path, merged_path=joined,
            coverage_path=reports / traffic.COVERAGE_PATH.name,
            coverage_month_path=reports / traffic.COVERAGE_MONTH_PATH.name,
        )
    print(f"Joined {coverage['merged_rows']:,} detector-hours.", flush=True)
    return joined


def reproduce(output: Path) -> None:
    import benchmark_part2
    from part5_checks import verify_reproduction

    print("[1/5] Preparing the archived data", flush=True)
    joined = rebuild_data(output)
    print("[2/5] Fitting the Part 2 benchmarks", flush=True)
    reports = output / "reports"
    benchmark_part2.main(joined, reports / "benchmark_metrics.csv", reports / "benchmark_run.json")

    # Separate processes release memory between the two full-data stages.
    print("[3/5] Recreating Part 3 analysis and monthly features", flush=True)
    results = output / "results"
    subprocess.run([
        sys.executable, ROOT / "part3_analysis.py", "--input", joined,
        "--output", results / "part3", "--features", joined.parent / "part3_features",
    ], check=True)
    print("[4/5] Training, selecting, refitting and testing Part 4 models", flush=True)
    subprocess.run([
        sys.executable, ROOT / "part4_model.py", "--input", joined, "--output", results / "part4",
    ], check=True)
    print("[5/5] Comparing with the published results", flush=True)
    verify_reproduction(output, ROOT)
    print(f"Reproduction checks passed. Results saved in {output}")
