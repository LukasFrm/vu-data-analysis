#!/usr/bin/env python3
"""Replay Vilnius traffic predictions or reproduce the project from archived data."""

from __future__ import annotations

import argparse
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent
START = date(2026, 7, 1)
END = date(2026, 10, 1)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--date", type=date.fromisoformat, metavar="YYYY-MM-DD",
                       help="replay one local day in July-September 2026 (default 2026-07-01)")
    modes.add_argument("--holdout", action="store_true",
                       help="replay all four neural networks on the full test quarter and check scores")
    modes.add_argument("--reproduce", action="store_true",
                       help="rebuild the data, analysis and benchmarks, retrain all models and check results")
    parser.add_argument("--output", type=Path, help="custom empty directory for this run")
    args = parser.parse_args(argv)
    day = args.date or START
    if not START <= day < END:
        parser.error("--date must be between 2026-07-01 and 2026-09-30")
    if args.reproduce:
        name = "reproduction"
    elif args.holdout:
        name = "holdout"
    else:
        name = day.isoformat()
    output = args.output.resolve() if args.output else ROOT / "runs" / name
    require_empty = args.reproduce or args.output is not None
    if output.exists() and (not output.is_dir() or (require_empty and any(output.iterdir()))):
        parser.error(f"{output} is in use. Choose a new directory with --output.")
    output.mkdir(parents=True, exist_ok=True)

    if args.reproduce:
        from part5_pipeline import reproduce
        reproduce(output)
    else:
        from part5_replay import replay
        end = END if args.holdout else day + timedelta(days=1)
        replay(output, day, end, check=args.holdout)


if __name__ == "__main__":
    main()
