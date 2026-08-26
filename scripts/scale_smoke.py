"""Generate a temporary dataset and time DataDiet's disk-backed analysis."""

from __future__ import annotations

import argparse
import json
import tempfile
import time
import tracemalloc
from pathlib import Path

from datadiet.analysis import analyze_dataset
from datadiet.prune import prune_dataset


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=100_000)
    parser.add_argument("--unique", type=int, default=50_000)
    parser.add_argument(
        "--prune-ratio",
        type=float,
        default=None,
        help="also time pruning to this fraction of input rows",
    )
    args = parser.parse_args()
    if args.rows <= 0 or args.unique <= 0:
        parser.error("--rows and --unique must be positive")

    with tempfile.TemporaryDirectory(prefix="datadiet-scale-") as directory:
        dataset = Path(directory) / "scale.jsonl"
        with dataset.open("w", encoding="utf-8", newline="\n") as file:
            for index in range(args.rows):
                identity = index % args.unique
                row = {
                    "text": f"synthetic document number {identity} for scale verification",
                    "label": "even" if identity % 2 == 0 else "odd",
                }
                file.write(json.dumps(row, separators=(",", ":")) + "\n")

        tracemalloc.start()
        started = time.perf_counter()
        result = analyze_dataset(dataset, label_field="label")
        elapsed = time.perf_counter() - started
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        prune_result = None
        prune_elapsed = 0.0
        prune_peak_bytes = 0
        if args.prune_ratio is not None:
            tracemalloc.start()
            prune_started = time.perf_counter()
            prune_result = prune_dataset(
                dataset,
                Path(directory) / "pruned.jsonl",
                label_field="label",
                target_ratio=args.prune_ratio,
            )
            prune_elapsed = time.perf_counter() - prune_started
            _, prune_peak_bytes = tracemalloc.get_traced_memory()
            tracemalloc.stop()

    print("DataDiet scale smoke test")
    print(f"Rows:                 {result.documents:,}")
    print(f"Unique examples:      {result.unique_examples:,}")
    print(f"Exact duplicates:     {result.exact_duplicates:,}")
    print(f"Elapsed:              {elapsed:.2f} seconds")
    print(f"Peak Python memory:   {peak_bytes / (1024 * 1024):.1f} MiB")
    if prune_result is not None:
        print("")
        print(f"Pruned rows:          {prune_result.output_documents:,}")
        print(f"Prune elapsed:        {prune_elapsed:.2f} seconds")
        print(f"Prune Python memory:  {prune_peak_bytes / (1024 * 1024):.1f} MiB")
    print("Note: SQLite and operating-system cache memory are not included in tracemalloc.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
