"""Command-line interface for DataDiet."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Sequence

from datadiet import __version__
from datadiet.analysis import analyze_dataset
from datadiet.benchmark import benchmark_subset
from datadiet.optimize import optimize_dataset
from datadiet.prune import prune_dataset
from datadiet.report import (
    format_analysis_report,
    format_benchmark_report,
    format_optimization_report,
    format_prune_report,
)


COMMANDS = {"analyze", "prune", "benchmark", "optimize"}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="datadiet",
        description="Analyze redundancy and build reproducible training-data subsets.",
    )
    parser.add_argument("--version", action="version", version=f"DataDiet {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)

    analyze = commands.add_parser("analyze", help="measure dataset redundancy")
    _add_input_options(analyze)
    analyze.add_argument(
        "--near-threshold",
        type=int,
        default=0,
        metavar="BITS",
        help="count SimHash neighbors within this Hamming distance (0 disables)",
    )
    analyze.add_argument(
        "--memory-index",
        action="store_true",
        help="use RAM instead of a temporary SQLite index",
    )

    prune = commands.add_parser("prune", help="write a smaller candidate dataset")
    _add_input_options(prune)
    prune.add_argument("output", type=Path, help="new .jsonl or .csv output path")
    prune.add_argument(
        "--target-ratio",
        type=float,
        default=1.0,
        metavar="RATIO",
        help="requested output fraction before label minimums (default: 1.0)",
    )
    prune.add_argument(
        "--near-threshold",
        type=int,
        default=0,
        metavar="BITS",
        help="remove same-label SimHash neighbors within this distance",
    )
    prune.add_argument(
        "--minimum-per-label",
        type=int,
        default=1,
        metavar="N",
        help="retain at least N candidates for every label (default: 1)",
    )
    prune.add_argument("--seed", type=int, default=0, help="deterministic sampling seed")
    prune.add_argument("--force", action="store_true", help="replace existing outputs")
    prune.add_argument(
        "--memory-index",
        action="store_true",
        help="use RAM instead of a temporary SQLite index",
    )

    benchmark = commands.add_parser(
        "benchmark",
        help="compare a subset with full data on a deterministic holdout",
    )
    benchmark.add_argument("input", type=Path, help="full source dataset")
    benchmark.add_argument("subset", type=Path, help="candidate subset dataset")
    benchmark.add_argument("--text-field", default="text")
    benchmark.add_argument("--label-field", default="label")
    benchmark.add_argument("--validation-ratio", type=float, default=0.2)
    benchmark.add_argument("--seed", type=int, default=0)
    benchmark.add_argument(
        "--dimensions",
        type=int,
        default=1 << 16,
        help="feature-hashing dimensions; must be a power of two",
    )
    benchmark.add_argument("--memory-index", action="store_true")

    optimize = commands.add_parser(
        "optimize",
        help="find the smallest candidate that passes a reference benchmark",
    )
    optimize.add_argument("input", type=Path, help="full labeled dataset")
    optimize.add_argument("output", type=Path, help="selected output dataset")
    optimize.add_argument("--text-field", default="text")
    optimize.add_argument("--label-field", default="label")
    optimize.add_argument(
        "--ratios",
        default="0.1,0.25,0.5,0.75,1.0",
        help="comma-separated candidate ratios",
    )
    optimize.add_argument("--tolerance", type=float, default=0.01)
    optimize.add_argument("--metric", choices=("macro_f1", "accuracy"), default="macro_f1")
    optimize.add_argument("--validation-ratio", type=float, default=0.2)
    optimize.add_argument("--near-threshold", type=int, default=0)
    optimize.add_argument("--minimum-per-label", type=int, default=2)
    optimize.add_argument("--seed", type=int, default=0)
    optimize.add_argument("--dimensions", type=int, default=1 << 16)
    optimize.add_argument("--force", action="store_true")
    optimize.add_argument("--memory-index", action="store_true")
    return parser


def _add_input_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("input", type=Path, help="input .jsonl or .csv dataset")
    parser.add_argument("--text-field", default="text", help='text column/key (default: "text")')
    parser.add_argument(
        "--label-field",
        default=None,
        help="optional class-label column/key",
    )


def main(argv: Sequence[str] | None = None) -> int:
    arguments = list(argv if argv is not None else sys.argv[1:])
    # Preserve v0.2 usage: ``python main.py data/sample.jsonl``.
    if arguments and arguments[0] not in COMMANDS and not arguments[0].startswith("-"):
        arguments.insert(0, "analyze")

    parser = build_parser()
    args = parser.parse_args(arguments)
    try:
        if args.command == "analyze":
            result = analyze_dataset(
                args.input,
                text_field=args.text_field,
                label_field=args.label_field,
                near_threshold=args.near_threshold,
                in_memory_index=args.memory_index,
            )
            print(format_analysis_report(args.input, result))
        elif args.command == "prune":
            result = prune_dataset(
                args.input,
                args.output,
                text_field=args.text_field,
                label_field=args.label_field,
                target_ratio=args.target_ratio,
                near_threshold=args.near_threshold,
                minimum_per_label=args.minimum_per_label,
                seed=args.seed,
                overwrite=args.force,
                in_memory_index=args.memory_index,
            )
            print(format_prune_report(result))
        elif args.command == "benchmark":
            result = benchmark_subset(
                args.input,
                args.subset,
                text_field=args.text_field,
                label_field=args.label_field,
                validation_ratio=args.validation_ratio,
                seed=args.seed,
                dimensions=args.dimensions,
                in_memory_index=args.memory_index,
            )
            print(format_benchmark_report(result))
        else:
            ratios = [float(value.strip()) for value in args.ratios.split(",") if value.strip()]
            result = optimize_dataset(
                args.input,
                args.output,
                label_field=args.label_field,
                text_field=args.text_field,
                ratios=ratios,
                tolerance=args.tolerance,
                metric=args.metric,
                validation_ratio=args.validation_ratio,
                near_threshold=args.near_threshold,
                minimum_per_label=args.minimum_per_label,
                seed=args.seed,
                dimensions=args.dimensions,
                overwrite=args.force,
                in_memory_index=args.memory_index,
            )
            print(format_optimization_report(result))
    except (OSError, UnicodeError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    return 0
