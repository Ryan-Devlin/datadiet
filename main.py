import argparse
import sys
from pathlib import Path

from datadiet.dedupe import analyze_duplicates
from datadiet.loader import load_jsonl
from datadiet.report import format_report


def parse_args() -> argparse.Namespace:
    """Read and validate command-line arguments."""
    parser = argparse.ArgumentParser(
        description="Analyze a JSONL dataset for exact duplicate text."
    )
    parser.add_argument("path", type=Path, help="path to the JSONL dataset")
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    if args.path.suffix.lower() != ".jsonl":
        print(f"Error: expected a .jsonl file, received: {args.path}", file=sys.stderr)
        return 2

    try:
        documents = load_jsonl(args.path)
    except (OSError, UnicodeError) as error:
        print(f"Error: could not read {args.path}: {error}", file=sys.stderr)
        return 1

    result = analyze_duplicates(documents)
    print(format_report(args.path, result))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
