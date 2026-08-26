from pathlib import Path

from datadiet.dedupe import DedupeResult


def format_report(path: str | Path, result: DedupeResult) -> str:
    """Format an analysis result for display in a terminal."""
    return "\n".join(
        [
            "DataDiet Analysis",
            "--------------------------------",
            f"File: {path}",
            "",
            f"Documents:       {result.total}",
            f"Unique:          {result.unique}",
            f"Duplicates:      {result.duplicates}",
            f"Duplicate rate:  {result.duplicate_rate:.1%}",
        ]
    )
