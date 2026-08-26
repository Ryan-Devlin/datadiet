"""Streaming dataset analysis."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from datadiet.dataset import LoadStats, iter_dataset
from datadiet.features import approximate_token_count, simhash, text_fingerprint_bytes
from datadiet.index import RedundancyIndex


@dataclass(frozen=True)
class AnalysisResult:
    """Statistics collected from a dataset scan."""

    documents: int
    unique_examples: int
    exact_duplicates: int
    near_duplicates: int
    duplicate_rate: float
    characters: int
    approximate_tokens: int
    blank_rows: int
    invalid_rows: int
    conflicting_label_groups: int
    conflicting_label_rows: int
    labels: dict[str, int]


def analyze_dataset(
    path: str | Path,
    *,
    text_field: str = "text",
    label_field: str | None = None,
    near_threshold: int = 0,
    in_memory_index: bool = False,
) -> AnalysisResult:
    """Analyze a JSONL or CSV dataset in one streaming pass."""
    if not 0 <= near_threshold <= 3:
        raise ValueError("near_threshold must be between 0 and 3")

    stats = LoadStats()
    label_counts: Counter[str] = Counter()
    characters = 0
    approximate_tokens = 0
    unique_examples = 0
    exact_duplicates = 0
    near_duplicates = 0
    conflicting_label_groups = 0
    conflicting_label_rows = 0

    with RedundancyIndex(in_memory=in_memory_index) as index:
        for record in iter_dataset(
            path,
            text_field=text_field,
            label_field=label_field,
            stats=stats,
        ):
            label_counts[record.label_display] += 1
            characters += len(record.text)
            approximate_tokens += approximate_token_count(record.text)

            observation = index.observe_exact(
                text_fingerprint_bytes(record.text),
                record.label_key,
            )
            if observation.label_conflict:
                conflicting_label_rows += 1
            if observation.new_conflict_group:
                conflicting_label_groups += 1
            if not observation.new_example:
                exact_duplicates += 1
                continue

            unique_examples += 1
            if near_threshold:
                value = simhash(record.text)
                if index.find_near(value, record.label_key, near_threshold) is not None:
                    near_duplicates += 1
                else:
                    index.add_simhash(value, record.label_key)

    redundant = exact_duplicates + near_duplicates
    return AnalysisResult(
        documents=stats.valid_records,
        unique_examples=unique_examples,
        exact_duplicates=exact_duplicates,
        near_duplicates=near_duplicates,
        duplicate_rate=redundant / stats.valid_records if stats.valid_records else 0.0,
        characters=characters,
        approximate_tokens=approximate_tokens,
        blank_rows=stats.blank_rows,
        invalid_rows=stats.invalid_rows,
        conflicting_label_groups=conflicting_label_groups,
        conflicting_label_rows=conflicting_label_rows,
        labels=dict(sorted(label_counts.items())),
    )
