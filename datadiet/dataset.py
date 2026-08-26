"""Streaming readers for the dataset formats supported by DataDiet."""

from __future__ import annotations

import csv
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, TextIO


SUPPORTED_SUFFIXES = {".jsonl", ".csv"}


@dataclass
class LoadStats:
    """Mutable counters populated while a dataset iterator is consumed."""

    total_rows: int = 0
    valid_records: int = 0
    blank_rows: int = 0
    invalid_rows: int = 0
    fieldnames: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class DatasetRecord:
    """A validated source row plus the fields DataDiet operates on."""

    row: dict[str, object]
    text: str
    label_key: str
    label_display: str
    source_number: int


def supported_format(path: str | Path) -> str:
    """Return the normalized suffix or raise for an unsupported format."""
    suffix = Path(path).suffix.lower()
    if suffix not in SUPPORTED_SUFFIXES:
        supported = ", ".join(sorted(SUPPORTED_SUFFIXES))
        raise ValueError(f"unsupported dataset format {suffix or '(none)'}; use {supported}")
    return suffix


def canonical_label(value: object) -> tuple[str, str] | None:
    """Return a type-safe comparison key and a readable label.

    ``1`` and ``"1"`` receive different keys so mixed JSON types cannot be
    silently merged into one class.
    """
    if value is None or isinstance(value, (dict, list)):
        return None
    if isinstance(value, float) and not math.isfinite(value):
        return None

    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{type(value).__name__}:{encoded}", str(value)


def iter_dataset(
    path: str | Path,
    *,
    text_field: str = "text",
    label_field: str | None = None,
    stats: LoadStats | None = None,
    warning_stream: TextIO | None = None,
) -> Iterator[DatasetRecord]:
    """Yield validated records from JSONL or CSV without loading the file.

    Invalid individual rows are reported and skipped. File-level failures are
    deliberately allowed to reach the caller because continuing would be
    unsafe or impossible.
    """
    dataset_path = Path(path)
    suffix = supported_format(dataset_path)
    stats = stats if stats is not None else LoadStats()
    warning_stream = warning_stream if warning_stream is not None else sys.stderr

    if suffix == ".jsonl":
        yield from _iter_jsonl(
            dataset_path,
            text_field=text_field,
            label_field=label_field,
            stats=stats,
            warning_stream=warning_stream,
        )
    else:
        yield from _iter_csv(
            dataset_path,
            text_field=text_field,
            label_field=label_field,
            stats=stats,
            warning_stream=warning_stream,
        )


def _validated_record(
    row: object,
    *,
    source_number: int,
    text_field: str,
    label_field: str | None,
    stats: LoadStats,
    warning_stream: TextIO,
) -> DatasetRecord | None:
    if not isinstance(row, dict) or not isinstance(row.get(text_field), str):
        _warn(
            f'line {source_number} does not contain a valid "{text_field}" field.',
            stats,
            warning_stream,
        )
        return None

    if label_field is None:
        label_key, label_display = "__all__", "All documents"
    else:
        label = canonical_label(row.get(label_field)) if label_field in row else None
        if label is None:
            _warn(
                f'line {source_number} does not contain a valid "{label_field}" label.',
                stats,
                warning_stream,
            )
            return None
        label_key, label_display = label

    stats.valid_records += 1
    return DatasetRecord(
        row=dict(row),
        text=row[text_field],
        label_key=label_key,
        label_display=label_display,
        source_number=source_number,
    )


def _iter_jsonl(
    path: Path,
    *,
    text_field: str,
    label_field: str | None,
    stats: LoadStats,
    warning_stream: TextIO,
) -> Iterator[DatasetRecord]:
    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            stats.total_rows += 1
            if not line.strip():
                stats.blank_rows += 1
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                _warn(
                    f"line {line_number} contains malformed JSON ({error.msg}).",
                    stats,
                    warning_stream,
                )
                continue

            record = _validated_record(
                row,
                source_number=line_number,
                text_field=text_field,
                label_field=label_field,
                stats=stats,
                warning_stream=warning_stream,
            )
            if record is not None:
                yield record


def _iter_csv(
    path: Path,
    *,
    text_field: str,
    label_field: str | None,
    stats: LoadStats,
    warning_stream: TextIO,
) -> Iterator[DatasetRecord]:
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames is None:
            raise ValueError("CSV file does not contain a header row")
        stats.fieldnames = list(reader.fieldnames)

        if text_field not in reader.fieldnames:
            raise ValueError(f'CSV header does not contain text field "{text_field}"')
        if label_field is not None and label_field not in reader.fieldnames:
            raise ValueError(f'CSV header does not contain label field "{label_field}"')

        try:
            for line_number, row in enumerate(reader, start=2):
                stats.total_rows += 1
                if not any(value and value.strip() for value in row.values()):
                    stats.blank_rows += 1
                    continue

                record = _validated_record(
                    row,
                    source_number=line_number,
                    text_field=text_field,
                    label_field=label_field,
                    stats=stats,
                    warning_stream=warning_stream,
                )
                if record is not None:
                    yield record
        except csv.Error as error:
            raise ValueError(f"malformed CSV near line {reader.line_num}: {error}") from error


def _warn(message: str, stats: LoadStats, warning_stream: TextIO) -> None:
    stats.invalid_rows += 1
    print(f"Warning: {message}", file=warning_stream)
