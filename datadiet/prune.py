"""Deterministic, label-aware dataset pruning."""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import sqlite3
import tempfile
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Iterator

from datadiet import __version__
from datadiet.dataset import DatasetRecord, LoadStats, iter_dataset, supported_format
from datadiet.features import simhash, stable_priority, text_fingerprint_bytes
from datadiet.index import RedundancyIndex


@dataclass(frozen=True)
class PruneResult:
    """A complete accounting of one pruning run."""

    input_documents: int
    candidate_documents: int
    output_documents: int
    exact_duplicates_removed: int
    near_duplicates_removed: int
    sampled_documents_removed: int
    conflicting_label_groups: int
    conflicting_label_rows: int
    invalid_rows: int
    blank_rows: int
    reduction_rate: float
    input_labels: dict[str, int]
    output_labels: dict[str, int]
    output_path: str
    manifest_path: str


class CandidateStore:
    """Keep candidate rows on disk and perform exact stratified selection."""

    def __init__(self) -> None:
        handle, raw_path = tempfile.mkstemp(prefix="datadiet-candidates-", suffix=".sqlite3")
        os.close(handle)
        self.path = Path(raw_path)
        self.connection = sqlite3.connect(raw_path)
        self.connection.execute("PRAGMA synchronous = OFF")
        self.connection.execute("PRAGMA journal_mode = OFF")
        self.connection.executescript(
            """
            CREATE TABLE candidates (
                source_number INTEGER NOT NULL,
                label_key TEXT NOT NULL,
                label_display TEXT NOT NULL,
                priority BLOB NOT NULL,
                payload TEXT NOT NULL
            );
            CREATE INDEX candidate_selection
                ON candidates (label_key, priority, source_number);
            CREATE TABLE quotas (
                label_key TEXT PRIMARY KEY,
                quota INTEGER NOT NULL
            );
            """
        )

    def __enter__(self) -> CandidateStore:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()
        self.path.unlink(missing_ok=True)

    def add(self, record: DatasetRecord, *, seed: int) -> None:
        payload = json.dumps(record.row, ensure_ascii=False, separators=(",", ":"))
        self.connection.execute(
            """
            INSERT INTO candidates
                (source_number, label_key, label_display, priority, payload)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                record.source_number,
                record.label_key,
                record.label_display,
                stable_priority(record.text, record.label_key, seed),
                payload,
            ),
        )

    def selected_rows(self, quotas: dict[str, int]) -> Iterator[dict[str, object]]:
        self.connection.execute("DELETE FROM quotas")
        self.connection.executemany(
            "INSERT INTO quotas (label_key, quota) VALUES (?, ?)",
            quotas.items(),
        )
        rows = self.connection.execute(
            """
            WITH ranked AS (
                SELECT
                    c.source_number,
                    c.payload,
                    ROW_NUMBER() OVER (
                        PARTITION BY c.label_key
                        ORDER BY c.priority, c.source_number
                    ) AS rank_in_label,
                    q.quota
                FROM candidates AS c
                JOIN quotas AS q ON q.label_key = c.label_key
            )
            SELECT payload
            FROM ranked
            WHERE rank_in_label <= quota
            ORDER BY source_number
            """
        )
        for (payload,) in rows:
            yield json.loads(payload)


def allocate_label_quotas(
    candidate_counts: dict[str, int],
    target_total: int,
    *,
    minimum_per_label: int,
) -> dict[str, int]:
    """Allocate an exact output size while retaining every represented label."""
    if minimum_per_label < 0:
        raise ValueError("minimum_per_label cannot be negative")
    if not candidate_counts:
        return {}

    total_candidates = sum(candidate_counts.values())
    target_total = min(max(target_total, 0), total_candidates)
    quotas = {
        label: min(count, minimum_per_label)
        for label, count in candidate_counts.items()
    }
    target_total = max(target_total, sum(quotas.values()))
    remaining = target_total - sum(quotas.values())
    capacities = {
        label: candidate_counts[label] - quotas[label]
        for label in candidate_counts
    }
    available = sum(capacities.values())
    if remaining == 0 or available == 0:
        return quotas

    fractional: list[tuple[float, str]] = []
    allocated = 0
    for label in sorted(candidate_counts):
        ideal = remaining * capacities[label] / available
        addition = min(capacities[label], math.floor(ideal))
        quotas[label] += addition
        allocated += addition
        fractional.append((ideal - addition, label))

    leftovers = remaining - allocated
    for _, label in sorted(fractional, key=lambda item: (-item[0], item[1])):
        if leftovers == 0:
            break
        if quotas[label] < candidate_counts[label]:
            quotas[label] += 1
            leftovers -= 1

    # The first remainder pass can leave slots only when a label hit capacity.
    if leftovers:
        for label in sorted(candidate_counts):
            available_for_label = candidate_counts[label] - quotas[label]
            addition = min(leftovers, available_for_label)
            quotas[label] += addition
            leftovers -= addition
            if leftovers == 0:
                break
    return quotas


def prune_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    text_field: str = "text",
    label_field: str | None = None,
    target_ratio: float = 1.0,
    near_threshold: int = 0,
    minimum_per_label: int = 1,
    seed: int = 0,
    overwrite: bool = False,
    in_memory_index: bool = False,
) -> PruneResult:
    """Create a reproducible, label-aware candidate training subset.

    Exact duplicate text is removed within each label. The same text carrying
    different labels is retained and reported as a conflict. Optional SimHash
    filtering removes very similar examples within a label. If further size
    reduction is requested, stable hash priorities select exact per-label
    quotas without depending on input order.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    source_stat = input_path.stat()
    input_format = supported_format(input_path)
    output_format = supported_format(output_path)
    if input_format != output_format:
        raise ValueError("input and output formats must match")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")
    if not 0 < target_ratio <= 1:
        raise ValueError("target_ratio must be greater than 0 and at most 1")
    if not 0 <= near_threshold <= 3:
        raise ValueError("near_threshold must be between 0 and 3")

    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    if not overwrite:
        for path in (output_path, manifest_path):
            if path.exists():
                raise FileExistsError(f"output already exists: {path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    stats = LoadStats()
    candidate_counts: Counter[str] = Counter()
    candidate_displays: dict[str, str] = {}
    input_counts: Counter[str] = Counter()
    exact_removed = 0
    near_removed = 0
    conflicting_groups = 0
    conflicting_rows = 0

    with RedundancyIndex(in_memory=in_memory_index) as index, CandidateStore() as candidates:
        for record in iter_dataset(
            input_path,
            text_field=text_field,
            label_field=label_field,
            stats=stats,
        ):
            input_counts[record.label_display] += 1
            observation = index.observe_exact(
                text_fingerprint_bytes(record.text),
                record.label_key,
            )
            if observation.label_conflict:
                conflicting_rows += 1
            if observation.new_conflict_group:
                conflicting_groups += 1
            if not observation.new_example:
                exact_removed += 1
                continue

            if near_threshold:
                value = simhash(record.text)
                if index.find_near(value, record.label_key, near_threshold) is not None:
                    near_removed += 1
                    continue
                index.add_simhash(value, record.label_key)

            candidates.add(record, seed=seed)
            candidate_counts[record.label_key] += 1
            candidate_displays[record.label_key] = record.label_display

        candidate_total = sum(candidate_counts.values())
        desired_total = min(candidate_total, math.ceil(stats.valid_records * target_ratio))
        quotas = allocate_label_quotas(
            dict(candidate_counts),
            desired_total,
            minimum_per_label=minimum_per_label,
        )
        output_counts_by_key = dict(quotas)

        final_source_stat = input_path.stat()
        if (
            source_stat.st_size != final_source_stat.st_size
            or source_stat.st_mtime_ns != final_source_stat.st_mtime_ns
        ):
            raise ValueError("input dataset changed while it was being pruned")

        write_dataset_atomic(
            output_path,
            candidates.selected_rows(quotas),
            fieldnames=stats.fieldnames,
        )

    output_total = sum(output_counts_by_key.values())
    output_display_counts: Counter[str] = Counter()
    for key, count in output_counts_by_key.items():
        output_display_counts[candidate_displays[key]] += count

    result = PruneResult(
        input_documents=stats.valid_records,
        candidate_documents=candidate_total,
        output_documents=output_total,
        exact_duplicates_removed=exact_removed,
        near_duplicates_removed=near_removed,
        sampled_documents_removed=candidate_total - output_total,
        conflicting_label_groups=conflicting_groups,
        conflicting_label_rows=conflicting_rows,
        invalid_rows=stats.invalid_rows,
        blank_rows=stats.blank_rows,
        reduction_rate=(stats.valid_records - output_total) / stats.valid_records
        if stats.valid_records
        else 0.0,
        input_labels=dict(sorted(input_counts.items())),
        output_labels=dict(sorted(output_display_counts.items())),
        output_path=str(output_path),
        manifest_path=str(manifest_path),
    )
    _write_manifest_atomic(
        manifest_path,
        input_path=input_path,
        result=result,
        configuration={
            "text_field": text_field,
            "label_field": label_field,
            "target_ratio": target_ratio,
            "near_threshold": near_threshold,
            "minimum_per_label": minimum_per_label,
            "seed": seed,
        },
    )
    return result


def write_dataset_atomic(
    output_path: Path,
    rows: Iterator[dict[str, object]],
    *,
    fieldnames: list[str],
) -> None:
    handle, raw_path = tempfile.mkstemp(
        prefix=f".{output_path.name}.",
        suffix=".tmp",
        dir=output_path.parent,
    )
    os.close(handle)
    temporary_path = Path(raw_path)
    try:
        if output_path.suffix.lower() == ".jsonl":
            with temporary_path.open("w", encoding="utf-8", newline="\n") as file:
                for row in rows:
                    file.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")))
                    file.write("\n")
        else:
            with temporary_path.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=fieldnames, extrasaction="ignore")
                writer.writeheader()
                writer.writerows(rows)
        os.replace(temporary_path, output_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_manifest_atomic(
    manifest_path: Path,
    *,
    input_path: Path,
    result: PruneResult,
    configuration: dict[str, object],
) -> None:
    payload = {
        "datadiet_version": __version__,
        "created_at_utc": datetime.now(UTC).isoformat(),
        "source": {
            "path": str(input_path),
            "sha256": file_sha256(input_path),
        },
        "output": {
            "path": result.output_path,
            "sha256": file_sha256(Path(result.output_path)),
        },
        "configuration": configuration,
        "result": asdict(result),
    }
    handle, raw_path = tempfile.mkstemp(
        prefix=f".{manifest_path.name}.",
        suffix=".tmp",
        dir=manifest_path.parent,
    )
    os.close(handle)
    temporary_path = Path(raw_path)
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, manifest_path)
    finally:
        temporary_path.unlink(missing_ok=True)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()
