"""Experiment-driven selection of a candidate training subset."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from io import StringIO
from itertools import chain
from pathlib import Path
from typing import Sequence

from datadiet import __version__
from datadiet.benchmark import (
    BenchmarkResult,
    EmptySubsetTrainingError,
    benchmark_subset,
    is_validation_text,
)
from datadiet.dataset import LoadStats, iter_dataset
from datadiet.prune import (
    PruneResult,
    file_sha256,
    prune_dataset,
    write_dataset_atomic,
)


@dataclass(frozen=True)
class OptimizationTrial:
    target_ratio: float
    output_documents: int
    reduction_rate: float
    full_score: float
    subset_score: float
    score_delta: float
    meets_tolerance: bool


@dataclass(frozen=True)
class OptimizationResult:
    """The selected subset and the evidence used to choose it."""

    metric: str
    tolerance: float
    full_score: float
    selected_score: float
    selected_target_ratio: float
    output_documents: int
    validation_documents: int
    reduction_rate: float
    meets_tolerance: bool
    used_full_training_fallback: bool
    trials: list[OptimizationTrial]
    output_path: str
    manifest_path: str


def optimize_dataset(
    input_path: str | Path,
    output_path: str | Path,
    *,
    label_field: str,
    text_field: str = "text",
    ratios: Sequence[float] = (0.1, 0.25, 0.5, 0.75, 1.0),
    tolerance: float = 0.01,
    metric: str = "macro_f1",
    validation_ratio: float = 0.2,
    near_threshold: int = 0,
    minimum_per_label: int = 2,
    seed: int = 0,
    dimensions: int = 1 << 16,
    overwrite: bool = False,
    in_memory_index: bool = False,
) -> OptimizationResult:
    """Evaluate candidate sizes and write the smallest passing subset.

    This finds the smallest subset among the requested ratios that preserves a
    lightweight reference model's held-out score within ``tolerance``. The real
    target model must still be used for final validation.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)
    source_stat = input_path.stat()
    if metric not in {"macro_f1", "accuracy"}:
        raise ValueError('metric must be "macro_f1" or "accuracy"')
    if not 0 <= tolerance <= 1:
        raise ValueError("tolerance must be between 0 and 1")
    normalized_ratios = sorted(set(ratios))
    if not normalized_ratios or any(not 0 < ratio <= 1 for ratio in normalized_ratios):
        raise ValueError("ratios must contain values greater than 0 and at most 1")
    if input_path.suffix.lower() != output_path.suffix.lower():
        raise ValueError("input and output formats must match")
    if input_path.resolve() == output_path.resolve():
        raise ValueError("input and output paths must be different")

    manifest_path = output_path.with_suffix(output_path.suffix + ".manifest.json")
    if not overwrite:
        for path in (output_path, manifest_path):
            if path.exists():
                raise FileExistsError(f"output already exists: {path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    baseline = benchmark_subset(
        input_path,
        input_path,
        text_field=text_field,
        label_field=label_field,
        validation_ratio=validation_ratio,
        seed=seed,
        dimensions=dimensions,
        in_memory_index=in_memory_index,
    )
    full_score, _ = _scores(baseline, metric)
    repeated_pass_warnings = StringIO()

    with tempfile.TemporaryDirectory(prefix="datadiet-optimize-") as raw_directory:
        directory = Path(raw_directory)
        training_source = directory / f"training-source{input_path.suffix.lower()}"
        training_documents = _write_training_partition(
            input_path,
            training_source,
            text_field=text_field,
            label_field=label_field,
            validation_ratio=validation_ratio,
            seed=seed,
            warning_stream=repeated_pass_warnings,
        )
        if training_documents != baseline.full_training_documents:
            raise ValueError("training split changed between benchmark passes")
        final_source_stat = input_path.stat()
        if (
            source_stat.st_size != final_source_stat.st_size
            or source_stat.st_mtime_ns != final_source_stat.st_mtime_ns
        ):
            raise ValueError("input dataset changed while it was being optimized")

        trials: list[OptimizationTrial] = []
        artifacts: list[tuple[Path, PruneResult, BenchmarkResult | None]] = []
        for index, ratio in enumerate(normalized_ratios):
            candidate_path = directory / f"candidate-{index}{input_path.suffix.lower()}"
            prune_result = prune_dataset(
                training_source,
                candidate_path,
                text_field=text_field,
                label_field=label_field,
                target_ratio=ratio,
                near_threshold=near_threshold,
                minimum_per_label=minimum_per_label,
                seed=seed,
                overwrite=True,
                in_memory_index=in_memory_index,
            )
            try:
                current_source_stat = input_path.stat()
                if (
                    source_stat.st_size != current_source_stat.st_size
                    or source_stat.st_mtime_ns != current_source_stat.st_mtime_ns
                ):
                    raise ValueError("input dataset changed while it was being optimized")
                benchmark = benchmark_subset(
                    input_path,
                    candidate_path,
                    text_field=text_field,
                    label_field=label_field,
                    validation_ratio=validation_ratio,
                    seed=seed,
                    dimensions=dimensions,
                    in_memory_index=in_memory_index,
                    warning_stream=repeated_pass_warnings,
                )
                _, subset_score = _scores(benchmark, metric)
                meets_tolerance = subset_score >= full_score - tolerance
            except EmptySubsetTrainingError:
                benchmark = None
                subset_score = 0.0
                meets_tolerance = False
            trial = OptimizationTrial(
                target_ratio=ratio,
                output_documents=prune_result.output_documents,
                reduction_rate=prune_result.reduction_rate,
                full_score=full_score,
                subset_score=subset_score,
                score_delta=subset_score - full_score,
                meets_tolerance=meets_tolerance,
            )
            trials.append(trial)
            artifacts.append((candidate_path, prune_result, benchmark))

        passing_index = next(
            (index for index, trial in enumerate(trials) if trial.meets_tolerance),
            None,
        )
        if passing_index is None:
            _copy_atomic(training_source, output_path)
            final_trial = OptimizationTrial(
                target_ratio=1.0,
                output_documents=training_documents,
                reduction_rate=0.0,
                full_score=trials[-1].full_score,
                subset_score=trials[-1].full_score,
                score_delta=0.0,
                meets_tolerance=True,
            )
            selected_prune: PruneResult | None = None
            selected_benchmark: BenchmarkResult | None = None
            used_full_training_fallback = True
        else:
            candidate_path, selected_prune, selected_benchmark = artifacts[passing_index]
            assert selected_benchmark is not None
            _copy_atomic(candidate_path, output_path)
            selected_prune = replace(
                selected_prune,
                output_path=str(output_path),
                manifest_path=str(manifest_path),
            )
            final_trial = trials[passing_index]
            used_full_training_fallback = False

    result = OptimizationResult(
        metric=metric,
        tolerance=tolerance,
        full_score=final_trial.full_score,
        selected_score=final_trial.subset_score,
        selected_target_ratio=final_trial.target_ratio,
        output_documents=final_trial.output_documents,
        validation_documents=baseline.validation_documents,
        reduction_rate=final_trial.reduction_rate,
        meets_tolerance=final_trial.meets_tolerance,
        used_full_training_fallback=used_full_training_fallback,
        trials=trials,
        output_path=str(output_path),
        manifest_path=str(manifest_path),
    )
    _write_optimization_manifest(
        manifest_path,
        input_path=input_path,
        result=result,
        selected_prune=selected_prune,
        selected_benchmark=selected_benchmark,
        configuration={
            "text_field": text_field,
            "label_field": label_field,
            "ratios": normalized_ratios,
            "tolerance": tolerance,
            "metric": metric,
            "validation_ratio": validation_ratio,
            "near_threshold": near_threshold,
            "minimum_per_label": minimum_per_label,
            "seed": seed,
            "dimensions": dimensions,
        },
    )
    return result


def _scores(result: BenchmarkResult, metric: str) -> tuple[float, float]:
    if metric == "accuracy":
        return result.full_accuracy, result.subset_accuracy
    return result.full_macro_f1, result.subset_macro_f1


def _write_training_partition(
    source: Path,
    destination: Path,
    *,
    text_field: str,
    label_field: str,
    validation_ratio: float,
    seed: int,
    warning_stream: StringIO,
) -> int:
    """Write valid non-holdout rows and return their count."""
    stats = LoadStats()
    iterator = iter_dataset(
        source,
        text_field=text_field,
        label_field=label_field,
        stats=stats,
        warning_stream=warning_stream,
    )
    first = next(iterator, None)
    records = iterator if first is None else chain((first,), iterator)
    selected_count = 0

    def training_rows():
        nonlocal selected_count
        for record in records:
            if is_validation_text(record.text, validation_ratio, seed):
                continue
            selected_count += 1
            yield record.row

    write_dataset_atomic(
        destination,
        training_rows(),
        fieldnames=stats.fieldnames,
    )
    return selected_count


def _copy_atomic(source: Path, destination: Path) -> None:
    handle, raw_path = tempfile.mkstemp(
        prefix=f".{destination.name}.",
        suffix=".tmp",
        dir=destination.parent,
    )
    os.close(handle)
    temporary_path = Path(raw_path)
    try:
        shutil.copyfile(source, temporary_path)
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _write_optimization_manifest(
    path: Path,
    *,
    input_path: Path,
    result: OptimizationResult,
    selected_prune: PruneResult | None,
    selected_benchmark: BenchmarkResult | None,
    configuration: dict[str, object],
) -> None:
    payload = {
        "datadiet_version": __version__,
        "kind": "optimization",
        "created_at_utc": datetime.now(UTC).isoformat(),
        "important_note": (
            "Selection used DataDiet's reference Naive Bayes benchmark. "
            "The output excludes deterministic holdout rows. Validate with "
            "the real target model before production training."
        ),
        "source": {"path": str(input_path), "sha256": file_sha256(input_path)},
        "output": {
            "path": str(result.output_path),
            "sha256": file_sha256(Path(result.output_path)),
        },
        "configuration": configuration,
        "result": asdict(result),
        "selected_prune_result": asdict(selected_prune) if selected_prune else None,
        "selected_benchmark_result": asdict(selected_benchmark)
        if selected_benchmark
        else None,
    }
    handle, raw_path = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(handle)
    temporary_path = Path(raw_path)
    try:
        temporary_path.write_text(
            json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary_path, path)
    finally:
        temporary_path.unlink(missing_ok=True)
