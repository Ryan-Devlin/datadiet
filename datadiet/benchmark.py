"""A lightweight reference benchmark for labeled text subsets.

This benchmark is deliberately dependency-free. It is useful for fast subset
comparisons, but it is not a substitute for evaluating the user's real target
model and production metric.
"""

from __future__ import annotations

import hashlib
import math
from array import array
from collections import Counter
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import TextIO

from datadiet.dataset import DatasetRecord, iter_dataset
from datadiet.dedupe import normalize
from datadiet.features import text_fingerprint_bytes, words
from datadiet.index import RedundancyIndex


@dataclass(frozen=True)
class ClassificationMetrics:
    accuracy: float
    macro_f1: float


@dataclass(frozen=True)
class BenchmarkResult:
    """Held-out scores for full-data and candidate-subset models."""

    full_training_documents: int
    subset_training_documents: int
    validation_documents: int
    labels: list[str]
    full_accuracy: float
    subset_accuracy: float
    accuracy_delta: float
    full_macro_f1: float
    subset_macro_f1: float
    macro_f1_delta: float


class EmptySubsetTrainingError(ValueError):
    """Raised when a candidate contributes no rows to the training split."""


class HashedNaiveBayes:
    """A compact multinomial Naive Bayes text classifier.

    Feature hashing bounds vocabulary memory while unigrams and bigrams retain
    enough signal for a useful smoke-test benchmark.
    """

    def __init__(self, dimensions: int = 1 << 16) -> None:
        if dimensions <= 0 or dimensions & (dimensions - 1):
            raise ValueError("dimensions must be a positive power of two")
        self.dimensions = dimensions
        self.document_counts: Counter[str] = Counter()
        self.token_totals: Counter[str] = Counter()
        self.feature_counts: dict[str, array[int]] = {}
        self.label_displays: dict[str, str] = {}

    @property
    def training_documents(self) -> int:
        return sum(self.document_counts.values())

    def train(self, record: DatasetRecord) -> None:
        counts = self.feature_counts.get(record.label_key)
        if counts is None:
            counts = array("I", [0]) * self.dimensions
            self.feature_counts[record.label_key] = counts

        features = _hashed_features(record.text, self.dimensions)
        for feature, count in features.items():
            counts[feature] += count
            self.token_totals[record.label_key] += count
        self.document_counts[record.label_key] += 1
        self.label_displays[record.label_key] = record.label_display

    def predict(self, text: str) -> str:
        if not self.document_counts:
            raise ValueError("cannot predict before the model has training examples")

        features = _hashed_features(text, self.dimensions)
        total_documents = self.training_documents
        class_count = len(self.document_counts)
        best: tuple[float, str] | None = None

        for label in sorted(self.document_counts):
            score = math.log(
                (self.document_counts[label] + 1) / (total_documents + class_count)
            )
            denominator = self.token_totals[label] + self.dimensions
            label_features = self.feature_counts[label]
            for feature, count in features.items():
                probability = (label_features[feature] + 1) / denominator
                score += count * math.log(probability)
            if best is None or score > best[0]:
                best = (score, label)

        assert best is not None
        return best[1]


class MetricsAccumulator:
    def __init__(self) -> None:
        self.total = 0
        self.correct = 0
        self.true_positives: Counter[str] = Counter()
        self.false_positives: Counter[str] = Counter()
        self.false_negatives: Counter[str] = Counter()

    def add(self, actual: str, predicted: str) -> None:
        self.total += 1
        if actual == predicted:
            self.correct += 1
            self.true_positives[actual] += 1
        else:
            self.false_positives[predicted] += 1
            self.false_negatives[actual] += 1

    def result(self) -> ClassificationMetrics:
        labels = set(self.true_positives) | set(self.false_positives) | set(self.false_negatives)
        f1_scores: list[float] = []
        for label in labels:
            true_positive = self.true_positives[label]
            denominator = (
                2 * true_positive
                + self.false_positives[label]
                + self.false_negatives[label]
            )
            f1_scores.append(2 * true_positive / denominator if denominator else 0.0)
        return ClassificationMetrics(
            accuracy=self.correct / self.total if self.total else 0.0,
            macro_f1=sum(f1_scores) / len(f1_scores) if f1_scores else 0.0,
        )


def benchmark_subset(
    full_path: str | Path,
    subset_path: str | Path,
    *,
    text_field: str = "text",
    label_field: str = "label",
    validation_ratio: float = 0.2,
    seed: int = 0,
    dimensions: int = 1 << 16,
    in_memory_index: bool = False,
    warning_stream: TextIO | None = None,
) -> BenchmarkResult:
    """Compare full and subset models on the same deterministic holdout."""
    if not 0 < validation_ratio < 1:
        raise ValueError("validation_ratio must be greater than 0 and less than 1")

    full_path = Path(full_path)
    subset_path = Path(subset_path)
    full_stat = full_path.stat()
    subset_stat = subset_path.stat()
    full_model = HashedNaiveBayes(dimensions)
    subset_model = HashedNaiveBayes(dimensions)

    repeated_pass_warnings = StringIO()
    for record in iter_dataset(
        full_path,
        text_field=text_field,
        label_field=label_field,
        warning_stream=warning_stream,
    ):
        if not is_validation_text(record.text, validation_ratio, seed):
            full_model.train(record)
    same_source = full_path.resolve() == subset_path.resolve()
    for record in iter_dataset(
        subset_path,
        text_field=text_field,
        label_field=label_field,
        warning_stream=repeated_pass_warnings if same_source else warning_stream,
    ):
        if not is_validation_text(record.text, validation_ratio, seed):
            subset_model.train(record)

    if full_model.training_documents == 0:
        raise ValueError("the full dataset produced no training records after splitting")
    if subset_model.training_documents == 0:
        raise EmptySubsetTrainingError(
            "the subset produced no training records after splitting"
        )

    full_metrics = MetricsAccumulator()
    subset_metrics = MetricsAccumulator()
    label_displays: dict[str, str] = {}
    validation_documents = 0
    with RedundancyIndex(in_memory=in_memory_index) as validation_seen:
        for record in iter_dataset(
            full_path,
            text_field=text_field,
            label_field=label_field,
            warning_stream=repeated_pass_warnings,
        ):
            if not is_validation_text(record.text, validation_ratio, seed):
                continue
            observation = validation_seen.observe_exact(
                text_fingerprint_bytes(record.text),
                record.label_key,
            )
            if not observation.new_example:
                continue

            validation_documents += 1
            label_displays[record.label_key] = record.label_display
            full_metrics.add(record.label_key, full_model.predict(record.text))
            subset_metrics.add(record.label_key, subset_model.predict(record.text))

    if validation_documents == 0:
        raise ValueError(
            "the deterministic split produced no validation records; "
            "use a larger dataset or a different seed"
        )

    final_full_stat = full_path.stat()
    final_subset_stat = subset_path.stat()
    if (
        full_stat.st_size != final_full_stat.st_size
        or full_stat.st_mtime_ns != final_full_stat.st_mtime_ns
        or subset_stat.st_size != final_subset_stat.st_size
        or subset_stat.st_mtime_ns != final_subset_stat.st_mtime_ns
    ):
        raise ValueError("a dataset changed while it was being benchmarked")

    full_result = full_metrics.result()
    subset_result = subset_metrics.result()
    return BenchmarkResult(
        full_training_documents=full_model.training_documents,
        subset_training_documents=subset_model.training_documents,
        validation_documents=validation_documents,
        labels=sorted(label_displays.values()),
        full_accuracy=full_result.accuracy,
        subset_accuracy=subset_result.accuracy,
        accuracy_delta=subset_result.accuracy - full_result.accuracy,
        full_macro_f1=full_result.macro_f1,
        subset_macro_f1=subset_result.macro_f1,
        macro_f1_delta=subset_result.macro_f1 - full_result.macro_f1,
    )


def is_validation_text(text: str, validation_ratio: float, seed: int) -> bool:
    """Assign normalized text to a stable train/validation partition."""
    payload = f"{seed}\0{normalize(text)}".encode("utf-8")
    value = int.from_bytes(
        hashlib.blake2b(payload, digest_size=8, person=b"datadiet-split").digest(),
        "big",
    )
    return value / (1 << 64) < validation_ratio


def _hashed_features(text: str, dimensions: int) -> Counter[int]:
    tokens = words(text)
    features = list(tokens)
    features.extend(
        f"{left}\x1f{right}"
        for left, right in zip(tokens, tokens[1:])
    )
    mask = dimensions - 1
    hashed: Counter[int] = Counter()
    for feature in features:
        value = int.from_bytes(
            hashlib.blake2b(
                feature.encode("utf-8"),
                digest_size=8,
                person=b"datadiet-feat",
            ).digest(),
            "big",
        )
        hashed[value & mask] += 1
    return hashed
