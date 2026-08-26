import json

from datadiet.benchmark import BenchmarkResult, benchmark_subset, is_validation_text
from datadiet.optimize import optimize_dataset
from tests.test_benchmark import write_clear_classification_dataset


def test_optimizer_selects_smallest_passing_trial(tmp_path) -> None:
    source = tmp_path / "classification.jsonl"
    output = tmp_path / "optimized.jsonl"
    write_clear_classification_dataset(source)

    result = optimize_dataset(
        source,
        output,
        label_field="label",
        ratios=(0.5, 1.0),
        tolerance=1.0,
        validation_ratio=0.25,
        minimum_per_label=2,
        seed=9,
        dimensions=256,
        in_memory_index=True,
    )

    assert result.selected_target_ratio == 0.5
    assert result.output_documents <= 30
    assert result.validation_documents > 0
    assert result.meets_tolerance
    assert output.exists()
    output_rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert all(
        not is_validation_text(row["text"], validation_ratio=0.25, seed=9)
        for row in output_rows
    )
    manifest_path = output.with_suffix(".jsonl.manifest.json")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["selected_prune_result"]["output_path"] == str(output)


def test_optimizer_preserves_original_when_no_candidate_passes(tmp_path, monkeypatch) -> None:
    source = tmp_path / "classification.jsonl"
    output = tmp_path / "optimized.jsonl"
    write_clear_classification_dataset(source, count=20)
    baseline = benchmark_subset(
        source,
        source,
        label_field="label",
        dimensions=256,
        in_memory_index=True,
    )

    def failing_benchmark(*args, **kwargs):
        return BenchmarkResult(
            full_training_documents=baseline.full_training_documents,
            subset_training_documents=8,
            validation_documents=baseline.validation_documents,
            labels=["no", "yes"],
            full_accuracy=1.0,
            subset_accuracy=0.0,
            accuracy_delta=-1.0,
            full_macro_f1=1.0,
            subset_macro_f1=0.0,
            macro_f1_delta=-1.0,
        )

    monkeypatch.setattr("datadiet.optimize.benchmark_subset", failing_benchmark)
    result = optimize_dataset(
        source,
        output,
        label_field="label",
        ratios=(0.5,),
        tolerance=0.0,
        dimensions=256,
        in_memory_index=True,
    )

    assert result.used_full_training_fallback
    assert result.reduction_rate == 0.0
    assert result.output_documents < 20
    assert output.read_bytes() != source.read_bytes()
