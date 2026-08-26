import json

from datadiet.benchmark import benchmark_subset, is_validation_text


def write_clear_classification_dataset(path, count: int = 60) -> None:
    rows = []
    for index in range(count // 2):
        rows.append(
            {"text": f"excellent wonderful positive success example {index}", "label": "yes"}
        )
        rows.append(
            {"text": f"awful terrible negative failure example {index}", "label": "no"}
        )
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_validation_split_is_normalization_stable() -> None:
    assert is_validation_text("Same TEXT", 0.2, 3) == is_validation_text(
        " same   text ", 0.2, 3
    )


def test_benchmark_scores_identical_full_and_subset_files(tmp_path) -> None:
    dataset = tmp_path / "classification.jsonl"
    write_clear_classification_dataset(dataset)

    result = benchmark_subset(
        dataset,
        dataset,
        label_field="label",
        validation_ratio=0.25,
        seed=9,
        dimensions=256,
        in_memory_index=True,
    )

    assert result.validation_documents > 0
    assert result.full_training_documents == result.subset_training_documents
    assert result.full_accuracy == result.subset_accuracy
    assert result.full_macro_f1 == result.subset_macro_f1
