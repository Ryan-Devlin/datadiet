import csv
import json

import pytest

from datadiet.prune import allocate_label_quotas, prune_dataset


def _write_labeled_dataset(path, *, reverse: bool = False) -> None:
    rows = [
        {"text": f"positive example number {index}", "label": "yes", "id": index}
        for index in range(5)
    ] + [
        {"text": f"negative example number {index}", "label": "no", "id": index + 5}
        for index in range(5)
    ]
    rows.extend([rows[0], rows[5]])
    if reverse:
        rows.reverse()
    path.write_text(
        "".join(json.dumps(row) + "\n" for row in rows),
        encoding="utf-8",
    )


def test_quota_allocation_is_exact_and_respects_minimums() -> None:
    quotas = allocate_label_quotas(
        {"majority": 90, "minority": 10},
        20,
        minimum_per_label=3,
    )

    assert sum(quotas.values()) == 20
    assert quotas["minority"] >= 3


def test_pruning_removes_duplicates_and_preserves_label_proportions(tmp_path) -> None:
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output.jsonl"
    _write_labeled_dataset(source)

    result = prune_dataset(
        source,
        output,
        label_field="label",
        target_ratio=0.5,
        seed=11,
        in_memory_index=True,
    )

    rows = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert result.input_documents == 12
    assert result.candidate_documents == 10
    assert result.output_documents == 6
    assert result.exact_duplicates_removed == 2
    assert result.output_labels == {"no": 3, "yes": 3}
    assert len(rows) == 6
    manifest = json.loads(
        output.with_suffix(".jsonl.manifest.json").read_text(encoding="utf-8")
    )
    assert len(manifest["source"]["sha256"]) == 64
    assert len(manifest["output"]["sha256"]) == 64


def test_pruning_selection_does_not_depend_on_input_order(tmp_path) -> None:
    forward = tmp_path / "forward.jsonl"
    reverse = tmp_path / "reverse.jsonl"
    forward_output = tmp_path / "forward-output.jsonl"
    reverse_output = tmp_path / "reverse-output.jsonl"
    _write_labeled_dataset(forward)
    _write_labeled_dataset(reverse, reverse=True)

    prune_dataset(
        forward,
        forward_output,
        label_field="label",
        target_ratio=0.5,
        seed=4,
        in_memory_index=True,
    )
    prune_dataset(
        reverse,
        reverse_output,
        label_field="label",
        target_ratio=0.5,
        seed=4,
        in_memory_index=True,
    )

    forward_rows = {line for line in forward_output.read_text(encoding="utf-8").splitlines()}
    reverse_rows = {line for line in reverse_output.read_text(encoding="utf-8").splitlines()}
    assert forward_rows == reverse_rows


def test_pruning_keeps_conflicting_labels(tmp_path) -> None:
    source = tmp_path / "conflicts.jsonl"
    output = tmp_path / "output.jsonl"
    source.write_text(
        '{"text":"ambiguous","label":"yes"}\n'
        '{"text":"ambiguous","label":"no"}\n',
        encoding="utf-8",
    )

    result = prune_dataset(
        source,
        output,
        label_field="label",
        in_memory_index=True,
    )

    assert result.output_documents == 2
    assert result.conflicting_label_groups == 1


def test_pruning_refuses_to_overwrite_by_default(tmp_path) -> None:
    source = tmp_path / "source.jsonl"
    output = tmp_path / "output.jsonl"
    source.write_text('{"text":"one"}\n', encoding="utf-8")
    output.write_text("existing", encoding="utf-8")

    with pytest.raises(FileExistsError):
        prune_dataset(source, output)


def test_near_pruning_removes_punctuation_variations(tmp_path) -> None:
    source = tmp_path / "near.jsonl"
    output = tmp_path / "output.jsonl"
    source.write_text(
        '{"text":"hello world","label":"yes"}\n'
        '{"text":"Hello, world!","label":"yes"}\n',
        encoding="utf-8",
    )

    result = prune_dataset(
        source,
        output,
        label_field="label",
        near_threshold=1,
        in_memory_index=True,
    )

    assert result.near_duplicates_removed == 1
    assert result.output_documents == 1


def test_pruning_preserves_csv_columns(tmp_path) -> None:
    source = tmp_path / "source.csv"
    output = tmp_path / "output.csv"
    with source.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["body", "target", "metadata"])
        writer.writeheader()
        writer.writerow({"body": "alpha", "target": "yes", "metadata": "keep me"})
        writer.writerow({"body": "alpha", "target": "yes", "metadata": "duplicate"})

    result = prune_dataset(
        source,
        output,
        text_field="body",
        label_field="target",
        in_memory_index=True,
    )

    with output.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    assert result.output_documents == 1
    assert rows == [{"body": "alpha", "target": "yes", "metadata": "keep me"}]
