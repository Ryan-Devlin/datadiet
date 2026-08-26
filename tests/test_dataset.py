import csv
from io import StringIO

import pytest

from datadiet.dataset import LoadStats, canonical_label, iter_dataset, supported_format


def test_jsonl_reader_validates_labels(tmp_path) -> None:
    dataset = tmp_path / "labeled.jsonl"
    dataset.write_text(
        '{"text":"first","label":"yes"}\n'
        '{"text":"second"}\n'
        '{"text":"third","label":["invalid"]}\n',
        encoding="utf-8",
    )
    stats = LoadStats()
    warnings = StringIO()

    records = list(
        iter_dataset(
            dataset,
            label_field="label",
            stats=stats,
            warning_stream=warnings,
        )
    )

    assert [record.text for record in records] == ["first"]
    assert records[0].label_display == "yes"
    assert stats.valid_records == 1
    assert stats.invalid_rows == 2
    assert 'valid "label" label' in warnings.getvalue()


def test_csv_reader_uses_header_and_streams_records(tmp_path) -> None:
    dataset = tmp_path / "labeled.csv"
    with dataset.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["body", "target", "metadata"])
        writer.writeheader()
        writer.writerow({"body": "alpha", "target": "yes", "metadata": "one"})
        writer.writerow({"body": "beta", "target": "no", "metadata": "two"})

    stats = LoadStats()
    records = list(
        iter_dataset(dataset, text_field="body", label_field="target", stats=stats)
    )

    assert [record.text for record in records] == ["alpha", "beta"]
    assert [record.label_display for record in records] == ["yes", "no"]
    assert stats.fieldnames == ["body", "target", "metadata"]


def test_csv_reader_rejects_a_missing_text_column(tmp_path) -> None:
    dataset = tmp_path / "bad.csv"
    dataset.write_text("other,label\nvalue,yes\n", encoding="utf-8")

    with pytest.raises(ValueError, match="does not contain text field"):
        list(iter_dataset(dataset, text_field="text", label_field="label"))


def test_canonical_labels_keep_json_types_distinct() -> None:
    assert canonical_label(1) != canonical_label("1")
    assert canonical_label(None) is None


def test_supported_format_rejects_unknown_extensions() -> None:
    with pytest.raises(ValueError, match="unsupported dataset format"):
        supported_format("dataset.parquet")
