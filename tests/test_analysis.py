from datadiet.analysis import analyze_dataset


def test_analysis_counts_duplicates_labels_and_conflicts(tmp_path) -> None:
    dataset = tmp_path / "labeled.jsonl"
    dataset.write_text(
        '{"text":"alpha","label":"yes"}\n'
        '{"text":" ALPHA ","label":"yes"}\n'
        '{"text":"alpha","label":"no"}\n'
        '{"text":"beta","label":"yes"}\n'
        '{"text":"gamma","label":"no"}\n',
        encoding="utf-8",
    )

    result = analyze_dataset(dataset, label_field="label", in_memory_index=True)

    assert result.documents == 5
    assert result.unique_examples == 4
    assert result.exact_duplicates == 1
    assert result.conflicting_label_groups == 1
    assert result.conflicting_label_rows == 1
    assert result.labels == {"no": 2, "yes": 3}


def test_disk_backed_analysis_handles_thousands_of_rows(tmp_path) -> None:
    dataset = tmp_path / "larger.jsonl"
    dataset.write_text(
        "".join(
            f'{{"text":"document {index % 2500}","label":"group"}}\n'
            for index in range(5000)
        ),
        encoding="utf-8",
    )

    result = analyze_dataset(dataset, label_field="label")

    assert result.documents == 5000
    assert result.unique_examples == 2500
    assert result.exact_duplicates == 2500
