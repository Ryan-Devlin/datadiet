from io import StringIO

from datadiet.loader import load_jsonl


def test_loader_reads_text_and_ignores_blank_lines(tmp_path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"text": "first"}\n\n   \n{"text": "second"}\n',
        encoding="utf-8",
    )

    assert load_jsonl(dataset) == ["first", "second"]


def test_loader_warns_and_skips_invalid_rows(tmp_path) -> None:
    dataset = tmp_path / "dataset.jsonl"
    dataset.write_text(
        '{"text": "valid"}\n'
        "not json\n"
        '{"other": "missing text"}\n'
        '{"text": 42}\n'
        '["not", "an", "object"]\n',
        encoding="utf-8",
    )
    warnings = StringIO()

    documents = load_jsonl(dataset, warning_stream=warnings)

    assert documents == ["valid"]
    warning_output = warnings.getvalue()
    assert "line 2 contains malformed JSON" in warning_output
    assert 'line 3 does not contain a valid "text" field' in warning_output
    assert 'line 4 does not contain a valid "text" field' in warning_output
    assert 'line 5 does not contain a valid "text" field' in warning_output
