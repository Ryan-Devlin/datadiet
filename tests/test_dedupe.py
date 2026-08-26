from datadiet.dedupe import analyze_duplicates, find_duplicates, normalize


def test_normalize_lowercases_text() -> None:
    assert normalize("Hello WORLD") == "hello world"


def test_normalize_collapses_whitespace() -> None:
    assert normalize("  one\n\ttwo   three  ") == "one two three"


def test_identical_text_is_detected() -> None:
    assert find_duplicates(["same text", "same text"]) == ["same text"]


def test_case_variations_are_duplicates() -> None:
    result = analyze_duplicates(["DataDiet", "DATADIET"])

    assert result.duplicates == 1
    assert result.unique == 1
    assert result.duplicate_rate == 0.5


def test_whitespace_variations_are_duplicates() -> None:
    result = analyze_duplicates(["training data", " training   data\n"])

    assert result.duplicates == 1


def test_unique_documents_have_no_duplicates() -> None:
    result = analyze_duplicates(["first", "second", "third"])

    assert result.total == 3
    assert result.unique == 3
    assert result.duplicates == 0
    assert result.duplicate_rate == 0.0


def test_analysis_handles_an_empty_collection() -> None:
    result = analyze_duplicates([])

    assert result.total == 0
    assert result.unique == 0
    assert result.duplicates == 0
    assert result.duplicate_rate == 0.0
