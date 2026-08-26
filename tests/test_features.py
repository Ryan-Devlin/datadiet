from datadiet.features import (
    approximate_token_count,
    hamming_distance,
    simhash,
    simhash_bands,
    stable_priority,
)


def test_approximate_token_count_handles_empty_and_short_text() -> None:
    assert approximate_token_count("") == 0
    assert approximate_token_count("hello world") >= 2


def test_simhash_is_normalization_invariant() -> None:
    left = simhash("The QUICK brown fox")
    right = simhash("  the quick\n brown   fox ")

    assert left == right
    assert hamming_distance(left, right) == 0
    assert simhash_bands(left) == simhash_bands(right)


def test_sampling_priority_is_stable_and_seeded() -> None:
    assert stable_priority("example", "yes", 7) == stable_priority("example", "yes", 7)
    assert stable_priority("example", "yes", 7) != stable_priority("example", "yes", 8)
