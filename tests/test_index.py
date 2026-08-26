from datadiet.features import simhash, text_fingerprint_bytes
from datadiet.index import RedundancyIndex


def test_exact_index_distinguishes_duplicates_and_label_conflicts() -> None:
    fingerprint = text_fingerprint_bytes("same text")
    with RedundancyIndex(in_memory=True) as index:
        first = index.observe_exact(fingerprint, "yes")
        duplicate = index.observe_exact(fingerprint, "yes")
        conflict = index.observe_exact(fingerprint, "no")

    assert first.new_example
    assert not duplicate.new_example
    assert not duplicate.label_conflict
    assert conflict.new_example
    assert conflict.label_conflict
    assert conflict.new_conflict_group


def test_simhash_index_finds_an_indexed_neighbor() -> None:
    value = simhash("the quick brown fox jumps over the dog")
    with RedundancyIndex(in_memory=True) as index:
        index.add_simhash(value, "yes")

        assert index.find_near(value, "yes", 1) == value
        assert index.find_near(value, "no", 1) is None
