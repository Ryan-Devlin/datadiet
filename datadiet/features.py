"""Small, dependency-free text features used by analysis and pruning."""

from __future__ import annotations

import hashlib
import re
from collections import Counter

from datadiet.dedupe import normalize


WORD_PATTERN = re.compile(r"[^\W_]+(?:['’-][^\W_]+)*", re.UNICODE)
SIMHASH_BITS = 64
SIMHASH_BANDS = 4
BITS_PER_BAND = SIMHASH_BITS // SIMHASH_BANDS


def words(text: str) -> list[str]:
    """Extract normalized Unicode word-like tokens."""
    return WORD_PATTERN.findall(normalize(text))


def approximate_token_count(text: str) -> int:
    """Estimate model tokens without requiring a model-specific tokenizer.

    The estimate is intentionally labeled approximate. A common rough rule for
    English text is about four characters per token; word count prevents very
    short whitespace-separated text from being reported as zero.
    """
    normalized = normalize(text)
    if not normalized:
        return 0
    return max(len(words(normalized)), (len(normalized) + 3) // 4)


def text_fingerprint_bytes(text: str) -> bytes:
    """Return the compact binary SHA-256 fingerprint of normalized text."""
    return hashlib.sha256(normalize(text).encode("utf-8")).digest()


def stable_priority(text: str, label_key: str, seed: int = 0) -> bytes:
    """Return a reproducible pseudo-random ordering key for subset selection."""
    payload = f"{seed}\0{label_key}\0{normalize(text)}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16, person=b"datadiet-sample").digest()


def simhash(text: str) -> int:
    """Build a 64-bit SimHash from word unigrams and three-word shingles.

    Similar documents tend to produce hashes with a small Hamming distance.
    Unlike exact SHA-256 fingerprints, this is deliberately locality-sensitive.
    """
    tokens = words(text)
    if not tokens:
        tokens = [""]

    features = list(tokens)
    if len(tokens) >= 3:
        features.extend("\x1f".join(tokens[index : index + 3]) for index in range(len(tokens) - 2))

    weights = [0] * SIMHASH_BITS
    for feature, count in Counter(features).items():
        feature_hash = int.from_bytes(
            hashlib.blake2b(
                feature.encode("utf-8"),
                digest_size=8,
                person=b"datadiet-sim",
            ).digest(),
            "big",
        )
        for bit in range(SIMHASH_BITS):
            weights[bit] += count if feature_hash & (1 << bit) else -count

    result = 0
    for bit, weight in enumerate(weights):
        if weight >= 0:
            result |= 1 << bit
    return result


def hamming_distance(left: int, right: int) -> int:
    """Count differing bits between two SimHashes."""
    return (left ^ right).bit_count()


def simhash_bands(value: int) -> tuple[int, ...]:
    """Split a SimHash into bands used for locality-sensitive lookup."""
    mask = (1 << BITS_PER_BAND) - 1
    return tuple((value >> (band * BITS_PER_BAND)) & mask for band in range(SIMHASH_BANDS))
