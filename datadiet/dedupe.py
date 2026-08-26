import hashlib
from dataclasses import dataclass


@dataclass(frozen=True)
class DedupeResult:
    """Summary statistics from exact duplicate analysis."""

    total: int
    unique: int
    duplicates: int
    duplicate_rate: float


def normalize(text: str) -> str:
    """Lowercase text and collapse all runs of whitespace."""
    return " ".join(text.lower().split())


def fingerprint(text: str) -> str:
    """Return a stable SHA-256 fingerprint for normalized text."""
    normalized = normalize(text)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def find_duplicates(documents: list[str]) -> list[str]:
    """Return every document after its first normalized occurrence."""
    seen: set[str] = set()
    duplicates: list[str] = []

    for document in documents:
        document_hash = fingerprint(document)

        # Set membership is approximately O(1), avoiding a comparison with
        # every previously seen document as the dataset grows.
        if document_hash in seen:
            duplicates.append(document)
        else:
            seen.add(document_hash)

    return duplicates


def analyze_duplicates(documents: list[str]) -> DedupeResult:
    """Calculate exact duplicate statistics for a collection of documents."""
    duplicate_count = len(find_duplicates(documents))
    total = len(documents)

    return DedupeResult(
        total=total,
        unique=total - duplicate_count,
        duplicates=duplicate_count,
        duplicate_rate=duplicate_count / total if total else 0.0,
    )
