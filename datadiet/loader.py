from pathlib import Path
from typing import TextIO

from datadiet.dataset import iter_dataset


def load_jsonl(path: str | Path, warning_stream: TextIO | None = None) -> list[str]:
    """Load valid text documents from a JSON Lines file.

    Blank lines are ignored. Invalid rows produce a warning and are skipped so
    one bad record does not prevent the rest of a large dataset from loading.
    File errors, such as a missing path, are left for the caller to handle.
    """
    if Path(path).suffix.lower() != ".jsonl":
        raise ValueError("load_jsonl requires a .jsonl file")
    return [
        record.text
        for record in iter_dataset(path, warning_stream=warning_stream)
    ]
