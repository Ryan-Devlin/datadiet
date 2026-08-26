import json
import sys
from pathlib import Path
from typing import TextIO


def load_jsonl(path: str | Path, warning_stream: TextIO | None = None) -> list[str]:
    """Load valid text documents from a JSON Lines file.

    Blank lines are ignored. Invalid rows produce a warning and are skipped so
    one bad record does not prevent the rest of a large dataset from loading.
    File errors, such as a missing path, are left for the caller to handle.
    """
    documents: list[str] = []
    if warning_stream is None:
        warning_stream = sys.stderr

    with open(path, "r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as error:
                print(
                    f"Warning: line {line_number} contains malformed JSON "
                    f"({error.msg}).",
                    file=warning_stream,
                )
                continue

            if not isinstance(row, dict) or not isinstance(row.get("text"), str):
                print(
                    f'Warning: line {line_number} does not contain a valid "text" field.',
                    file=warning_stream,
                )
                continue

            documents.append(row["text"])

    return documents
