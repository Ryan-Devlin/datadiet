"""Disk-backed indexes that keep redundancy analysis bounded in RAM."""

from __future__ import annotations

import os
import sqlite3
import tempfile
from dataclasses import dataclass
from pathlib import Path

from datadiet.features import hamming_distance, simhash_bands


@dataclass(frozen=True)
class ExactObservation:
    """What the index learned from one text-and-label pair."""

    new_example: bool
    label_conflict: bool
    new_conflict_group: bool


class RedundancyIndex:
    """Track exact and near-duplicate fingerprints in SQLite.

    SQLite lets DataDiet trade temporary disk space for predictable memory use.
    The database is removed automatically when analysis finishes.
    """

    def __init__(self, *, in_memory: bool = False) -> None:
        self._temporary_path: Path | None = None
        if in_memory:
            database = ":memory:"
        else:
            handle, raw_path = tempfile.mkstemp(prefix="datadiet-index-", suffix=".sqlite3")
            os.close(handle)
            self._temporary_path = Path(raw_path)
            database = raw_path

        self.connection = sqlite3.connect(database)
        self.connection.execute("PRAGMA synchronous = OFF")
        self.connection.execute("PRAGMA journal_mode = OFF")
        self.connection.executescript(
            """
            CREATE TABLE texts (
                fingerprint BLOB PRIMARY KEY,
                first_label TEXT NOT NULL,
                conflict INTEGER NOT NULL DEFAULT 0
            );
            CREATE TABLE examples (
                fingerprint BLOB NOT NULL,
                label TEXT NOT NULL,
                PRIMARY KEY (fingerprint, label)
            );
            CREATE TABLE simhashes (
                id INTEGER PRIMARY KEY,
                label TEXT NOT NULL,
                value TEXT NOT NULL,
                UNIQUE (label, value)
            );
            CREATE TABLE bands (
                label TEXT NOT NULL,
                band INTEGER NOT NULL,
                bucket INTEGER NOT NULL,
                simhash_id INTEGER NOT NULL
            );
            CREATE INDEX band_lookup ON bands (label, band, bucket);
            """
        )

    def __enter__(self) -> RedundancyIndex:
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        self.close()

    def close(self) -> None:
        self.connection.close()
        if self._temporary_path is not None:
            self._temporary_path.unlink(missing_ok=True)

    def observe_exact(self, fingerprint: bytes, label: str) -> ExactObservation:
        """Register a normalized text and label combination."""
        existing_text = self.connection.execute(
            "SELECT first_label, conflict FROM texts WHERE fingerprint = ?",
            (fingerprint,),
        ).fetchone()

        label_conflict = False
        new_conflict_group = False
        if existing_text is None:
            self.connection.execute(
                "INSERT INTO texts (fingerprint, first_label) VALUES (?, ?)",
                (fingerprint, label),
            )
        elif existing_text[0] != label:
            label_conflict = True
            new_conflict_group = not bool(existing_text[1])
            if new_conflict_group:
                self.connection.execute(
                    "UPDATE texts SET conflict = 1 WHERE fingerprint = ?",
                    (fingerprint,),
                )

        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO examples (fingerprint, label) VALUES (?, ?)",
            (fingerprint, label),
        )
        return ExactObservation(
            new_example=cursor.rowcount == 1,
            label_conflict=label_conflict,
            new_conflict_group=new_conflict_group,
        )

    def find_near(self, value: int, label: str, max_distance: int) -> int | None:
        """Return the closest indexed SimHash within ``max_distance``."""
        bands = simhash_bands(value)
        conditions = " OR ".join("(b.band = ? AND b.bucket = ?)" for _ in bands)
        parameters: list[object] = [label]
        for band_number, bucket in enumerate(bands):
            parameters.extend([band_number, bucket])

        rows = self.connection.execute(
            f"""
            SELECT DISTINCT s.value
            FROM bands AS b
            JOIN simhashes AS s ON s.id = b.simhash_id
            WHERE b.label = ? AND ({conditions})
            """,
            parameters,
        )
        closest: tuple[int, int] | None = None
        for row in rows:
            candidate = int(row[0], 16)
            distance = hamming_distance(value, candidate)
            if distance <= max_distance and (closest is None or distance < closest[0]):
                closest = (distance, candidate)
        return closest[1] if closest is not None else None

    def add_simhash(self, value: int, label: str) -> None:
        """Index an accepted representative for future near-duplicate lookup."""
        encoded = f"{value:016x}"
        cursor = self.connection.execute(
            "INSERT OR IGNORE INTO simhashes (label, value) VALUES (?, ?)",
            (label, encoded),
        )
        if cursor.rowcount != 1:
            return

        simhash_id = cursor.lastrowid
        self.connection.executemany(
            "INSERT INTO bands (label, band, bucket, simhash_id) VALUES (?, ?, ?, ?)",
            [
                (label, band_number, bucket, simhash_id)
                for band_number, bucket in enumerate(simhash_bands(value))
            ],
        )
