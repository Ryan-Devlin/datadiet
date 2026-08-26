# Changelog

## 0.3.0 - 2026-08-26

- Stream JSONL and CSV records with configurable text and label fields.
- Use temporary SQLite indexes for bounded-memory exact and near-duplicate lookup.
- Detect label conflicts instead of silently deleting contradictory examples.
- Add deterministic, label-aware pruning with exact output quotas.
- Add optional SimHash near-duplicate filtering.
- Write atomic outputs and source-hashed reproducibility manifests.
- Add a dependency-free held-out text-classification benchmark.
- Add an experimental subset-size optimizer with safe full-training fallback.
- Keep deterministic holdout rows out of optimizer training outputs.
- Add installable packaging and the `datadiet` console command.

## 0.2.0 - 2026-08-26

- Add an argparse command-line interface.
- Add defensive JSONL loading and structured duplicate statistics.
- Add exact normalized duplicate reporting and unit tests.

## 0.1.0 - 2026-08-26

- Add the initial JSONL loader and SHA-256 exact duplicate detector.
