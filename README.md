# DataDiet

DataDiet analyzes redundant text and builds smaller, reproducible candidate
training datasets. Its research goal is straightforward:

> How much training data can we remove while preserving model performance?

DataDiet does **not** claim that one subset is universally optimal. An optimal
subset depends on the task, target model, evaluation metric, acceptable loss,
and coverage requirements. The experimental optimizer therefore uses a precise
working definition: choose the smallest tested candidate whose held-out score
is within a requested tolerance of the full-data score.

## What works today

- Streaming JSONL and CSV input
- Configurable text and class-label fields
- Case/whitespace normalization and SHA-256 exact deduplication
- Label-conflict detection: identical text labeled both YES and NO is retained
- Optional word-shingle SimHash near-duplicate detection
- Deterministic label-aware subset selection
- Exact target quotas with a configurable minimum per label
- Atomic output files and source-hashed JSON manifests
- A dependency-free held-out text-classification reference benchmark
- An experimental search across candidate dataset sizes
- Temporary SQLite indexes by default, keeping source text out of RAM

DataDiet currently operates on text records in `.jsonl` and `.csv` files. It
does not yet support images, audio, Parquet, semantic embeddings, data-quality
models, or arbitrary model training.

## Installation

DataDiet requires Python 3.11 or newer. On Windows:

```cmd
git clone https://github.com/Ryan-Devlin/datadiet.git
cd datadiet
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -e ".[dev]"
```

The editable install provides the `datadiet` command. There are no runtime
third-party dependencies; the optional `dev` dependency installs pytest.

## Input format

JSONL contains one object per line:

```json
{"text":"The result was excellent.","label":"yes","id":1}
{"text":"The result was terrible.","label":"no","id":2}
```

CSV uses equivalent columns:

```csv
text,label,id
The result was excellent.,yes,1
The result was terrible.,no,2
```

Use `--text-field` and `--label-field` when your names differ. Other fields are
preserved in pruned output. Blank rows are ignored; malformed rows produce
warnings and are skipped.

## Analyze

The original v0.2 command still works:

```cmd
python main.py data\sample.jsonl
```

The package command supports labels and conservative near-duplicate analysis:

```cmd
python -m datadiet analyze data\sample_labeled.jsonl --label-field label --near-threshold 3
```

Example exact-analysis output:

```text
DataDiet Analysis
--------------------------------
File: data\sample.jsonl

Documents:          5
Unique examples:    3
Exact duplicates:   2
Near duplicates:    0
Redundancy rate:    40.0%
Approx. tokens:     56
Characters:         215
```

Approximate tokens are a model-independent estimate, not an exact tokenizer
count. Exact counts require selecting the tokenizer used by the target model.

## Prune safely

Remove exact same-label duplicates and write a manifest:

```cmd
datadiet prune data\sample_labeled.jsonl data\pruned.jsonl --label-field label
```

Request at most 50% of the valid input while retaining at least two examples
per label:

```cmd
datadiet prune data\sample_labeled.jsonl data\pruned.jsonl --label-field label --target-ratio 0.5 --minimum-per-label 2
```

The per-label minimum is a safety constraint and can make the final output
larger than the requested ratio when classes are very small or numerous.

Near-duplicate pruning is opt-in because it is heuristic:

```cmd
datadiet prune input.jsonl output.jsonl --label-field label --near-threshold 3
```

The threshold is a Hamming distance from 1 through 3; smaller is more
conservative. Exact duplicates are removed only within the same label. If the
same normalized text has conflicting labels, one example for each label is
kept and the conflict is reported for human review.

With near-duplicate filtering disabled, selection uses stable hash priorities,
so the same records, seed, and settings produce the same subset even when input
order changes. SimHash filtering keeps the first representative it encounters,
so sort the source deterministically when using `--near-threshold`. `--force`
is required to replace an existing output or manifest.

## Benchmark a candidate

For labeled text classification, compare the full and pruned datasets on the
same deterministic holdout:

```cmd
datadiet benchmark data\sample_labeled.jsonl data\pruned.jsonl --label-field label --validation-ratio 0.25
```

The reference model is multinomial Naive Bayes with hashed word unigrams and
bigrams. It is fast, dependency-free, and useful for catching obviously harmful
pruning. It is not evidence that a transformer, vision model, or production
system will behave the same way.

Text fingerprints determine the train/validation split. Normalized duplicates
therefore cannot leak across both sides, and repeated validation examples are
scored once.

## Experimental optimization

Search several candidate sizes and select the smallest one within one percentage
point of the full-data macro-F1 score:

```cmd
datadiet optimize data\sample_labeled.jsonl data\optimized.jsonl --label-field label --ratios 0.1,0.25,0.5,0.75,1.0 --metric macro_f1 --tolerance 0.01
```

If no tested candidate passes, DataDiet preserves the complete training
partition rather than pretending a damaging subset is acceptable. The selected
training output never contains rows assigned to the deterministic holdout; those
remain in the original source for honest evaluation. The output manifest records
the source and output SHA-256 hashes, split configuration, every trial, pruning
statistics, and benchmark evidence.

Optimization ratios apply to the non-holdout training partition, not to rows
reserved for evaluation. The reported validation count is deduplicated by
normalized text and label.

Always run the final candidate through the real target model and real evaluation
suite before spending a training budget.

## Will it handle massive datasets?

`analyze` and `prune` stream source rows and use temporary SQLite indexes. Their
RAM usage is bounded by buffers and small counters instead of the full text
corpus. They require temporary disk space proportional to the number of unique
fingerprints; pruning below 100% also stores candidate rows temporarily for an
exact stratified selection.

The experimental `benchmark` and `optimize` paths are not yet distributed
systems. Feature memory is bounded by `number of labels x hashing dimensions`,
but optimization deliberately performs repeated scans and model fits. Start
with a representative sample, measure throughput and temporary-disk use, and
use `prune` directly for very large files.

Current complexity is approximately:

- Exact analysis/pruning: O(total input text) time
- Index storage: O(unique normalized text-label pairs)
- SimHash lookup: near O(records) under normal bucket distributions
- Optimization: O(candidate ratios x repeated scan/training cost)

## How selection relates to easy YES/NO examples

Repeated, obvious YES and NO examples often have diminishing marginal value.
DataDiet first collapses exact repetition, can remove very similar examples,
then applies deterministic per-label quotas. It deliberately keeps minimum
coverage for every class and preserves contradictions for review.

This is only a foundation. Truly selecting informative decision-boundary,
rare-subgroup, or high-influence examples requires feedback from the target
model. Hard examples may be valuable boundary cases--or mislabeled noise--so
difficulty alone is not a safe deletion rule.

## Development

Run the complete suite:

```cmd
pytest
python -m compileall -q datadiet main.py tests
```

Run a disposable 100,000-row disk-index smoke test:

```cmd
python scripts\scale_smoke.py --rows 100000 --unique 50000 --prune-ratio 0.5
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for contribution guidance and
[CHANGELOG.md](CHANGELOG.md) for release history. DataDiet is available under
the MIT License.

## Roadmap

- v0.1 Exact duplicate detection
- v0.2 CLI and package structure
- v0.3 Streaming analysis, reproducible pruning, and reference evaluation
- v0.4 Model-specific token counting and quality heuristics
- v0.5 Stronger near-duplicate calibration and review tooling
- v0.6 MinHash/LSH and partitioned processing at larger scale
- v0.7 Semantic redundancy with pluggable embeddings
- v0.8 Target-model data valuation and iterative pruning
- v1.0 Reproducible training/evaluation benchmark suite
