# DataDiet

DataDiet analyzes training datasets to identify redundant and low-value data
before model training. The project currently focuses on exact duplicates and
will grow gradually into a broader dataset analysis and pruning tool.

## Current capabilities

- JSONL loading with useful warnings for invalid rows
- Text normalization for case and whitespace
- Exact duplicate detection using SHA-256 fingerprints
- Duplicate-rate reporting from the command line

Each non-blank line in the input file should be a JSON object with a string
`text` field:

```json
{"text": "OpenAI builds artificial intelligence models."}
```

## Setup

On Windows, create and activate a virtual environment, then install the test
dependency:

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -r requirements.txt
```

## Example

Analyze the included sample dataset:

```cmd
python main.py data\sample.jsonl
```

Output:

```text
DataDiet Analysis
--------------------------------
File: data\sample.jsonl

Documents:       5
Unique:          3
Duplicates:      2
Duplicate rate:  40.0%
```

Invalid JSON and rows without a string `text` value are skipped with a warning.
Run the tests with:

```cmd
pytest
```

## Roadmap

- v0.1 Exact duplicate detection
- v0.2 CLI + package structure
- v0.3 Token counting
- v0.4 Quality heuristics
- v0.5 Near-duplicate detection
- v0.6 MinHash + LSH
- v0.7 Semantic redundancy with embeddings
- v0.8 Dataset pruning
- v1.0 Training/evaluation benchmark

The long-term research question is: how much training data can we remove while
preserving model performance?
