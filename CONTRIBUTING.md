# Contributing to DataDiet

DataDiet is intentionally growing in small, testable layers. Contributions
should preserve that approach: explain the data-selection assumption, keep the
default behavior conservative, and measure changes that remove training data.

## Development setup

```cmd
py -m venv .venv
.venv\Scripts\activate.bat
python -m pip install -e ".[dev]"
pytest
```

Before opening a pull request:

- Add tests for new behavior and edge cases.
- Keep generated datasets, virtual environments, and caches out of Git.
- Document destructive or heuristic pruning behavior clearly.
- Do not call a subset optimal without a held-out comparison.
- Run `pytest` and `python -m compileall -q datadiet main.py tests`.

Bug reports should include the command, input format and schema, expected
behavior, actual output, and a minimal non-sensitive example when possible.
