# Contributing

Thanks for your interest in improving this project. This is a research pipeline
first and foremost, so contributions that improve correctness, clarity, or
reusability are especially welcome.

## Getting started

1. Fork the repository and clone your fork.
2. Create a virtual environment and install the dependencies:
   ```bash
   pip install -r requirements-dev.txt
   ```
3. Create a feature branch: `git checkout -b feature/short-description`.

## Development workflow

- **Style**: code is formatted and linted with [ruff](https://docs.astral.sh/ruff/)
  (`ruff check .`). Follow PEP 8 and prefer explicit, descriptive names over
  abbreviations.
- **Tests**: add or update tests under `tests/` for any reusable function you
  touch, then run `pytest`.
- **Docstrings**: public functions and classes should have a docstring
  describing purpose, parameters, and return value (NumPy style, matching the
  rest of the codebase).
- **Config over hardcoding**: new paths, thresholds, or parameters should go
  into `configs/default.yaml` rather than being hardcoded in source files.
- **Scientific behavior**: this pipeline mirrors published methodology. If a
  change alters algorithmic behavior or outputs (not just code structure),
  call that out explicitly in your pull request description.

## Submitting changes

1. Make sure `pytest` and `ruff check .` both pass locally.
2. Open a pull request against `main` describing the motivation and the
   change. Reference any related issues.
3. One maintainer approval is required before merging.

## Reporting bugs / requesting features

Please use the issue templates under `.github/ISSUE_TEMPLATE/`.
