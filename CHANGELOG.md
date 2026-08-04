# Changelog

All notable changes to this project are documented in this file.
The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

## [Unreleased]

### Changed

- Restructured the pipeline from numbered, standalone scripts into an
  importable `src` package organized by pipeline stage (`preprocessing`,
  `partitioning`, `feature_selection`, `modeling`, `inference`,
  `postprocessing`, `evaluation`) with a shared `utils` module.
- Moved hardcoded paths, thresholds, and parameters into `configs/default.yaml`.
- Replaced ad hoc `print` statements with structured `logging` output.
- Added type hints and NumPy-style docstrings across all public functions.
- Removed dead/commented-out code and unused variables.
- Renamed `src/modeling/train_model.py` to `train_zone_model.py` and
  `src/feature_selection/columns.py` to `feature_columns.py` for clarity.
- Scoped warning suppression in `src/inference/predict_grids.py` to the
  script entry point instead of module import time.
- Added a `pytest` suite covering the pipeline's pure/reusable functions.
- Added `ruff`-based linting and a CI workflow for linting and tests.

### Added

- `configs/default.yaml` for pipeline configuration.
- Project governance files: `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`,
  `SECURITY.md`, issue templates, and a pull request template.
- `pyproject.toml` with project metadata and tool configuration.
- `REFACTORING_REPORT.md` documenting the full refactor in detail.

## [0.1.0] - Initial pipeline

- Initial release: raster preprocessing, grid partitioning, feature selection,
  model training/tuning, prediction, mosaicking, and a spatial diagnostics
  (Local Moran's I) stage.
