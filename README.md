# Geospatial Susceptibility Mapping Pipeline

A reusable, configuration-driven pipeline for building environmental
susceptibility maps (flood, landslide, wildfire, or any other binary
hazard/outcome) from raster factor data and labeled point observations —
covering raster preprocessing, spatial partitioning for train/test design,
feature selection, model training and tuning, prediction, raster
mosaicking, and spatial diagnostics.

This document is meant to be complete enough that someone who has never seen
the project can understand what it does, how its pieces fit together, and
how to reproduce a full run end to end.

---

## Table of Contents

1. [Project Overview](#1-project-overview)
2. [Repository Structure](#2-repository-structure)
3. [Execution Order](#3-execution-order)
4. [File-by-File Explanation](#4-file-by-file-explanation)
5. [Pipeline Diagram](#5-pipeline-diagram)
6. [Configuration Guide](#6-configuration-guide)
7. [Output Description](#7-output-description)
8. [Installation](#8-installation)
9. [Customization](#9-customization)
10. [Citation](#10-citation)
11. [License](#11-license)

---

## 1. Project Overview

Susceptibility mapping is the task of predicting, for every location in a
study area, how likely it is to experience some binary outcome — a flood, a
landslide, a wildfire, or any other hazard — based on a set of explanatory
raster "factors" (slope, elevation, rainfall, soil type, land cover, and so
on) and a set of known, labeled observation points (places known to have or
not have experienced the event).

The typical workflow looks like this:

1. **Clean the raster factor data.** Raw factor rasters usually have missing
   or invalid pixels that need to be identified and filled before they can
   be used.
2. **Design a train/test split spatially**, not just randomly — because
   nearby points tend to be correlated, a good evaluation needs geographic
   separation between training and testing areas. This pipeline does that
   by selecting balanced clusters of grid cells.
3. **Select which factors actually matter.** Not every candidate factor is
   useful or independent; this pipeline filters out redundant
   (highly correlated / high multicollinearity) and low-importance factors.
4. **Train and tune a classifier** on the selected training area and factors, and evaluate it on the held-out
   area.
5. **Apply the trained model** across the full study area, grid cell by grid
   cell, and turn the point-level predictions into prediction rasters.
6. **Mosaic** the per-grid rasters into a single, seamless susceptibility
   map.
7. **Run spatial diagnostics** (this pipeline includes Local Moran's I) on
   any factor or output raster, to check whether it shows meaningful
   spatial clustering rather than noise.

This repository implements that workflow as a small, testable Python
package rather than a folder of one-off scripts. Every stage is driven by a
single YAML configuration file (`configs/default.yaml`), so applying the
pipeline to a new study area, a new hazard, or a new set of factors does not
require editing any source code.

**What this repository is not:** a fully automated, one-command batch
pipeline. Several stages are intentionally interactive (they prompt for a
grid selection, a model path, or an output folder name) because, in
practice, a person makes study-area-specific decisions at several points in
this kind of workflow — which grids to train on, which factors to keep,
which model to deploy. The engineering goal here is to make each of those
decisions the *only* manual step, with everything else (paths, thresholds,
naming) handled consistently through configuration.

---

## 2. Repository Structure

```
.
├── .github/                  # CI workflows and issue/PR templates
├── configs/                  # Pipeline configuration (paths, thresholds, parameters)
├── docs/                     # Reference material (not published — see .gitignore)
├── shapefiles/                # Example/local vector data (not published — see .gitignore)
├── src/                       # All reusable, importable source code
│   ├── preprocessing/
│   ├── partitioning/
│   ├── feature_selection/
│   ├── modeling/
│   ├── inference/
│   ├── postprocessing/
│   ├── evaluation/
│   └── utils/
├── tests/                     # pytest suite for the pipeline's pure/reusable functions
├── README.md
├── REFACTORING_REPORT.md
├── CHANGELOG.md
├── CONTRIBUTING.md, CODE_OF_CONDUCT.md, SECURITY.md
├── LICENSE
├── requirements.txt, requirements-dev.txt
└── pyproject.toml
```

Below is why each folder exists, what belongs inside it, and which scripts
live there.

### `configs/`

**Why it exists:** to keep every path, threshold, and parameter that used to
be hardcoded inside scripts in one place, so the pipeline can be pointed at
a new study area or dataset without editing source code.

**What goes inside:** YAML configuration files. `default.yaml` ships with
the repository; copy it (e.g. to `configs/local.yaml`) for your own data and
pass `--config configs/local.yaml` to any stage.

**Scripts:** none — this folder holds data, not code.

### `docs/`

**Why it exists:** a place for reference material (papers, design notes)
that's useful to keep around locally but shouldn't be published as part of
the code (large binary files, or material with its own licensing/copyright).

**What goes inside:** PDFs, design notes. Everything here except `.md` files
is gitignored by default.

**Scripts:** none.

### `shapefiles/`

**Why it exists:** a convenient local landing spot for vector data
(boundaries, zones, grids, points) used while developing or testing the
pipeline against real data.

**What goes inside:** `.shp`/`.dbf`/`.shx`/`.prj`/`.gpkg` file sets. This
folder is entirely gitignored — geospatial data is usually too large for
version control and often has its own data-sharing restrictions, so it's
expected to be supplied locally per the [Data layout](#data-layout) below.

**Scripts:** none.

### `src/`

**Why it exists:** contains every piece of reusable source code, organized
as an importable Python package (`src/__init__.py`) rather than standalone
scripts, so functions can be tested, reused, and composed.

Each subfolder below corresponds to one stage of the pipeline in
[Section 1](#1-project-overview) and is a Python subpackage
(`__init__.py` + one or more modules).

#### `src/preprocessing/`

Scripts responsible for cleaning and preparing raw raster factor data:
diagnosing missing pixels, converting NoData to NaN, and filling gaps.

#### `src/partitioning/`

Scripts responsible for spatial train/test experiment design: selecting
balanced clusters of grid cells so that model evaluation reflects
generalization to unseen areas, not just unseen points.

#### `src/feature_selection/`

Scripts and shared helpers for narrowing a candidate factor set down to the
ones worth modeling with: correlation filtering, multicollinearity (VIF)
filtering, and importance-based ranking/grouping.

#### `src/modeling/`

Training pipelines for the machine learning model: automatic factor
detection, the training/tuning workflow itself, and the evaluation metrics
used throughout the rest of the pipeline.

#### `src/inference/`

Prediction and map generation: applying a trained model to every grid cell
in a study area and turning point-level predictions into a raster.

#### `src/postprocessing/`

Mosaicking: combining many per-grid or per-experiment prediction rasters
into a single seamless output raster.

#### `src/evaluation/`

Spatial diagnostics for factor or output rasters — currently, permutation-based
Local Moran's I for spatial autocorrelation. This is a standalone
diagnostic tool, not a step that feeds back into the training pipeline.

#### `src/utils/`

Shared, cross-cutting helpers used by every other stage: configuration
loading, logging setup, and small GeoPandas compatibility shims. Nothing
domain-specific lives here.

### `tests/`

**Why it exists:** verifies the pipeline's pure, reusable functions (scoring
logic, column filtering, VIF computation, metric evaluation, etc.) behave
correctly, without requiring real geospatial data or network access — so
tests run in seconds, locally or in CI.

**What goes inside:** one `test_*.py` file per module under test, plus a
`conftest.py` that puts the repository root on `sys.path`.

### `.github/`

**Why it exists:** GitHub-specific automation and contribution
scaffolding — continuous integration and structured issue/PR templates.

**What goes inside:** `workflows/lint.yml` (ruff), `workflows/tests.yml`
(pytest), `ISSUE_TEMPLATE/`, and `PULL_REQUEST_TEMPLATE.md`.

### Root-level files

`README.md` (this file), `REFACTORING_REPORT.md` (engineering-history
record of the refactor), `CHANGELOG.md`, `CONTRIBUTING.md`,
`CODE_OF_CONDUCT.md`, `SECURITY.md`, `LICENSE` (MIT),
`requirements.txt` / `requirements-dev.txt` (runtime vs. dev+CI
dependencies), and `pyproject.toml` (project metadata, `ruff` and `pytest`
configuration).

---

## 3. Execution Order

This section is a step-by-step walkthrough of a full pipeline run, in the
order the stages are normally executed. All commands are run **from the
repository root**, as Python modules (`python -m ...`), so their
`src`-relative imports resolve correctly.

Every command below accepts an optional `--config path/to/your.yaml` to
point at your own configuration instead of `configs/default.yaml`.

### Prerequisite: bring your own raw data

This pipeline does not ship with, download, or generate raw geospatial
data. Before Step 1 you need, at minimum:

- Raw factor rasters (`.tif`) for your study area, with a declared NoData
  value.
- A study-area boundary shapefile.
- **A labeled point inventory** (a shapefile of points, each with a binary
  `label` column and one column per factor, already sampled from your
  prepared rasters). Producing this file — sampling raster values onto
  points — is outside the scope of the modules in this repository; see the
  note in [Section 5](#5-pipeline-diagram) about this gap.
- A grid-cell shapefile covering your study area (with an `id` column),
  used to spatially partition points into training/testing groups.
- One or more zone boundary shapefiles, if you want to run partitioning /
  feature selection per zone.

### Step 1 — Convert raster NoData to NaN

```bash
python -m src.preprocessing.nodata_to_nan --config configs/local.yaml
```

- **Purpose:** replace each raster's declared NoData sentinel value with
  floating-point NaN, so downstream gap-filling can detect missing pixels
  reliably regardless of what sentinel value the source data used.
- **Input:** raw `.tif` rasters under `preprocessing.raw_factor_root`,
  organized into the `ToBeNormalized` / `NotToBeNormalized` subfolders.
- **Output:** converted rasters mirrored under
  `preprocessing.improved_factor_root`.

### Step 2 — Fill missing raster pixels

```bash
python -m src.preprocessing.gap_filling <raster_path> --config configs/local.yaml
```

- **Purpose:** fill NaN/NoData pixels within the study-area boundary using
  nearest-neighbor interpolation, with a raster-order forward/backward fill
  as a fallback for any pixels nearest-neighbor interpolation can't reach.
- **Input:** one converted raster (from Step 1) and the boundary shapefile
  at `preprocessing.boundary_shapefile`.
- **Output:** one filled raster, written under
  `preprocessing.nan_filled_factor_root` by default (or `--output` to
  choose the path explicitly).

### Step 2b (optional, diagnostic) — Check for remaining missing pixels

```bash
python -m src.preprocessing.nodata_diagnostics <raster_path> <boundary_shapefile>
```

- **Purpose:** sanity-check that a raster has no missing pixels left inside
  the study-area boundary. Useful after Step 2, or on any raster at any
  point.
- **Input:** any raster and a boundary shapefile.
- **Output:** none written to disk — a pixel-count report to the log.

### Step 3 — Select balanced grid clusters for train/test design

```bash
python -m src.partitioning.select_grid_clusters --config configs/local.yaml
```

You will be prompted for: the zone shapefile name, how many clusters to
select, how many grid cells per cluster (`1` for non-contiguous single
cells, more for contiguous groups), and an experiment name.

- **Purpose:** choose which grid cells will supply training data, balancing
  positive/negative label counts and point volume, so the held-out area is
  a fair generalization test rather than a random split.
- **Input:** the grid-cell shapefile, the labeled point inventory, and a
  zone boundary shapefile (all from `configs/local.yaml`).
- **Output:** a shapefile of the selected grid cells, saved under
  `partitioning.output_dir/<experiment_name>/`.

### Step 4 — Filter out highly correlated features

```bash
python -m src.feature_selection.correlation_filter --config configs/local.yaml
```

You will be prompted for the zone shapefile to clip points to.

- **Purpose:** drop the more redundant feature from every pair of features
  whose correlation exceeds a threshold, to reduce redundancy before
  modeling.
- **Input:** the labeled point inventory, clipped to the chosen zone.
- **Output:** a correlation heatmap image and a filtered feature CSV, under
  `feature_selection.output_dir/<zone_name>/`.

### Step 5 — Filter out multicollinear features

```bash
python -m src.feature_selection.vif_filter --config configs/local.yaml
```

- **Purpose:** iteratively drop the feature with the highest Variance
  Inflation Factor until every remaining feature is below the configured
  threshold, further reducing multicollinearity beyond pairwise correlation.
- **Input:** the correlation-filtered CSV written by Step 4.
- **Output:** VIF value CSVs (before/after) and the further-filtered
  feature CSV, in the same per-zone output folder.

### Step 6 — Rank and group features by importance

```bash
python -m src.feature_selection.importance_selection --config configs/local.yaml
```

- **Purpose:** rank the surviving features by gradient-boosted (XGBoost)
  importance, then roll individual features up into named factor groups
  (e.g. all lithology dummy columns into one "Lithology" group) to see
  which *kinds* of factors matter most.
- **Input:** the VIF-filtered CSV written by Step 5, plus the original
  point inventory (to re-attach categorical dummy columns).
- **Output:** a top-features CSV and a top-feature-groups CSV.

### Step 7 — Train and tune the model

```bash
python -m src.modeling.train_zone_model --config configs/local.yaml
```

You will be prompted for: which grid IDs to train on, which detected
factors to use (informed by Steps 4–6), the target column name, and a name
to save the model under.

- **Purpose:** fit a baseline Random Forest, evaluate it, then tune it via
  grid search (and optionally Bayesian refinement), reporting accuracy,
  precision/recall/F1, and ROC-AUC at an F1-optimal decision threshold.
- **Input:** the grid-cell shapefile and labeled point inventory.
- **Output:** the training-area points shapefile and the trained model
  (`.pkl`, via `joblib`), both under `modeling.model_output_dir`.

### Step 8 — Predict and rasterize every grid

```bash
python -m src.inference.predict_grids --config configs/local.yaml
```

You will be prompted for: the zone folder to predict over, per-cluster grid
ID groups and model paths, a distance metric for cluster assignment, and an
output subfolder name.

- **Purpose:** assign every grid cell to its nearest cluster's model,
  predict susceptibility for each grid's points (in parallel, via Dask),
  and rasterize the point predictions to GeoTIFF.
- **Input:** per-grid point shapefiles (`<grid_id>_factorsfilled.shp`)
  inside the chosen zone folder, and one or more trained models.
- **Output:** predicted point shapefiles and per-grid prediction rasters,
  saved inside each grid's folder.

### Step 9 — Mosaic per-grid rasters into a zone-wide map

```bash
python -m src.postprocessing.merge_grid_rasters --config configs/local.yaml
```

- **Purpose:** merge every grid's prediction raster for one experiment into
  a single zone-wide mosaic.
- **Input:** per-grid rasters under `postprocessing.grid_raster_root`,
  matching the experiment subfolder name you enter.
- **Output:** one combined mosaic raster, `combined_mosaic_<experiment>.tif`.

### Step 10 — Mosaic across experiments into the final map

```bash
python -m src.postprocessing.merge_rasters_by_keyword --config configs/local.yaml
```

- **Purpose:** merge rasters across several chosen experiment folders,
  filtered by a filename keyword, into the final study-area-wide map.
- **Input:** rasters under `postprocessing.experiment_raster_root`.
- **Output:** one merged raster, `merged_<keyword>.tif`, in a folder you
  choose.

### Step 11 (optional, any time) — Spatial diagnostics

```bash
python -m src.evaluation.local_morans_i <input_raster> <output_dir> --config configs/local.yaml
```

- **Purpose:** check any factor or output raster for statistically
  significant spatial clustering (High-High, Low-Low, High-Low, Low-High)
  using permutation-based Local Moran's I.
- **Input:** any single raster with a projected (metric) CRS.
- **Output:** five rasters — the resampled input, the local I statistic,
  its p-value, its z-score, and a cluster classification — in
  `<output_dir>`.

---

## 4. File-by-File Explanation

Every source file in `src/`, in full detail. "When to run" only applies to
files with a `main()` entry point; helper modules are imported, not run
directly.

### `src/preprocessing/`

#### `nodata_diagnostics.py`

- **Purpose:** report how many pixels inside a boundary are missing
  (NoData or NaN) in a given raster.
- **Key function:** `check_missing_pixels(raster_path, shapefile_path) -> (missing, valid, total)`.
- **Inputs:** a raster path, a boundary shapefile path.
- **Outputs:** none written to disk; logs a pixel-count report.
- **Dependencies:** `rasterio`, `geopandas`, `numpy`.
- **When to run:** any time, as a sanity check after Step 1 or Step 2, or
  ad hoc on any raster.
- **Generated files:** none.

#### `nodata_to_nan.py`

- **Purpose:** convert every raster's declared NoData pixels to NaN across
  a factor-raster folder tree.
- **Key functions:** `convert_nodata_to_nan(input_tif, output_tif)` (single
  file), `batch_convert_nodata_to_nan(input_root, output_root, ...)` (whole
  tree).
- **Inputs:** raw rasters under `preprocessing.raw_factor_root`.
- **Outputs:** converted rasters under `preprocessing.improved_factor_root`.
- **Dependencies:** `rasterio`, `numpy`, `src.utils.config`, `src.utils.logging_config`.
- **When to run:** Step 1, once per set of raw factor rasters.
- **Generated files:** one `.tif` per input raster with a declared NoData value.

#### `gap_filling.py`

- **Purpose:** fill missing raster pixels via nearest-neighbor
  interpolation, falling back to forward/backward fill for unreachable
  pixels.
- **Key functions:** `fill_missing_nearest_neighbor(raster_path, shapefile_path, output_path)`,
  `fill_missing_forward_backward(data, outside_boundary, nodata_value)`.
- **Inputs:** a converted raster (from `nodata_to_nan.py`) and the boundary
  shapefile.
- **Outputs:** one filled raster.
- **Dependencies:** `rasterio`, `geopandas`, `numpy`, `scipy.spatial.cKDTree`.
- **When to run:** Step 2, after `nodata_to_nan.py`, once per raster.
- **Generated files:** one filled `.tif` raster.

### `src/partitioning/`

#### `select_grid_clusters.py`

- **Purpose:** select balanced (class- and volume-wise) clusters of grid
  cells — single non-contiguous cells or contiguous groups — for train/test
  experiment design.
- **Key functions:** `select_balanced_clusters(...)` (orchestrator),
  `compute_grid_overlap`, `build_adjacency`, `score_candidate`,
  `select_single_grid_clusters`, `find_contiguous_groups`,
  `select_contiguous_clusters`.
- **Inputs:** grid-cell shapefile, labeled point inventory, zone shapefile
  (interactively named).
- **Outputs:** a shapefile of selected grid cells.
- **Dependencies:** `geopandas`, `src.utils.config`, `src.utils.logging_config`.
- **When to run:** Step 3, once per zone/experiment you want to design.
- **Generated files:** `<zone_name>_selected_groups(noVertexEdge).shp` under
  `partitioning.output_dir/<experiment_name>/`.

### `src/feature_selection/`

#### `feature_columns.py`

- **Purpose:** shared column-selection helpers used by the other three
  feature-selection modules, to avoid duplicating the same filtering logic
  three times.
- **Key functions:** `exclude_non_predictive_columns(X, columns_to_exclude, categorical_prefixes)`,
  `select_prefixed_columns(columns, prefixes)`.
- **Inputs/Outputs:** pure functions — a DataFrame/column list in, a
  filtered DataFrame/list out.
- **Dependencies:** `pandas`.
- **When to run:** not run directly — imported by `correlation_filter.py`,
  `vif_filter.py`, and `importance_selection.py`.
- **Generated files:** none.

#### `correlation_filter.py`

- **Purpose:** clip points to a zone, plot a correlation heatmap, and
  iteratively drop the more redundant feature from every highly correlated
  pair.
- **Key functions:** `plot_correlation_heatmap(df, output_path, method)`,
  `drop_highly_correlated_features(df, threshold, method)`.
- **Inputs:** the labeled point inventory, a zone shapefile.
- **Outputs:** a heatmap PNG and a filtered feature CSV.
- **Dependencies:** `geopandas`, `pandas`, `numpy`, `matplotlib`, `seaborn`,
  `src.feature_selection.feature_columns`.
- **When to run:** Step 4, once per zone.
- **Generated files:** `correlation_heatmap_<zone>.png`,
  `X_after_corr_<zone>.csv` under `feature_selection.output_dir/<zone>/`.

#### `vif_filter.py`

- **Purpose:** iteratively remove the highest-VIF feature from the
  correlation-filtered set until all remaining features are below the VIF
  threshold.
- **Key functions:** `compute_vif(X)`, `drop_high_vif_features(X, threshold)`.
- **Inputs:** the correlation-filtered CSV from Step 4.
- **Outputs:** VIF value CSVs and the further-filtered feature CSV.
- **Dependencies:** `geopandas`, `pandas`, `numpy`, `statsmodels`,
  `src.feature_selection.feature_columns`.
- **When to run:** Step 5, after `correlation_filter.py`.
- **Generated files:** `vif_all_features_<zone>.csv`,
  `final_vif_values_<zone>.csv`, `X_after_vif_<zone>.csv`,
  `vif_removal_log_<zone>.csv`.

#### `importance_selection.py`

- **Purpose:** rank the VIF-filtered (plus re-attached categorical) features
  by XGBoost feature importance, then aggregate into named factor groups.
- **Key functions:** `select_top_features_by_importance(X, y, top_n)`,
  `infer_feature_group(column)`, `coerce_numeric_features(X)`.
- **Inputs:** the VIF-filtered CSV from Step 5, plus the point inventory
  (for categorical dummy columns and labels).
- **Outputs:** top-features and top-feature-groups CSVs.
- **Dependencies:** `geopandas`, `pandas`, `numpy`, `xgboost`,
  `src.feature_selection.feature_columns`.
- **When to run:** Step 6, after `vif_filter.py`.
- **Generated files:** `final_top_raw_features.csv`, `final_top10_groups.csv`.

### `src/modeling/`

#### `factor_detection.py`

- **Purpose:** automatically detect candidate factors from a points table's
  columns, collapsing one-hot encoded categorical groups (e.g. `Litho1`,
  `Litho2`) into a single named factor.
- **Key function:** `detect_available_factors(gdf) -> dict[str, str]`.
- **Inputs:** any GeoDataFrame/DataFrame with factor columns.
- **Outputs:** none written to disk; returns a numbered factor dictionary.
- **Dependencies:** `geopandas` (type hints only), `re`.
- **When to run:** not run directly — called by `train_zone_model.py`.
- **Generated files:** none.

#### `evaluation_metrics.py`

- **Purpose:** evaluate a fitted binary classifier at its F1-optimal
  decision threshold (rather than the default 0.5), reporting accuracy,
  precision, recall, F1, and ROC-AUC.
- **Key function:** `evaluate_classifier(model, X_train, y_train, X_test, y_test, compute_auc=True) -> dict`.
- **Inputs:** a fitted scikit-learn-compatible classifier and train/test
  splits.
- **Outputs:** none written to disk; returns a metrics dict and logs a
  classification report.
- **Dependencies:** `scikit-learn`.
- **When to run:** not run directly — called by `train_zone_model.py` and
  `hyperparameter_tuning.py`.
- **Generated files:** none.

#### `hyperparameter_tuning.py`

- **Purpose:** tune a Random Forest via `GridSearchCV`, then optionally
  refine the result with `BayesSearchCV` over a narrowed search space.
- **Key function:** `tune_random_forest(X_train, y_train, X_test, y_test, ...) -> (best_model, metrics)`.
- **Inputs:** train/test splits and tuning options (scoring metric, search
  ranges, iteration count).
- **Outputs:** none written to disk; returns the best fitted model and its
  metrics.
- **Dependencies:** `scikit-learn`, `scikit-optimize`,
  `src.modeling.evaluation_metrics`.
- **When to run:** not run directly — called by `train_zone_model.py`.
- **Generated files:** none.

#### `train_zone_model.py`

- **Purpose:** the modeling orchestration script — splits points by a
  user-selected training-grid area, detects factors, trains a baseline
  model, tunes it, and saves the best model.
- **Key functions:** `split_points_by_grid_selection(points, grids, selected_grid_ids)`,
  `resolve_selected_columns(available_factors, selected_keys, columns)`,
  plus the interactive `main()`.
- **Inputs:** the grid-cell shapefile, the labeled point inventory.
- **Outputs:** the training-area points shapefile and the trained model.
- **Dependencies:** `geopandas`, `joblib`, `scikit-learn`,
  `src.modeling.factor_detection`, `src.modeling.evaluation_metrics`,
  `src.modeling.hyperparameter_tuning`.
- **When to run:** Step 7, once per training-area/factor-set experiment.
- **Generated files:** `points_in_train_area.shp`, `<model_name>.pkl`, both
  under `modeling.model_output_dir`.

### `src/inference/`

#### `predict_grids.py`

- **Purpose:** assign every grid cell to its nearest cluster's model,
  predict susceptibility in parallel with Dask, and rasterize the point
  predictions to GeoTIFF.
- **Key functions:** `assign_grids_to_clusters(grids, cluster_info, distance_metric)`,
  `predict_and_rasterize_grid(grid_id, grid_folder, ...)`.
- **Inputs:** per-grid point shapefiles, one or more trained models, the
  grid-cell shapefile.
- **Outputs:** predicted point shapefiles and per-grid GeoTIFFs.
- **Dependencies:** `geopandas`, `joblib`, `numpy`, `rasterio`, `dask`.
- **When to run:** Step 8, after training at least one model.
- **Generated files:** `predicted_points.shp` and `<grid_id>.tif` inside
  each grid's `<output_subfolder>/`.

### `src/postprocessing/`

#### `mosaic.py`

- **Purpose:** shared raster-merge helper used by both mosaicking scripts,
  to avoid duplicating the "open rasters, merge, write" logic twice.
- **Key function:** `merge_rasters(tif_paths, output_path, extra_meta=None) -> Path`.
- **Inputs:** a list of raster paths.
- **Outputs:** one merged GeoTIFF.
- **Dependencies:** `rasterio`.
- **When to run:** not run directly — imported by the two scripts below.
- **Generated files:** none directly (writes whatever `output_path` its
  caller passes).

#### `merge_grid_rasters.py`

- **Purpose:** merge every grid's prediction raster for one experiment into
  a single zone-wide mosaic.
- **Inputs:** per-grid rasters under `postprocessing.grid_raster_root`.
- **Outputs:** one combined mosaic raster.
- **Dependencies:** `src.postprocessing.mosaic`.
- **When to run:** Step 9, after prediction.
- **Generated files:** `combined_mosaic_<experiment>.tif`.

#### `merge_rasters_by_keyword.py`

- **Purpose:** merge rasters across several chosen experiment folders,
  filtered by a filename keyword.
- **Inputs:** rasters under `postprocessing.experiment_raster_root`.
- **Outputs:** one merged raster.
- **Dependencies:** `src.postprocessing.mosaic`.
- **When to run:** Step 10, after per-zone mosaicking.
- **Generated files:** `merged_<keyword>.tif`.

### `src/evaluation/`

#### `local_morans_i.py`

- **Purpose:** resample a raster to a coarser analysis resolution, build
  rook-adjacency spatial weights over valid cells, and run permutation-based
  Local Moran's I, producing four diagnostic rasters.
- **Key functions:** `resample_to_1000m_mean(...)`,
  `build_valid_rook_sparse_weights(valid_mask)`,
  `compute_local_morans_1000m_with_permutations(...)`, `format_seconds(seconds)`.
- **Inputs:** any single raster with a projected CRS.
- **Outputs:** five rasters (resampled, local I, p-value, z-score, cluster
  classification).
- **Dependencies:** `rasterio`, `scipy.sparse`, `libpysal`, `esda`.
- **When to run:** Step 11, any time, on any raster of interest.
- **Generated files:** `resampled.tif`, `local_morans_cluster.tif`,
  `local_morans_I.tif`, `local_morans_pvalue.tif`, `local_morans_zscore.tif`.

### `src/utils/`

#### `config.py`

- **Purpose:** load a YAML configuration file and extract one stage's
  section from it.
- **Key functions:** `load_config(config_path)`, `get_section(config, section)`.
- **Dependencies:** `pyyaml`.
- **When to run:** not run directly — imported by every stage's entry point.

#### `logging_config.py`

- **Purpose:** configure consistent `logging` output (timestamp, level,
  logger name) across every stage, instead of each script rolling its own
  `print` statements.
- **Key function:** `setup_logging(level=logging.INFO)`.
- **Dependencies:** none beyond the standard library.
- **When to run:** not run directly — called once at the top of every
  stage's `main()`.

#### `geometry.py`

- **Purpose:** a small GeoPandas compatibility shim so callers don't need
  to know whether their installed GeoPandas version has the newer
  `union_all()` method or only the deprecated `unary_union` property.
- **Key function:** `union_all(gdf) -> BaseGeometry`.
- **Dependencies:** `geopandas`, `shapely`.
- **When to run:** not run directly — imported wherever a geometry union is
  needed.

---

## 5. Pipeline Diagram

```mermaid
flowchart TD
    RAW["Raw factor rasters"] --> PRE["Preprocessing\nNoData to NaN + gap filling"]
    PRE --> PREPARED["Prepared factor rasters"]

    EXT["Labeled point inventory with factor values\n(external input, not produced by this repo)"]
    GRID["Grid-cell shapefile"]
    ZONE["Zone boundary shapefile"]

    EXT --> PART["Partitioning\nselect balanced grid clusters"]
    GRID --> PART
    ZONE --> PART
    PART --> SELGRIDS["Selected grid clusters"]

    EXT --> FS1["Correlation filter"]
    FS1 --> FS2["VIF filter"]
    FS2 --> FS3["Importance ranking + grouping"]
    FS3 --> TOPFACTORS["Selected factors"]

    SELGRIDS --> MODEL["Modeling\ntrain + tune Random Forest"]
    TOPFACTORS -. informs feature choice .-> MODEL
    MODEL --> PKL["Trained model (.pkl)"]

    PKL --> INFER["Inference\nassign grids to clusters, predict, rasterize"]
    GRID --> INFER
    INFER --> GTIFF["Per-grid prediction rasters"]

    GTIFF --> POST1["Mosaic per-grid rasters"]
    POST1 --> POST2["Mosaic across experiments"]
    POST2 --> FINAL["Final susceptibility map"]

    PREPARED -. optional .-> EVAL["Evaluation\nLocal Moran's I"]
    FINAL -. optional .-> EVAL
```

**Note on the gap in the middle:** this repository does not include a
"factor extraction" stage that samples raster values onto points to
*produce* the labeled point inventory (`EXT` in the diagram above) — that
step is assumed to happen upstream, with your own tooling, before
Partitioning and Feature Selection. Everything downstream of that file
(partitioning, feature selection, modeling, inference, postprocessing,
evaluation) is fully implemented here.

---

## 6. Configuration Guide

All tunable paths and parameters live in
[`configs/default.yaml`](configs/default.yaml), grouped by pipeline stage.
**Never edit source files to point at your own data — copy the config
instead:**

```bash
cp configs/default.yaml configs/local.yaml
# edit configs/local.yaml
python -m src.modeling.train_zone_model --config configs/local.yaml
```

| Section | Controls |
|---|---|
| `preprocessing` | Raw/improved/gap-filled raster root folders, boundary shapefile path |
| `partitioning` | Zone/grid/points paths, output folder, class-balance vs. volume scoring weights |
| `feature_selection` | Points path, output folder, correlation/VIF thresholds and method, columns/prefixes to exclude from analysis, fallback zone label, top-feature/group counts |
| `modeling` | Grid/points paths, model output folder, Random Forest search grid, cross-validation folds, Bayesian search iterations, baseline model size |
| `inference` | Grid path, output raster resolution, default output subfolder name, Dask worker count |
| `postprocessing` | Experiment/grid raster root folders for mosaicking |
| `evaluation` | Target resolution, NoData value, permutation count, significance level for Local Moran's I |

**Paths** — every `*_root`, `*_shapefile`, and `*_dir` key. Point these at
your own data layout; see [Data layout](#data-layout).

**Parameters/thresholds** — `correlation_threshold`, `vif_threshold`,
`balance_weight`/`volume_weight`, `target_resolution_m`,
`significance_level`, etc. All have the same defaults the original,
non-generalized version of this pipeline used.

**Model settings** — `modeling.random_forest_param_grid`,
`modeling.cross_validation_folds`, `modeling.bayesian_search_iterations`,
`modeling.baseline_n_estimators`.

**Features** — `feature_selection.columns_to_exclude` (exact column names
to drop, e.g. identifiers) and `feature_selection.categorical_prefixes`
(prefixes identifying one-hot encoded categorical groups).

### Data layout

No data ships with this repository. Point the paths above at your own data,
organized however you like — the defaults assume a layout such as:

```
data/
├── boundary/                          # Study-area boundary shapefile
├── zones/                             # One subfolder per zone, each with one shapefile
├── grids/                             # Grid-cell shapefile(s)
├── points/                            # Labeled training/testing point shapefiles
└── factors/
    ├── raw/<hazard>/Raw/{ToBeNormalized,NotToBeNormalized}/*.tif
    ├── improved/<hazard>/...          # after nodata_to_nan.py
    └── nan_filled/<hazard>/...        # after gap_filling.py
```

---

## 7. Output Description

All stage outputs are written under whatever `output_dir`/`*_root` paths
your config points at — by default, everything lands under `./outputs/`
(gitignored; see [Data layout](#data-layout)). Nothing here is committed to
version control.

| Folder (default path) | Contents |
|---|---|
| `outputs/selected_grids/<experiment>/` | Selected grid-cluster shapefile from Step 3 (partitioning) |
| `outputs/feature_selection/<zone>/` | Correlation heatmap, correlation-filtered CSV, VIF CSVs, top-feature and top-feature-group CSVs (Steps 4–6) |
| `outputs/models/` | `points_in_train_area.shp` and trained model `.pkl` files (Step 7) |
| `<grid_folder>/<output_subfolder>/` | Predicted point shapefile and per-grid prediction raster (Step 8) |
| `outputs/grids_with_factors/` | `combined_mosaic_<experiment>.tif` per-zone mosaics, written alongside the per-grid rasters they were built from (Step 9) |
| `<folder you choose at the prompt>` | `merged_<keyword>.tif` final study-area mosaic, built from rasters read out of `outputs/rasters_grids_combined/` (Step 10) |
| `<your chosen output_dir>/` | Local Moran's I diagnostic rasters: resampled input, local I, p-value, z-score, cluster classification (Step 11) |

There is no `models/` folder at the repository root, no separate
`outputs/maps/` or `outputs/metrics/` split, and no `logs/` folder — logs go
to the console (via `src.utils.logging_config.setup_logging`), and model
artifacts live alongside their training-area shapefile under
`modeling.model_output_dir` for traceability between a model and the data
it was trained on.

---

## 8. Installation

Geospatial packages (`geopandas`, `rasterio`) are generally easier to
install via conda than pip on Windows:

```bash
conda create -n susceptibility-mapping python=3.11
conda activate susceptibility-mapping
conda install -c conda-forge geopandas rasterio libpysal esda mapclassify
pip install -r requirements.txt
```

For development (tests + linting):

```bash
pip install -r requirements-dev.txt
```

Requirements: Python 3.11+. See [`requirements.txt`](requirements.txt) for
the full dependency list.

---

## 9. Customization

- **New hazard/study area:** point `configs/local.yaml` at your data; no
  source changes needed.
- **Different classifier:** `src/modeling/hyperparameter_tuning.py` and
  `src/modeling/train_zone_model.py` are the only places that reference
  `RandomForestClassifier` — swap in another scikit-learn-compatible
  estimator there.
- **Additional feature-selection criteria:** add a new module under
  `src/feature_selection/`, reusing the shared helpers in
  `src/feature_selection/feature_columns.py`.
- **New diagnostics:** `src/evaluation/` is a natural home for additional
  spatial-statistics modules (e.g. Global Moran's I, variogram fitting).

---

## 10. Citation

If you use this pipeline in academic work, please cite the accompanying
publication. *(Add your citation/BibTeX entry here.)*

---

## 11. License

Released under the [MIT License](LICENSE).

## Acknowledgements

Built on the open-source geospatial and scientific Python ecosystem:
GeoPandas, Rasterio, PySAL (libpysal/esda), scikit-learn, scikit-optimize,
XGBoost, and Dask.

## Future Improvements

- Add a factor-extraction stage (sampling raster values onto points) to
  close the gap noted in [Section 5](#5-pipeline-diagram), so the pipeline
  can produce its own labeled point inventory rather than assuming one.
- Add a CLI orchestrator (e.g. `python -m src.pipeline run <stage>`) to
  chain multiple stages without manual invocation.
- Extend `src/evaluation/` with Global Moran's I and variogram fitting.
- Add integration tests that exercise a full stage against small synthetic
  raster/vector fixtures.
- Support non-interactive (fully batch) execution for CI or scheduled runs.

See [`REFACTORING_REPORT.md`](REFACTORING_REPORT.md) for a full account of
the engineering work that shaped this repository, including known
technical debt intentionally left in place.
