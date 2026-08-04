# Refactoring Report

This document records the full engineering history of turning this project
from a folder of paper-specific, personal-machine-tied research scripts
into a generalized, tested, configuration-driven Python package. It exists
so that a reviewer — a recruiter, a collaborator, a future contributor — can
see exactly what changed, why, and what's intentionally still left as
technical debt.

**Scope note:** this refactor changes *engineering quality only*. No
algorithm, statistical method, model architecture, evaluation metric, or
default parameter value was altered. Every change below either (a)
reorganizes/renames/documents code, (b) removes code that was already dead
or unreachable, or (c) moves a literal that was hardcoded in source into a
configuration file with the exact same default value. Where a genuine
behavior change was considered, it was rejected in favor of preserving the
original behavior exactly — those cases are called out explicitly below.

---

## 1. Folders renamed

The original repository organized scripts into numbered folders reflecting
the order they were run in a specific research pipeline. These are now a
proper Python package, organized by what each stage *does*:

| Original | New |
|---|---|
| `src/01_raster_preprocessing/` | `src/preprocessing/` |
| `src/04_grid_selection/` | `src/partitioning/` |
| *(new)* `src/05_factor_selection/` | `src/feature_selection/` |
| `src/06_model_training/` | `src/modeling/` |
| `src/07_prediction/` | `src/inference/` |
| `src/08_raster_mosaicking/` | `src/postprocessing/` |
| *(new)* `src/09_spatial_analysis/` | `src/evaluation/` |
| *(none)* | `src/utils/` (new — shared config/logging/geometry helpers) |

`src/02_factor_extraction/`, `src/03_grid_separation/`, and three of the
four files originally under spatial analysis (`globalmoransI.py`,
`jenks_break.py`, `variogram.py`) were already missing from the working
tree before this refactor began (confirmed via `git status`/history) and,
per explicit direction, were left out rather than reconstructed. See
[Section 8](#8-known-gaps-not-part-of-this-refactor).

Every folder is now a real Python subpackage (`__init__.py` present), and
scripts are run as modules (`python -m src.preprocessing.nodata_to_nan`)
rather than via `cd`-into-folder-and-run — see
[Section 5](#5-structural-changes-beyond-renaming).

## 2. Files renamed

| Original | New | Notes |
|---|---|---|
| `01_raster_preprocessing/checkNan.py` | `preprocessing/nodata_diagnostics.py` | |
| `01_raster_preprocessing/improveRaster.py` | `preprocessing/nodata_to_nan.py` | |
| `01_raster_preprocessing/NNI.py` | `preprocessing/gap_filling.py` | |
| `04_grid_selection/gridselect.py` | `partitioning/select_grid_clusters.py` | |
| `05_factor_selection/rfe_selection.py` | `feature_selection/importance_selection.py` | Renamed because the file never implemented Recursive Feature Elimination — it ranks by one-shot importance and truncates. The new name describes what it does. |
| `05_factor_selection/correlation_filter.py` | `feature_selection/correlation_filter.py` | Relocated only |
| `05_factor_selection/vif_filter.py` | `feature_selection/vif_filter.py` | Relocated only |
| *(new, this session)* | `feature_selection/feature_columns.py` | Originally named `columns.py`; renamed for the same reason as below |
| `06_model_training/availableFactors.py` | `modeling/factor_detection.py` | |
| `06_model_training/measAcc.py` | `modeling/evaluation_metrics.py` | |
| `06_model_training/tuning.py` | `modeling/hyperparameter_tuning.py` | |
| `06_model_training/train_model.py` | `modeling/train_zone_model.py` | Renamed a second time this session: `train_model.py` was accurate but generic; `train_zone_model.py` makes explicit that training is scoped to a user-selected zone/grid area, consistent with `configs/default.yaml`'s zone-scoped sections |
| `07_prediction/prediction.py` | `inference/predict_grids.py` | |
| `08_raster_mosaicking/combineRasterExp.py` | `postprocessing/merge_rasters_by_keyword.py` | |
| `08_raster_mosaicking/combineRasterGrids.py` | `postprocessing/merge_grid_rasters.py` | |
| *(new)* | `postprocessing/mosaic.py` | Extracted shared merge logic — see [Section 4](#4-duplicate-logic-removed) |
| `09_spatial_analysis/localmoransI.py` | `evaluation/local_morans_i.py` | |
| *(new)* | `utils/config.py`, `utils/logging_config.py`, `utils/geometry.py` | New shared infrastructure |

`src/feature_selection/columns.py` (created earlier this refactor) was
itself renamed to **`feature_columns.py`** partway through, because
`columns.py` reads as "some module about columns in general" rather than
"the feature-column filtering helpers for this stage" — a five-second
misread in an unfamiliar codebase.

## 3. Functions and variables renamed

| Original | New | Why |
|---|---|---|
| `check_nan_pixels` | `check_missing_pixels` | Checks both NaN *and* declared NoData, not just NaN |
| `fill_nan_nearest` | `fill_missing_nearest_neighbor` | Names the algorithm, not just the symptom |
| `spatial_ffill_bfill` | `fill_missing_forward_backward` | Matches the paired function name above |
| `remove_corr_features` | `drop_highly_correlated_features` | "Remove" is ambiguous about *which* feature of a pair; "drop" + "highly correlated" states the criterion |
| `calculate_vif` | `compute_vif` | Consistent verb choice across the module (`compute_*` for pure calculations) |
| `remove_high_vif` | `drop_high_vif_features` | Same rationale as `remove_corr_features` |
| `rfe_select_top_features` | `select_top_features_by_importance` | The old name implied RFE; the function never did RFE |
| `get_feature_group` | `infer_feature_group` | "Infer" signals this is a heuristic/best-effort mapping, not a lookup |
| `clean_numeric` | `coerce_numeric_features` | States the actual operation (type coercion), not a vague "clean" |
| `detect_factors` | `detect_available_factors` | Matches the returned dict's semantics (numbered *available* factors) |
| `evaluate_model` | `evaluate_classifier` | Precise about what kind of model |
| `evaluate_model`'s `plot_roc` param | `compute_auc` | The function never plotted anything (the plotting code was dead/commented in the original) — the old name was actively misleading about what the flag controlled |
| `process_one_grid` | `predict_and_rasterize_grid` | States both things the function does |
| `flooded_count` / `nonflooded_count` (local vars) | `positive_count` / `negative_count` | Generalizes from "flood-specific" to "binary-label-specific," matching the rest of the generalized codebase |
| `esz_name` / `exp_name` | `zone_name` / `experiment_name` | Removes paper-specific "ESZ" terminology from variable names (the literal string `"ESZ"` remains only where it's load-bearing — see [Section 6](#6-code-smells-found-and-how-they-were-handled)) |
| `alpha`, `beta` (scoring weights) | `balance_weight`, `volume_weight` | Self-documenting; the original names gave no hint what they weighted |

No classes were renamed because **the codebase defines no classes** — every
stage is implemented as plain functions plus a `main()` entry point. This
was a deliberate choice preserved from the original code: none of these
stages have meaningful state or polymorphism that would justify a class,
and introducing one would be exactly the kind of unnecessary abstraction
this refactor was told to avoid.

## 4. Duplicate logic removed

| Duplicated in | Extracted to | What it does |
|---|---|---|
| `correlation_filter.py`, `vif_filter.py`, `importance_selection.py` (each had its own copy of the "drop these exact columns / these prefixed columns" logic) | `feature_selection/feature_columns.py` — `exclude_non_predictive_columns()`, `select_prefixed_columns()` | Shared column filtering for identifier/categorical-dummy columns |
| `merge_rasters_by_keyword.py`, `merge_grid_rasters.py` (each had its own "open files, merge, update metadata, write" block) | `postprocessing/mosaic.py` — `merge_rasters()` | Shared raster mosaicking, parameterized by the one thing that actually differs between the two call sites (`extra_meta`, e.g. `nodata` vs. `compress`) |
| `vif_filter.py`, `importance_selection.py` (each had a `try: union_all() except: unary_union` block, using a bare `except:`) | `utils/geometry.py` — `union_all()` | Shared GeoPandas-version compatibility shim, with the bare `except:` narrowed to `except AttributeError:` (see [Section 6](#6-code-smells-found-and-how-they-were-handled)) |

**Deliberately *not* extracted:** the two-line CRS-alignment pattern
(`if a.crs != b.crs: a = a.to_crs(b.crs)`) appears in four places
(`gap_filling.py`, `nodata_diagnostics.py`, `train_zone_model.py`,
`select_grid_clusters.py`). This was considered and rejected — three
similar lines repeated four times is not yet worth a shared abstraction,
and each call site's variable names read more clearly inline than they
would through a generic `ensure_matching_crs(a, b)` wrapper.

## 5. Structural changes beyond renaming

- **Standalone scripts → importable package.** Every module now lives under
  `src/`, is imported with absolute paths (`from src.modeling.factor_detection import ...`),
  and is run with `python -m src.<stage>.<module>` from the repository
  root — replacing the original convention of `cd`-ing into a script's
  folder so its bare sibling imports (`from measAcc import evaluate_model`)
  would resolve. That original convention was explicitly flagged as
  non-standard in the pre-refactor README; this fixes it.
- **`print()` → `logging`.** Every status message, warning, and result
  summary now goes through Python's `logging` module
  (`src/utils/logging_config.py`), consistently formatted with a timestamp,
  level, and logger name, instead of ad hoc `print()` calls (many with
  emoji decoration that doesn't render consistently across terminals/CI
  logs).
- **Hardcoded paths → `configs/default.yaml`.** Every absolute path,
  including personal machine paths like
  `C:\Users\<redacted>\Downloads\...` and `C:\Games\FactorSelection` that
  were hardcoded directly in three feature-selection scripts, now comes
  from a YAML config file, overridable per-run with `--config`.
- **Docstrings + type hints.** Every public function has a NumPy-style
  docstring (purpose, parameters, returns, exceptions where applicable) and
  a type-hinted signature.
- **Tests.** A `pytest` suite (23 tests) now covers every pure/reusable
  function — scoring logic, column filtering, VIF/correlation computation,
  classifier evaluation, feature-group inference, contiguous-group search,
  and the `format_seconds` formatter — without requiring real geospatial
  data, so it runs in ~3 seconds locally and in CI.
- **Linting + CI.** `ruff` (via `pyproject.toml`) checks style, unused
  imports, and a handful of correctness rules
  (`E`, `F`, `I`, `UP`, `B`); GitHub Actions run it plus `pytest` on every
  push/PR.

## 6. Code smells found (and how they were handled)

For each item: what it is, why it's a shortcut, what risk it carries, and
what was done about it.

### Fixed

| Smell | Where | Risk | Fix |
|---|---|---|---|
| **Hardcoded personal file paths** | `correlation_filter.py`, `vif_filter.py`, `importance_selection.py` (original) | Breaks for anyone else running the code; silently leaks the original author's username/folder layout if published | Moved to `configs/default.yaml`; scripts now read `points_shapefile`/output paths from config |
| **~130 lines of duplicated, commented-out dead code** | `rfe_selection.py` (original lines 1–133 were an entire earlier draft of the same functions, commented out) | Dead weight; risks a future editor "fixing" the wrong copy | Deleted; only the live implementation remains |
| **Unused function parameters** | `NNI.py`'s `fill_nan_nearest(..., window_size=3, max_iter=3, method="mean")` — none of the three were referenced in the function body | Misleads callers into thinking the fill behavior is tunable when it silently isn't | Removed the three dead parameters from `fill_missing_nearest_neighbor()`'s signature |
| **Dead variable** | `correlation_filter.py`'s `y = points_in["label"].copy()`, computed but never used | Wastes a read, and confuses a reader into thinking `y` matters downstream | Removed |
| **Dead computation** | `measAcc.py`'s `evaluate_model()` computed a `datetime.now()` timestamp for a plot filename that was itself commented out | Dead code that runs on every call for no effect | Removed, along with the unused `matplotlib.pyplot` import it existed to support |
| **Redundant recomputation** | `evaluate_model()` called `model.predict_proba(X_test)` a second time inside the AUC block, when the result was already available from the threshold-tuning step above | Doubles classifier inference cost on every evaluation for no reason | Reused the existing `y_prob` array |
| **Bare `except:`** | `vif_filter.py`/`rfe_selection.py`'s `try: esz.geometry.union_all() except: esz.geometry.unary_union` | Bare `except` swallows *everything*, including `KeyboardInterrupt`, typos, and genuine bugs unrelated to API-version compatibility | Narrowed to `except AttributeError:` in the shared `utils/geometry.union_all()` helper — the only realistic failure mode |
| **Import-time global side effect** | `prediction.py` called `warnings.filterwarnings(...)` four times at module level | Merely *importing* the module (e.g. from a test, or another script) silently changes global warning behavior for the entire process | Moved into a `_suppress_noisy_warnings()` function, called explicitly from `main()` — importing `predict_grids` now has no side effects |
| **Misleading naming: `plot_roc`** | `measAcc.py` | The parameter name promised plotting that the function never did (all plotting code was already commented out in the original) | Renamed to `compute_auc`, which is what the flag actually controls |
| **Dead configuration keys** | `configs/default.yaml`, introduced and then caught during README verification: `preprocessing.gap_fill_window_size`, `gap_fill_max_iterations`, `gap_fill_method` (leftovers from the unused-parameter smell above, before those parameters were removed from code), and a top-level `paths:` section that no script ever loaded | A config file with keys that don't do anything is worse than no config at all — it actively misleads whoever edits it into thinking they've changed something | Removed all four dead keys |
| **Magic numbers** | `train_zone_model.py`'s baseline `RandomForestClassifier(n_estimators=200, ...)`; `predict_grids.py`'s `n_workers=3` Dask chunk count | Hidden tuning knobs a user can't discover without reading source | Moved to `modeling.baseline_n_estimators` and `inference.dask_workers` in config |

### Identified, not changed (preserving exact behavior)

| Smell | Where | Why it's risky | Why it was left as-is |
|---|---|---|---|
| **Misleading output filename** | `select_grid_clusters.py` writes `<zone>_selected_groups(noVertexEdge).shp`. The filename claims vertex/edge adjacency is *excluded*, but the adjacency logic (`build_adjacency`) counts **any** geometric touch — including corner (vertex) touches — as adjacent. | A future user could misinterpret what "noVertexEdge" means about the clustering | This is an output *filename*, and changing it would break any downstream script or manual workflow expecting that exact name. Renaming it is a functional change, explicitly out of scope for this refactor. Documented here instead. |
| **Fragile inter-script filename coupling** | `vif_filter.py` reads `X_after_corr_ESZ.csv` and `importance_selection.py` reads `X_after_vif_ESZ.csv` — both hardcoded to the literal zone label `"ESZ"`, regardless of what zone was actually processed. `correlation_filter.py`, by contrast, names its output dynamically after the real zone label. The two behaviors only line up when a zone shapefile has no `ESZ_NAME` field (triggering the `"ESZ"` fallback in all three scripts). | Running the three feature-selection stages back-to-back on a zone that *does* have an `ESZ_NAME` field will silently produce a `FileNotFoundError` in `vif_filter.py`, because the file it's looking for was never written under that name. | This coupling exists in the original code and reflects how these scripts were actually chained by hand. Fixing it (e.g. making all three consistently dynamic) would change what file gets read — a real behavior change. Instead, the shared literal was pulled out to `feature_selection.default_zone_label` in config, so it is at least visible and grep-able rather than three independent hardcoded strings. Flagged here as the single highest-value follow-up fix (see [Section 7](#7-remaining-technical-debt)). |
| **No input validation on `input()` calls** | Every interactive script (`select_grid_clusters.py`, `correlation_filter.py`, `vif_filter.py`, `importance_selection.py`, `train_zone_model.py`, `predict_grids.py`, both `postprocessing` scripts) | Malformed input (e.g. a non-integer where `int(input(...))` is expected) crashes with a raw Python traceback instead of a clear error message | These scripts are interactive by design — a person is present at the keyboard when they run, matching how this pipeline is actually used (per the original README's own note that this "is left as-is, matching how the pipeline was actually run"). Adding validation to every prompt across seven scripts is a real (if small) behavior change to the failure path, and was judged higher-effort, lower-value than the fixes above. Flagged as a future improvement. |
| **`O(rows × cols)` nested Python loop** | `gap_filling.py`'s `fill_missing_forward_backward()` | A pure-Python double loop over every pixel is slow on large rasters compared to a vectorized NumPy approach | This is an algorithmic characteristic, not a bug — vectorizing forward/backward fill changes the exact tie-breaking and NaN-propagation behavior in subtle ways for real (non-toy) rasters. Changing it risks changing output values, which is explicitly out of scope. Left as-is; flagged for anyone who wants to revisit it *with* a numerical-equivalence test in place first. |
| **Interactive scripts assume a single-user, single-machine run** | All `main()` entry points | Not safe for concurrent/unattended/batch execution (no locking, no idempotency checks, in-place file overwrites) | Same rationale as above — this matches the pipeline's actual, documented usage pattern. A batch mode is listed as a future improvement, not a fix. |

## 7. Remaining technical debt

In priority order:

1. **The `default_zone_label` filename coupling** (Section 6, "fragile
   inter-script coupling") is the most likely thing to bite a new user. The
   correct long-term fix is to pass the resolved zone label explicitly
   between stages (e.g. via a small metadata file written alongside each
   CSV) instead of relying on both scripts independently reconstructing the
   same fallback string.
2. **No factor-extraction stage.** The pipeline assumes a labeled point
   inventory with factor values already sampled onto it. Producing that
   file is out of scope of every module in `src/` today (see the README's
   [Pipeline Diagram](README.md#5-pipeline-diagram) note).
3. **No input validation on interactive prompts**, as described above.
4. **No integration tests.** The current test suite deliberately covers
   only pure functions, so it never exercises real file I/O, CRS handling,
   or rasterization against actual geospatial data.
5. **The nested-loop `fill_missing_forward_backward`** is a candidate for a
   vectorized rewrite, but only alongside a regression test that pins down
   the exact expected output on a real raster first.

## 8. Known gaps (not part of this refactor)

Before any refactoring work began, the working tree already differed from
its own git history: `src/02_factor_extraction/`, `src/03_grid_separation/`,
and three of four files originally under spatial analysis
(`globalmoransI.py`, `jenks_break.py`, `variogram.py`) were missing from
disk, with no recoverable source for the latter three (they had never been
committed). This was flagged explicitly, and the decision was made to treat
the tree as it stood as the intended scope — this refactor does not
reconstruct, and is not responsible for, that missing functionality.

## 9. Recommended future improvements

- Resolve the `default_zone_label` coupling described in
  [Section 7](#7-remaining-technical-debt).
- Add a factor-extraction module to close the pipeline's input gap.
- Add integration tests against small synthetic raster/vector fixtures.
- Add input validation and friendlier error messages to the interactive
  `main()` entry points.
- Consider a thin CLI orchestrator so multiple stages can be chained
  without manual invocation, for anyone who *does* want batch/CI execution.
- Extend `src/evaluation/` with the two diagnostics that didn't survive
  into this repository (Global Moran's I, variogram fitting) if/when their
  source is recovered or rewritten.
