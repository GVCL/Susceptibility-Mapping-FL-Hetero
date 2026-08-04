# Kerala ESZ Flood & Landslide Susceptibility Mapping

Code accompanying the paper **"Kerala_ESZ"** (see [`docs/Kerala_ESZ.pdf`](docs/Kerala_ESZ.pdf)). This repository contains the full processing pipeline used to build flood and landslide susceptibility maps for Kerala's Ecologically Sensitive Zones (ESZ), from raw raster factor preparation through model training and final map mosaicking.

> This is a research-code release, not a packaged library. Scripts are meant to be read, adapted, and run stage-by-stage against your own data — most of them prompt for input paths/parameters at the top or via `input()`.

## Pipeline overview

The scripts are organized under [`src/`](src) in the order they were used:

| Stage | Folder | Purpose |
|---|---|---|
| 1 | [`01_raster_preprocessing`](src/01_raster_preprocessing) | Convert raster NoData to NaN, fill gaps (nearest-neighbour + forward/backward fill), normalize continuous factors to [0,1], and one-hot encode categorical factors |
| 2 | [`02_factor_extraction`](src/02_factor_extraction) | Sample the prepared factor rasters onto training points / grid points (point-wise and raster-wise variants, with serial and Dask-parallel versions), then fill any remaining nulls |
| 3 | [`03_grid_separation`](src/03_grid_separation) | Split the merged point inventory by ESZ zone × 15×15 km grid cell |
| 4 | [`04_grid_selection`](src/04_grid_selection) | Select balanced clusters of (contiguous or non-contiguous) grids for train/test experiment design |
| 5 | [`05_spatial_analysis`](src/05_spatial_analysis) | Diagnostics on the factor/susceptibility rasters: Global & Local Moran's I, empirical variogram + spherical fit, shared Jenks natural-breaks classification |
| 6 | [`06_model_training`](src/06_model_training) | Train/tune a Random Forest classifier (GridSearchCV + Bayesian optimization) and evaluate it (accuracy, precision/recall/F1, ROC-AUC) |
| 7 | [`07_prediction`](src/07_prediction) | Apply the trained per-cluster model(s) to every grid, save predicted points, rasterize to GeoTIFF |
| 8 | [`08_raster_mosaicking`](src/08_raster_mosaicking) | Merge per-grid / per-experiment prediction rasters into full ESZ / Kerala-wide mosaics |

Spatial analysis (stage 5) is a diagnostic side-branch — it can be run any time after stage 1/7 on whichever raster you want to inspect, it doesn't feed back into the training pipeline.

## Data layout

No data is included in this repository (rasters/shapefiles are too large, and some inputs are restricted). Scripts reference a `./data` and `./outputs` folder relative to wherever you run them from — create your own with this layout (or edit the path variables at the top of each script to point at your existing data):

```
data/
├── boundary/                     # Kerala_Boundary_32643.shp etc.
├── esz_zones/                    # esz1/, esz2/, esz3/, non-esz/ subfolders, each with one shapefile
├── grids/                        # grids15x15.shp, and per-grid factor shapefiles
├── points/                       # raw / merged / test-area training point shapefiles
└── factors/
    ├── raw/<Hazard>/Raw/{ToBeNormalized,NotToBeNormalized}/*.tif
    ├── improved/<Hazard>/...              # after improveRaster.py (NoData -> NaN)
    ├── nan_filled/<Hazard>/...            # after NNI.py
    └── prepared_dataset/<Hazard>/<Factor>/*.tif   # after normalize_and_onehotencode.py — final model-ready factors

outputs/                          # created by the scripts as they run
├── points_with_factors/
├── points_grid_separated/
├── selected_grids/
├── models/
├── analysis/
└── rasters_grids_combined/
```

## Setup

Geospatial packages (`geopandas`, `rasterio`) are much easier to install via conda than pip on Windows:

```bash
conda create -n kerala-esz python=3.11
conda activate kerala-esz
conda install -c conda-forge geopandas rasterio libpysal esda mapclassify
pip install -r requirements.txt
```

## Running a stage

Each script is standalone — `cd` into its folder (so its sibling module imports resolve) and run it directly, e.g.:

```bash
cd src/01_raster_preprocessing
python normalize_and_onehotencode.py
```

Most scripts either prompt for inputs via `input()` or expect you to edit the `# User Inputs` / `# CONFIG` block near the top before running.

## Known issues (carried over as-is from the original code)

These were not fixed, to keep this an honest copy of the code actually used for the paper's results:

- `src/03_grid_separation/GridsSeparation.py` has an indentation inconsistency (everything after the `os.makedirs` call is indented one level with no enclosing block) — fix the indentation before running.
- `src/02_factor_extraction/RasterWisePoint.py` imports `fill_nulls_nearest_euclidean_gdf` from `NNIAfterNorm.py`, but that function is commented out there. Uncomment it in `NNIAfterNorm.py`, or point the import at `fill_nulls_cKDTree_gdf` instead, before running this script.
- Several scripts (`gridselect.py`, `train_model.py`, `prediction.py`, combine scripts) are interactive — designed for one-off runs against a specific machine's folder layout, not unattended/batch use.

## Excluded

A confidential final-raster gap-filling script used internally was intentionally left out of this release.

## Citation

If you use this code, please cite the accompanying paper (`docs/Kerala_ESZ.pdf`).
