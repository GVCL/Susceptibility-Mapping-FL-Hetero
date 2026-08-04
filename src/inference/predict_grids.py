"""Apply per-cluster trained models to every grid in a zone and rasterize the predictions.

Each grid cell is assigned to its nearest cluster (by centroid distance),
predicted with that cluster's model using Dask for chunked parallelism, and
the resulting point predictions are rasterized to GeoTIFF.
"""

from __future__ import annotations

import argparse
import logging
import os
import time
import warnings
from pathlib import Path

import geopandas as gpd
import joblib
import numpy as np
import rasterio
from dask import compute, delayed
from pandas.errors import PerformanceWarning
from rasterio.features import rasterize
from rasterio.transform import from_bounds

from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def _suppress_noisy_warnings() -> None:
    """Silence warnings from Dask/Pandas chunked processing that are expected and non-actionable."""
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)

EUCLIDEAN_DISTANCE = 1
MANHATTAN_DISTANCE = 2


def assign_grids_to_clusters(grids: gpd.GeoDataFrame, cluster_info: list[dict], distance_metric: int) -> dict[int, int]:
    """
    Assign every grid cell to its nearest cluster centroid.

    Parameters
    ----------
    grids : GeoDataFrame
        Grid cell polygons with an ``id`` column.
    cluster_info : list[dict]
        Per-cluster info, each with a ``centroid`` key.
    distance_metric : int
        :data:`EUCLIDEAN_DISTANCE` (1) or :data:`MANHATTAN_DISTANCE` (2).

    Returns
    -------
    dict[int, int]
        Mapping from grid ``id`` to the index of its nearest cluster.
    """
    grid_assignments = {}
    for _, row in grids.iterrows():
        grid_centroid = row.geometry.centroid
        min_dist = float("inf")
        best_cluster = None

        for cluster_idx, cluster in enumerate(cluster_info):
            cluster_centroid = cluster["centroid"]
            if distance_metric == EUCLIDEAN_DISTANCE:
                dist = grid_centroid.distance(cluster_centroid)
            elif distance_metric == MANHATTAN_DISTANCE:
                dist = abs(grid_centroid.x - cluster_centroid.x) + abs(grid_centroid.y - cluster_centroid.y)
            else:
                raise ValueError("Invalid distance metric. Use 1 (Euclidean) or 2 (Manhattan).")

            if dist < min_dist:
                min_dist = dist
                best_cluster = cluster_idx

        grid_assignments[row["id"]] = best_cluster

    return grid_assignments


def predict_and_rasterize_grid(
    grid_id: str,
    grid_folder: str | Path,
    grids: gpd.GeoDataFrame,
    grid_assignments: dict[int, int],
    cluster_info: list[dict],
    output_subfolder: str,
    output_resolution: float,
    n_workers: int = 3,
) -> str:
    """
    Predict susceptibility for one grid's points and rasterize the result.

    Parameters
    ----------
    grid_id : str
        Grid identifier; also used to locate ``<grid_id>_factorsfilled.shp``.
    grid_folder : str or Path
        Folder containing that grid's point shapefile.
    grids : GeoDataFrame
        Master grid polygons, used to derive the output raster's extent.
    grid_assignments : dict[int, int]
        Grid-id -> cluster-index mapping from :func:`assign_grids_to_clusters`.
    cluster_info : list[dict]
        Per-cluster info, each with a fitted ``model``.
    output_subfolder : str
        Subfolder (created under ``grid_folder``) to save predictions into.
    output_resolution : float
        Output raster cell size, in the CRS's linear units.
    n_workers : int, optional
        Number of Dask chunks/processes to split the grid's points across.

    Returns
    -------
    str
        A human-readable status message for this grid.
    """
    try:
        grid_folder = Path(grid_folder)
        shp_path = grid_folder / f"{grid_id}_factorsfilled.shp"
        if not shp_path.exists():
            return f"Grid {grid_id}: shapefile not found."

        gdf = gpd.read_file(shp_path)
        cluster_idx = grid_assignments[int(grid_id)]
        model = cluster_info[cluster_idx]["model"]
        factor_columns = list(model.feature_names_in_)
        logger.info("Grid %s: using features for prediction: %s", grid_id, factor_columns)

        chunks = np.array_split(gdf, n_workers)
        tasks = [delayed(model.predict_proba)(chunk[factor_columns]) for chunk in chunks]
        results = compute(*tasks, scheduler="processes", num_workers=n_workers)
        gdf["Predicted"] = np.concatenate([r[:, 1] for r in results])

        out_folder = grid_folder / output_subfolder
        out_folder.mkdir(parents=True, exist_ok=True)
        gdf.to_file(out_folder / "predicted_points.shp", driver="ESRI Shapefile")

        grid_polygon = grids[grids["id"] == int(grid_id)].geometry.iloc[0]
        minx, miny, maxx, maxy = grid_polygon.bounds
        width = int((maxx - minx) / output_resolution)
        height = int((maxy - miny) / output_resolution)
        transform = from_bounds(minx, miny, maxx, maxy, width, height)

        shapes = ((geom, val) for geom, val in zip(gdf.geometry, gdf["Predicted"], strict=True))
        raster = rasterize(shapes=shapes, out_shape=(height, width), fill=-9999, transform=transform, dtype="float64")

        out_tif = out_folder / f"{grid_id}.tif"
        with rasterio.open(
            out_tif,
            "w",
            driver="GTiff",
            height=height,
            width=width,
            count=1,
            dtype=raster.dtype,
            crs=gdf.crs,
            transform=transform,
            nodata=-9999,
        ) as dst:
            dst.write(raster, 1)

        return f"Grid {grid_id}: prediction & rasterization done."
    except Exception as exc:
        return f"Grid {grid_id}: failed ({exc})"


def main() -> None:
    """Interactively assign grids to cluster models and rasterize their predictions."""
    parser = argparse.ArgumentParser(description="Predict susceptibility for every grid in a zone.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    _suppress_noisy_warnings()
    config = get_section(load_config(args.config), "inference")

    zone_folder = input("Enter path to zone folder (e.g. ./outputs/points_grid_separated/zone1): ").strip()
    start_time = time.time()

    grids = gpd.read_file(config["grid_shapefile"])[["id", "geometry"]]

    cluster_count = int(input("Enter number of clusters: "))
    cluster_info = []
    for i in range(cluster_count):
        ids_str = input(f"Enter grid IDs for cluster {i + 1} (comma separated): ")
        ids = [int(x.strip()) for x in ids_str.split(",")]
        model_path = input(f"Enter model path (.joblib) for cluster {i + 1}: ")
        model = joblib.load(model_path)
        centroid = grids[grids["id"].isin(ids)].geometry.centroid.unary_union.centroid
        cluster_info.append({"ids": ids, "centroid": centroid, "model": model})

    logger.info("Choose distance metric: 1 = Euclidean (straight-line), 2 = Manhattan (L1 norm)")
    distance_metric = int(input("Enter choice (1/2): "))

    grid_assignments = assign_grids_to_clusters(grids, cluster_info, distance_metric)
    logger.info("Grids assigned to nearest cluster using selected metric: %s", grid_assignments)

    output_subfolder = input(
        "Enter a folder name to save predictions inside each grid folder: "
    ).strip() or config["default_output_subfolder"]

    grid_folders = [
        (name, os.path.join(zone_folder, name))
        for name in os.listdir(zone_folder)
        if os.path.isdir(os.path.join(zone_folder, name))
    ]

    logger.info("Starting grid-by-grid prediction (%d grids)", len(grid_folders))
    for grid_id, grid_folder in grid_folders:
        if int(grid_id) in grid_assignments:
            result = predict_and_rasterize_grid(
                grid_id,
                grid_folder,
                grids,
                grid_assignments,
                cluster_info,
                output_subfolder,
                config["output_raster_resolution_m"],
                n_workers=config["dask_workers"],
            )
            logger.info(result)

    logger.info("Total execution time: %.2f seconds", time.time() - start_time)


if __name__ == "__main__":
    main()
