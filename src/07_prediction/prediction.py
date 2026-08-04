# This script predicts susceptibility for all grid folders inside a given ESZ directory.
# For each grid, it loads the shapefile, applies the assigned cluster model,
# saves predicted point shapefiles, and rasterizes predictions to GeoTIFF.
# Uses Dask to process multiple grids in parallel for faster execution.
# OR Uses Dask to process multiple points in one grid parallely

import os, time, joblib
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_bounds
from dask import delayed, compute
from dask.diagnostics import ProgressBar
import warnings
from pandas.errors import PerformanceWarning

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=PerformanceWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


if __name__ == "__main__":
    # ======================================================
    # USER INPUTS
    # ======================================================
    esz_folder = input("Enter path to ESZ folder (e.g. ./outputs/points_grid_separated/ESZ1): ").strip()
    # n_workers = 3  # no. of grids to process in parallel using Dask
    OUTPUT_RES = 30

    start_time = time.time()

    # ======================================================
    # LOAD CLUSTER INFORMATION
    # ======================================================
    # grids_path = input("Enter path to *master* grids shapefile (.shp): ").strip()
    grids_path = r"./data/grids/grids15x15.shp"
    grids = gpd.read_file(grids_path)[["id", "geometry"]]

    k = int(input("Enter number of clusters: "))
    cluster_info = []
    for i in range(k):
        ids_str = input(f"Enter grid IDs for cluster {i+1} (comma separated): ")
        ids = [int(x.strip()) for x in ids_str.split(",")]
        model_path = input(f"Enter model path (.joblib) for cluster {i+1}: ")
        model = joblib.load(model_path)
        centroid = grids[grids["id"].isin(ids)].geometry.centroid.unary_union.centroid
        cluster_info.append({"ids": ids, "centroid": centroid, "model": model})

    # ---- Ask user for distance metric ----
    print("Choose distance metric:")
    print("1: Euclidean (straight-line)")
    print("2: Manhattan (L1 norm)")

    choice = int(input("Enter choice (1/2): "))

    # ---- Grid assignment based on chosen distance ----
    grid_assignments = {}
    for idx, row in grids.iterrows():
        g_centroid = row.geometry.centroid
        min_dist = float("inf")
        best_cluster = None

        for ci, c in enumerate(cluster_info):
            c_centroid = c["centroid"]

            if choice == 1:  # Euclidean distance
                dist = g_centroid.distance(c_centroid)
            elif choice == 2:  # Manhattan distance
                dist = abs(g_centroid.x - c_centroid.x) + abs(
                    g_centroid.y - c_centroid.y
                )
            else:
                raise ValueError("Invalid choice. Use 1 or 2")

            if dist < min_dist:
                min_dist = dist
                best_cluster = ci

        grid_assignments[row["id"]] = best_cluster

    print("✅ Grids assigned to nearest cluster using selected metric.")
    print(grid_assignments)

    # ======================================================
    # PREDICTION + RASTERIZATION
    # ======================================================
    save_subfolder = input(
        "Enter a folder name to save predictions inside each grid folder: "
    ).strip()
    if not save_subfolder:
        save_subfolder = "Predictions_S3"

    def process_one_grid(grid_id, grid_folder, n_workers=3):
        try:
            shp_path = os.path.join(grid_folder, f"{grid_id}_factorsfilled.shp")
            if not os.path.exists(shp_path):
                return f"⚠️ Grid {grid_id}: shapefile not found."

            gdf = gpd.read_file(shp_path)

            cluster_idx = grid_assignments[int(grid_id)]
            model = cluster_info[cluster_idx]["model"]

            FACTOR_COLUMNS = list(model.feature_names_in_)
            print(f"\nGrid {grid_id}: Using features for prediction:\n{FACTOR_COLUMNS}")

            chunks = np.array_split(gdf, n_workers)
            tasks = [
                delayed(model.predict_proba)(chunk[FACTOR_COLUMNS]) for chunk in chunks
            ]
            results = compute(*tasks, scheduler="processes", num_workers=n_workers)

            preds = np.concatenate([r[:, 1] for r in results])
            gdf["Predicted"] = preds

            out_folder = os.path.join(grid_folder, save_subfolder)
            os.makedirs(out_folder, exist_ok=True)

            out_shp = os.path.join(out_folder, f"predicted_points.shp")
            gdf.to_file(out_shp, driver="ESRI Shapefile")

            grid_poly = grids[grids["id"] == int(grid_id)].geometry.iloc[0]
            minx, miny, maxx, maxy = grid_poly.bounds
            width = int((maxx - minx) / OUTPUT_RES)
            height = int((maxy - miny) / OUTPUT_RES)
            transform = from_bounds(minx, miny, maxx, maxy, width, height)

            shapes = ((geom, val) for geom, val in zip(gdf.geometry, gdf["Predicted"]))
            raster = rasterize(
                shapes=shapes,
                out_shape=(height, width),
                fill=-9999,
                transform=transform,
                dtype="float64",
            )

            out_tif = os.path.join(out_folder, f"{grid_id}.tif")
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

            return f"✅ Grid {grid_id}: prediction & rasterization done."

        except Exception as e:
            return f"❌ Grid {grid_id}: {e}"

    grid_folders = [
        (name, os.path.join(esz_folder, name))
        for name in os.listdir(esz_folder)
        if os.path.isdir(os.path.join(esz_folder, name))
    ]

    print(f"\n=== STARTING GRID-BY-GRID PREDICTION ({len(grid_folders)} grids) ===")

    for grid_id, grid_folder in grid_folders:
        if int(grid_id) in grid_assignments:
            result = process_one_grid(grid_id, grid_folder, n_workers=3)
            print(result)

    print(f"\n⏱️ Total execution time: {time.time() - start_time:.2f} seconds")
