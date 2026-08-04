###################### POINT-LEVEL PARALLELISM ###################

##Logic of RASTER WISE POINT EXTRACTION FOLLOWED
## parallelization wasapplied within each grid. Points in a grid were split into
## n batches to process chunk together
## THIS IS SLOWER

##################################################################

from multiprocessing import freeze_support


if __name__ == "__main__":
    import os, re, time, numpy as np
    import geopandas as gpd
    import rasterio
    import pandas as pd
    from dask import delayed, compute
    from dask.diagnostics import ProgressBar
    import warnings
    from pandas.errors import PerformanceWarning
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=PerformanceWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    warnings.filterwarnings("ignore", category=RuntimeWarning)
    freeze_support()



    # ---------------------- User Inputs ----------------------
    esz_folder = r"./data/grids/esz_wise_separation/without_factors/ESZ1"
    prepared_dataset = r"./data/factors/prepared_dataset/Flood"
    output_base = r"./data/grids/esz_wise_separation/with_factors/ESZ1"
    n_workers = 3
    # ----------------------------------------------------------

    # 🔹 Step 1: Show all factor folders
    all_folders = [f for f in os.listdir(prepared_dataset)
                if os.path.isdir(os.path.join(prepared_dataset, f))]
    print("\nAvailable factor folders:")
    for i, f in enumerate(all_folders):
        print(f"[{i}] {f}")

    # 🔹 Step 2: User selects folders
    sel = input("\nEnter folder numbers to include (comma separated): ")
    indices = [int(x.strip()) for x in sel.split(",") if x.strip().isdigit()]
    selected_folders = [all_folders[i] for i in indices]
    print("\n✅ Selected:", selected_folders)

    start_time = time.time()
    # 🔹 Step 3: Gather rasters only from selected folders
    rasters = []
    for folder in selected_folders:
        folder_path = os.path.join(prepared_dataset, folder)
        for f in os.listdir(folder_path):
            if f.lower().endswith(".tif"):
                rasters.append(os.path.join(folder_path, f))


    def cname(p):
        n = os.path.splitext(os.path.basename(p))[0].replace("Kerala_", "")
        if "_cat" in n:
            base, num = n.split("_cat", 1)
            return base + num
        return n

    def process_grid_point_parallel(grid_shp_path, output_shp_path, rasters, n_workers=4):
        """Process one grid: add raster factors to its points using parallelism inside grid."""

        gdf = gpd.read_file(grid_shp_path)
        if 'id' in gdf.columns:
            gdf['id'] = gdf['id'].astype('int64')

        # Split points into chunks for parallel processing
        chunks = np.array_split(gdf, n_workers)

        @delayed
        def process_points_chunk(chunk, rasters):
            coords = [(g.x, g.y) for g in chunk.geometry]
            for r in rasters:
                with rasterio.open(r) as src:
                    chunk[cname(r)] = [v[0] if v[0] != src.nodata else np.nan for v in src.sample(coords)]
            return chunk

        tasks = [process_points_chunk(chunk, rasters) for chunk in chunks]
        results = compute(*tasks)

        # Concatenate all processed chunks
        gdf_filled = pd.concat(results)

        # Fill NaNs using cKDTree
        from NNIAfterNorm import fill_nulls_cKDTree_gdf
        if gdf_filled.isna().any().any():
            gdf_filled = fill_nulls_cKDTree_gdf(gdf_filled)

        os.makedirs(os.path.dirname(output_shp_path), exist_ok=True)
        gdf_filled.to_file(output_shp_path)
        return os.path.basename(output_shp_path)

    # Process all grids in ESZ folder

    for grid_folder in os.listdir(esz_folder):
        grid_path = os.path.join(esz_folder, grid_folder)
        if os.path.isdir(grid_path):
            shp_files = [f for f in os.listdir(grid_path) if f.lower().endswith(".shp")]
            for shp in shp_files:
                shp_path = os.path.join(grid_path, shp)
                output_grid_folder = os.path.join(output_base, grid_folder)
                output_path = os.path.join(output_grid_folder, shp.replace("_vectorpoints.shp", "_factorsfilled.shp"))
                # # ✅ Skip if already processed #
                if os.path.exists(output_path):
                    print(f"⏩ Skipping {grid_folder}/{shp} (already processed)")
                    continue

                # Process one grid at a time with point-level parallelism
                res = process_grid_point_parallel(shp_path, output_path, rasters, n_workers=n_workers)
                print("✅ Processed:", res)

    print(f"\n⏱️ Total execution time: {time.time() - start_time:.2f} seconds")
