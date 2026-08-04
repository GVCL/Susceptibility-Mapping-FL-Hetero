###################### GRID-LEVEL PARALLELISM ###################

##Logic of RASTER WISE POINT EXTRACTION FOLLOWED
## Multiple grids were processed simultaneously using dask
## THIS IS FASTER

##################################################################

from multiprocessing import freeze_support

if __name__ == "__main__":
    import os, re, time, numpy as np
    import geopandas as gpd
    import rasterio
    import pandas as pd
    from dask import delayed, compute
    from dask.diagnostics import ProgressBar
    freeze_support()



    # ---------------------- User Inputs ----------------------
    esz_folder = r"./data/grids/esz4_with_factors"
    prepared_dataset = r"./data/factors/prepared_dataset"
    output_base = r"./data/grids/esz4_with_factors"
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

## The below part considers all factors in the folder to be added
# ####################### IF WANT TO ADD NEW FACTORS  ##########################3
#     @delayed
#     def process_grid(grid_shp_path, output_shp_path):
#         """Process one grid: add raster factors to its points and save shapefile."""
#         gdf = gpd.read_file(grid_shp_path)
#         if 'id' in gdf.columns:
#             gdf['id'] = gdf['id'].astype('int64')

#         coords = [(g.x, g.y) for g in gdf.geometry]

#         # 🔹 Collect all new factor columns first (to avoid fragmentation)
#         new_cols = {}
#         for r in rasters:
#             with rasterio.open(r) as src:
#                 gdf[cname(r)] = [v[0] if v[0]!=src.nodata else np.nan
#                                 for v in src.sample(coords)]
#         # 🔹 Join all columns at once (fast & avoids fragmentation)
#         gdf = gdf.join(pd.DataFrame(new_cols, index=gdf.index))

#         from NNIAfterNorm import fill_nulls_cKDTree_gdf
#         if gdf.isna().any().any():
#             gdf = fill_nulls_cKDTree_gdf(gdf)

#         os.makedirs(os.path.dirname(output_shp_path), exist_ok=True)
#         gdf.to_file(output_shp_path)
#         os.makedirs(os.path.dirname(output_shp_path), exist_ok=True)
#         gdf.to_file(output_shp_path)
#         return os.path.basename(output_shp_path)

##Asks user which factors to add present in Prepared_dataset folder
#################### IF WANT TO ADD A PARTICULAR FACTOR IN EXISITING GRIDS ###################
    @delayed
    def process_grid(grid_shp_path, output_shp_path, rasters):
        """Process one grid: add raster factors to its points and update shapefile if missing."""
        if os.path.exists(output_shp_path):
            gdf = gpd.read_file(output_shp_path)   # load already processed
            print(f"🔄 Updating existing: {os.path.basename(output_shp_path)}")
        else:
            gdf = gpd.read_file(grid_shp_path)     # first time
            if 'id' in gdf.columns:
                gdf['id'] = gdf['id'].astype('int64')

        coords = [(g.x, g.y) for g in gdf.geometry]

        for r in rasters:
            cname_r = cname(r)
            if cname_r not in gdf.columns:   # ✅ only add if not present
                with rasterio.open(r) as src:
                    gdf[cname_r] = [v[0] if v[0] != src.nodata else np.nan
                                    for v in src.sample(coords)]

        # Fill NaNs
        from NNIAfterNorm import fill_nulls_cKDTree_gdf
        if gdf.isna().any().any():
            gdf = fill_nulls_cKDTree_gdf(gdf)

        os.makedirs(os.path.dirname(output_shp_path), exist_ok=True)
        gdf.to_file(output_shp_path)
        return os.path.basename(output_shp_path)

#################################################################################
    # Prepare tasks for all grids inside ESZ folder
    tasks = []
    for grid_folder in os.listdir(esz_folder):
        grid_path = os.path.join(esz_folder, grid_folder)
        if os.path.isdir(grid_path):
            shp_files = [f for f in os.listdir(grid_path) if f.lower().endswith(".shp")]
            for shp in shp_files:
                shp_path = os.path.join(grid_path, shp)
                # Construct output path preserving grid folder inside output_base
                output_grid_folder = os.path.join(output_base, grid_folder)
                output_path = os.path.join(output_grid_folder, shp.replace("_vectorpoints.shp", "_factorsfilled.shp"))


                # # ✅ Skip if already processed ##Remove for PROCESS 2
                # if os.path.exists(output_path):
                #     print(f"⏩ Skipping {grid_folder}/{shp} (already processed)")
                #     continue

                # tasks.append(process_grid(shp_path, output_path)) ##FOR PROCESS 1
                tasks.append(process_grid(shp_path, output_path, rasters)) ## FOR PROCESS 2

    start_time = time.time()
    with ProgressBar():
        results = compute(*tasks, scheduler="processes", num_workers=n_workers)

    print("✅ Completed processing all grids:")
    for r in results:
        print(" -", r)

    print(f"\n⏱️ Total execution time: {time.time() - start_time:.2f} seconds")
