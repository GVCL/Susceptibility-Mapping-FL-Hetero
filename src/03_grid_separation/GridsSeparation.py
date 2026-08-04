
# This Python script uses GeoPandas to spatially organize a set of Kerala vector point data.
# It separates these points based on two spatial categories:

# Ecologically Sensitive Zone (ESZ) types — like esz1, esz2, esz3, and non-esz.

# Grid cells — polygon grids (like 15×15 km) that divide Kerala into smaller areas.

# The result:
# Every combination of ESZ zone + grid cell gets its own output shapefile containing only the points within that area.

import os
import geopandas as gpd

# ======= USER INPUTS =======
points_shp = r"./data/points/raw/Kerala_vectorPoints.shp"   # Kerala vector points
grid_shp   = r"./data/grids/grids15x15.shp"           # Grid polygons with 'grid_label' field
esz_folder = r"./data/esz_zones"          # Contains subfolders: esz1, esz2, esz3, non-esz
output_folder = r"./outputs/points_grid_separated"
os.makedirs(output_folder, exist_ok=True)

    # ======= LOAD MASTER DATA =======
    points = gpd.read_file(points_shp)
    grids = gpd.read_file(grid_shp)

    # Ensure CRS consistency
    points = points.to_crs(grids.crs)

    # ======= PROCESS EACH ESZ SUBFOLDER =======
    for esz_sub in os.listdir(esz_folder):
        esz_sub_path = os.path.join(esz_folder, esz_sub)
        if not os.path.isdir(esz_sub_path):
            continue  # Skip files, we only want subfolders

        # Find the .shp inside the subfolder
        shp_files = [f for f in os.listdir(esz_sub_path) if f.lower().endswith(".shp")]
        if not shp_files:
            print(f"⚠️ No .shp found in {esz_sub_path}")
            continue
        esz_shp = os.path.join(esz_sub_path, shp_files[0])  # Assume only one shapefile per ESZ
        print(f"▶ Processing {esz_sub} ({esz_shp})")

        esz = gpd.read_file(esz_shp)
        esz = esz.to_crs(points.crs)

        # Points inside this ESZ
        points_in_esz = gpd.sjoin(points, esz, predicate="within").drop(columns="index_right")

        if points_in_esz.empty:
            print(f"⚠️ No points found inside {esz_sub}")
            continue

        # Create ESZ output folder
        esz_out_dir = os.path.join(output_folder, esz_sub)
        os.makedirs(esz_out_dir, exist_ok=True)

        # Process grid-wise
        for grid_label, grid_geom in grids.groupby("id"):
            grid_out_dir = os.path.join(esz_out_dir, grid_label)
            os.makedirs(grid_out_dir, exist_ok=True)

            # Points that lie in both the ESZ and this grid
            points_in_grid = gpd.sjoin(points_in_esz, grid_geom, predicate="within").drop(columns="index_right")

            if not points_in_grid.empty:
                out_path = os.path.join(grid_out_dir, f"{grid_label}.shp")
                points_in_grid.to_file(out_path)
                print(f"✅ Saved {len(points_in_grid)} points → {out_path}")
            else:
                print(f"— No points for grid {grid_label} in {esz_sub}")
