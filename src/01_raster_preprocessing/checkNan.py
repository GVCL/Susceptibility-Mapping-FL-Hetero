##Checking nan values

import os
import rasterio
import numpy as np
import geopandas as gpd
from rasterio.mask import mask
import time

start = time.time()

def check_nan_pixels(raster_path, shapefile_path):
    """
    Checks a raster for NoData pixels (including float NaNs) within the boundaries of a shapefile.
    """
    print(f"➝ Checking for NoData pixels in '{os.path.basename(raster_path)}'...")

    # Load shapefile
    shapefile = gpd.read_file(shapefile_path)

    # Open raster
    with rasterio.open(raster_path) as src:
        print(f"  Raster CRS: {src.crs}")
        print(f"  Declared NoData value: {src.nodata}")
        print("  Factor bounds:", src.bounds)

        # Reproject shapefile to match raster CRS if needed
        if shapefile.crs != src.crs:
            print("  CRS mismatch. Reprojecting shapefile to match raster...")
            shapefile = shapefile.to_crs(src.crs)

        # Mask raster with shapefile
        out_image, out_transform = mask(src, shapefile.geometry, crop=True, filled=False)
        data = out_image[0]
        mask_geom = out_image.mask[0]  # True for pixels outside geometry
        nodata = src.nodata

    # === Build mask for missing pixels ===
    missing_mask = np.isnan(data) & ~mask_geom  # NaN check

    if nodata is not None:
        missing_mask |= (np.isclose(data, nodata, atol=1e-3) & ~mask_geom)

    missing_pixels = np.sum(missing_mask)
    total_pixels   = np.sum(~mask_geom)
    valid_pixels   = total_pixels - missing_pixels

    print(f"  Total pixels inside shapefile boundary: {total_pixels}")
    print(f"  Missing pixels (NoData / NaN): {missing_pixels}")
    print(f"  Valid pixels: {valid_pixels}")

    if missing_pixels > 0:
        print(f"  ⚠️ Found {missing_pixels} missing pixels inside the shapefile area.")
    else:
        print("  ✅ No missing pixels found inside the shapefile area.")

    return missing_pixels, valid_pixels, total_pixels
# check_nan_pixels(r"./data/factors/improved/Landslide/ToBeNormalized/STI.tif", r"./data/boundary/Kerala_Boundary_32643.shp")
## THE BELOW CODE WAS USED TO CHECK NAN PIXELS FOR THE WHOLE FOLDER STRUCTURE #####
# # Loop over subfolders and files
# for subfolder in subfolders:
#     folder_path = os.path.join(input_root, subfolder)
#     for filename in os.listdir(folder_path):
#         if filename.lower().endswith(".tif"):
#             raster_path = os.path.join(folder_path, filename)
#             print(f"\n=== Processing: {raster_path} ===")
#             missing, valid, total = check_nan_pixels(raster_path, boundary_path)
#             print(f"   ➝ Total pixels: {total}")
#             print(f"   ➝ Valid pixels: {valid}")
#             print(f"   ➝ Missing pixels: {missing}")

print(f"\n/n⏱️ Total execution time: {time.time() - start:.2f} seconds")
