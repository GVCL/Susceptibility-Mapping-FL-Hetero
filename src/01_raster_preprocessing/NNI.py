####################################
## Fill Nan Values for Raster Files
## Using Nearest Neighbour Interpolation and Forward-Backward Filling
#######################################


import os
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.mask import mask
from scipy.spatial import cKDTree
from scipy.ndimage import generic_filter
from scipy import ndimage
import time

start=time.time()
def spatial_ffill_bfill(filled_data, mask_geom, nodata_val):
    # Convert masked array to plain ndarray if needed
    base = filled_data.data if np.ma.isMaskedArray(filled_data) else filled_data

    rows, cols = base.shape

    # cForward fill: top-left -> bottom-right
    for r in range(rows):
        for c in range(cols):
            if np.isnan(base[r, c]) and not mask_geom[r, c]:
                if r > 0 and not np.isnan(base[r-1, c]):
                    base[r, c] = base[r-1, c]
                elif c > 0 and not np.isnan(base[r, c-1]):
                    base[r, c] = base[r, c-1]

    # Backward fill: bottom-right -> top-left
    for r in reversed(range(rows)):
        for c in reversed(range(cols)):
            if np.isnan(base[r, c]) and not mask_geom[r, c]:
                if r < rows-1 and not np.isnan(base[r+1, c]):
                    base[r, c] = base[r+1, c]
                elif c < cols-1 and not np.isnan(base[r, c+1]):
                    base[r, c] = base[r, c+1]

    # Any remaining NaNs can optionally be replaced with nodata_val
    leftover_nan = np.isnan(base)
    if np.any(leftover_nan):
        print(f"⚠️ {np.sum(leftover_nan)} pixels remain NaN after ffill/bfill. Marking as nodata.")
        base[leftover_nan] = nodata_val

    return base


def fill_nan_nearest(raster_path, shapefile_path, output_path,window_size=3, max_iter=3, method="mean"):
    """
    Fill NaN or NoData pixels in a raster within a shapefile boundary
    using Nearest Neighbor Interpolation.
    """
    print(f"➝ Filling NaN pixels in '{os.path.basename(raster_path)}'...")

    # Load shapefile
    shapefile = gpd.read_file(shapefile_path)

    with rasterio.open(raster_path) as src:
        raster_crs = src.crs
        nodata_val = src.nodata
        meta = src.meta.copy()

        # Reproject shapefile to raster CRS if needed
        if shapefile.crs != raster_crs:
            shapefile = shapefile.to_crs(raster_crs)

        # Mask raster with shapefile geometry
        out_image, out_transform = mask(src, shapefile.geometry, crop=False, filled=False)
        data = out_image[0]
        mask_geom = out_image.mask[0]  # True outside geometry

    # Build mask for missing pixels
    missing_mask = np.isnan(data) & ~mask_geom
    if nodata_val is not None:
        missing_mask |= (np.isclose(data, nodata_val, atol=1e-3) & ~mask_geom)

    # Coordinates of valid pixels
    rows, cols = np.indices(data.shape)
    valid_rows, valid_cols = rows[~missing_mask], cols[~missing_mask]
    valid_values = data[~missing_mask]

    # Coordinates of NaN pixels
    nan_rows, nan_cols = rows[missing_mask], cols[missing_mask]

    # If no NaNs, skip
    if len(nan_rows) == 0:
        print("  ✅ No NaN pixels to fill.")
        filled_data = data
    else:
        # Build KDTree for fast nearest neighbor search
        tree = cKDTree(np.column_stack((valid_rows, valid_cols)))
        distances, indices = tree.query(np.column_stack((nan_rows, nan_cols)))
        # Convert masked array to plain ndarray BEFORE assigning
        base = data.data if np.ma.isMaskedArray(data) else data
        base[missing_mask] = valid_values[indices]
        filled_data = base
        print(f"  ✅ Filled {len(nan_rows)} NaN pixels using Nearest Neighbor interpolation.")



    # Step 2: Forward/backward fill for remaining NaNs
    leftover_nan = np.isnan(filled_data)
    if np.any(leftover_nan):
        print(f"  ⚠️ {np.sum(leftover_nan)} total pixels . Applying forward/backward fill...")
        filled_data = spatial_ffill_bfill(filled_data, mask_geom, nodata_val)

    leftover_nan = np.isnan(filled_data)
    if np.any(leftover_nan):
        print(f"⚠️ {np.sum(leftover_nan)} pixels remain NaN after filling. Marking them as nodata.")
        filled_data[leftover_nan] = nodata_val  # Replace NaN with nodata value

    # Print nodata value that will be used
    print(f"  ➝ Declared nodata value for output raster: {nodata_val}")
    # Save filled raster
    meta.update(dtype=rasterio.float64, nodata=nodata_val)
    with rasterio.open(output_path, 'w', **meta) as dst:
        dst.write(filled_data.astype(np.float64), 1)

    print(f"  ➝ Saved filled raster to '{output_path}'")
    return output_path



# === Example usage ===
input_tif = r"./data/factors/improved/Landslide/ToBeNormalized/STI.tif"
shapefile = r"./data/boundary/Kerala_Boundary_32643.shp"
output_tif = r"./data/factors/nan_filled/Landslide/Kerala_STI.tif"
fill_nan_nearest(input_tif, shapefile,output_tif)

print(f"\n/n⏱️ Total execution time: {time.time() - start:.2f} seconds")
