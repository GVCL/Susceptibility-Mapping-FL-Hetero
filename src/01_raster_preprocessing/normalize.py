import os
import rasterio
import numpy as np
import geopandas as gpd


def normalize_raster(input_tif, output_tif):
    print(f"   ➝ Normalizing {os.path.basename(input_tif)} to [0,1]")
    with rasterio.open(input_tif) as src:
        data = src.read(1).astype(float)
        profile = src.profile
        nodata = src.nodata

    mask = (data == nodata) if nodata is not None else np.isnan(data)
    valid_data = data[~mask]

    min_val, max_val = valid_data.min(), valid_data.max()
    norm_data = (data - min_val) / (max_val - min_val)
    norm_data[mask] = nodata if nodata is not None else np.nan

    profile.update(dtype=rasterio.float32)

    with rasterio.open(output_tif, "w", **profile) as dst:
        dst.write(norm_data.astype(rasterio.float32), 1)

    return min_val, max_val


def check_normalized(input_tif):
    print(f"   ➝ Checking normalized min/max values of {os.path.basename(input_tif)}")
    with rasterio.open(input_tif) as src:
        data = src.read(1).astype(float)
        nodata = src.nodata

    mask = (data == nodata) if nodata is not None else np.isnan(data)
    valid_data = data[~mask]
    return valid_data.min(), valid_data.max()
