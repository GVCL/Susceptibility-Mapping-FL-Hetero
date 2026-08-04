## Combining Raster Files from Each Grid to form the Whole ESZ

import os
import glob
import rasterio
from rasterio.merge import merge
from rasterio.plot import show

# Path to your main Grids folder
grids_dir = r"./data/grids/esz4_with_factors"

#Ask whichfolder to use
subfolder_name = input("Enter which Experiment is being performed : ").strip()
# subfolder_name = input("Enter the subfolder name inside each grid to select .tif files (e.g., S3): ").strip()


# Find all .tif files inside subfolders
tif_files = glob.glob(os.path.join(grids_dir, "*", subfolder_name, "*.tif"))
print(f"Found {len(tif_files)} raster files in '{subfolder_name}' folders.")

# Open all rasters
src_files = [rasterio.open(fp) for fp in tif_files]

# Merge (mosaic) them
mosaic, out_transform = merge(src_files)

# Use metadata of the first file as a template
out_meta = src_files[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_transform,
    "nodata": -9999
})

# Save merged raster
out_tif = os.path.join(grids_dir, f"combined_mosaic_{subfolder_name}.tif")
with rasterio.open(out_tif, "w", **out_meta) as dest:
    dest.write(mosaic)

# Close all opened raster files
for src in src_files:
    src.close()

print(f"✅ Combined raster saved at: {out_tif}")
