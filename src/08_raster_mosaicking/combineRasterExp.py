## Combining Raster files to give the Whole Kerala Map

import os
import rasterio
from rasterio.merge import merge
import glob

# ---------------------- User Inputs ----------------------
base_dir = r"./outputs/rasters_grids_combined"  # change this to your base directory
# ---------------------------------------------------------

# Step 1: Show all subfolders
subfolders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]
print("\nAvailable folders:")
for i, f in enumerate(subfolders):
    print(f"[{i}] {f}")

# Step 2: User selects folders
sel = input("\nEnter folder numbers to include (comma separated): ")
indices = [int(x.strip()) for x in sel.split(",") if x.strip().isdigit()]
selected_folders = [subfolders[i] for i in indices]

print("\n✅ Selected:", selected_folders)

# Step 3: Ask user for search keyword
keyword = input("\nEnter keyword to search in filenames (e.g., S4): ").strip()

# Step 4: Collect all matching .tif files
tif_files = []
for folder in selected_folders:
    folder_path = os.path.join(base_dir, folder)
    tif_files.extend(glob.glob(os.path.join(folder_path, f"*{keyword}*.tif")))

if not tif_files:
    print(f"\n❌ No .tif files found with keyword '{keyword}' in selected folders.")
    exit()

print(f"\nFound {len(tif_files)} raster(s) with keyword '{keyword}':")
for f in tif_files:
    print(" -", os.path.basename(f))

# Step 5: Ask user for output folder
output_base = input("\nEnter output folder path where merged raster should be saved: ").strip()
if not output_base:
    print("❌ No output folder provided. Exiting.")
    exit()

os.makedirs(output_base, exist_ok=True)

# Step 6: Merge rasters
src_files_to_mosaic = [rasterio.open(fp) for fp in tif_files]
mosaic, out_trans = merge(src_files_to_mosaic)

# Copy metadata
out_meta = src_files_to_mosaic[0].meta.copy()
out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_trans,
    "compress": "lzw"
})

# Step 7: Save merged raster
out_fp = os.path.join(output_base, f"merged_{keyword}.tif")

with rasterio.open(out_fp, "w", **out_meta) as dest:
    dest.write(mosaic)

# Close all opened datasets
for src in src_files_to_mosaic:
    src.close()

print(f"\n✅ Merged raster saved at: {out_fp}")
