## This file is used to normalize and one-hot encode factors
## After Nan Values have been filled this code is run
## Uses checkNan.py file, normalize.py file and oneHotEncoding.py files
## INPUT:
##    input_folder
    # |-ToBeNormalized
    #     |-.input_tif1
    #     |-input_tif2
    # |-NotToBeNormalized
    #     |-input_tif1
## OUTPUT:
##     output_folder
    ##     |- Factor
    ##      |-Factor.shp
import os
from pathlib import Path
from oneHotEncoding import one_hot_encode_folder
from normalize import normalize_raster, check_normalized
from checkNan import check_nan_pixels

# =============================
# User Inputs
# =============================

##Raw data folder where all rasters are kept
base_dir = r"./data/factors/nan_filled/Landslide"       # <-- 🔹 Change this to your Raw_Data path
## Where the output should be saved
output_base = r"./data/factors/prepared_dataset/Landslide"  # <-- 🔹 Change this to desired output path
##Shapefile ot check Nan
shapefile_path = r"./data/boundary/Kerala_Boundary_32643.shp"

to_normalize_dir = os.path.join(base_dir, "ToBeNormalized")
not_to_normalize_dir = os.path.join(base_dir, "NotToBeNormalized")




# =============================
# Create output folder
# =============================
Path(output_base).mkdir(parents=True, exist_ok=True)

# =============================
# 1️⃣ Normalize and check NaN
# =============================
print("\n🔄 Normalizing rasters in 'ToBeNormalized'...\n")
for file in os.listdir(to_normalize_dir):
    if file.lower().endswith(".tif"):
        input_tif = os.path.join(to_normalize_dir, file)
        folder_name = Path(file).stem     # e.g., Kerala_Aspect
        out_dir = os.path.join(output_base, folder_name)
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        output_tif = os.path.join(out_dir, file)
        print(f"➡️ Normalizing: {file}")
        min_val, max_val = normalize_raster(input_tif, output_tif)
        print(f"   ✔ Normalization range: min={min_val}, max={max_val}")

        print(f"   ✔ Checking normalized raster: {file}")
        norm_min, norm_max = check_normalized(output_tif)
        print(f"   ✔ After normalization: min={norm_min}, max={norm_max}")               # call from normalize.py

        print(f"   ⚠️ Checking NaN pixels: {file}")
        check_nan_pixels(output_tif, shapefile_path)  # call from checkNan.py

# =============================
# 2️⃣ One-Hot Encoding Placeholder
# =============================
print("\n🔄 Preparing for One-Hot Encoding in 'NotToBeNormalized'...\n")
for file in os.listdir(not_to_normalize_dir):
    if file.lower().endswith(".tif"):
        input_tif = os.path.join(not_to_normalize_dir, file)
        folder_name = Path(file).stem
        out_dir = os.path.join(output_base, folder_name)
        Path(out_dir).mkdir(parents=True, exist_ok=True)

        # Placeholder – will call your OneHotEncoding.py function later
        print(f"⚡ [WAITING] One-Hot Encoding will be applied to: {file}")
        # Example usage once ready:
        one_hot_encode_folder(not_to_normalize_dir, output_base)

print("\n✅ Processing complete. Normalized files saved in Prepared_Dataset.")
