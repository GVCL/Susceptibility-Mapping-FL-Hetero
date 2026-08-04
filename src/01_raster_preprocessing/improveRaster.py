##This code is used to depict Nan values in raster files (as it was not visible through code)
## This is code is run on the raw factors (before normalizing and one-hot encoding)
## and after this code NNI.py is run to fill Nan(checkNan.py to check nan)
import rasterio
import numpy as np

###################FOR ONE FILE AT A TIME #############################
# # input_tif = r"./data/factors/raw/Landslide/Raw_Data/tri.tif"
# # output_tif = r"./data/factors/improved/Landslide/Kerala_TRI.tif"

# with rasterio.open(input_tif) as src:
#     data = src.read(1)
#     nodata = src.nodata  # Use the nodata value already stored in the file
#     if nodata is None:
#         raise ValueError("No declared nodata value found in the raster.")

#     # Convert nodata pixels to actual NaN
#     data = np.where(data == nodata, np.nan, data)

#     profile = src.profile
#     profile.update(nodata=nodata)  # Keep the original nodata in metadata

# # Save the raster with nodata converted to NaN
# with rasterio.open(output_tif, "w", **profile) as dst:
#     dst.write(data, 1)

# print(f"✅ Nodata pixels converted to NaN using existing metadata. Saved to: {output_tif}")


########FOR THE WHOLE DATA STRUCTURE#####################
import os
import rasterio
import numpy as np

# Input root folder containing subfolders
input_root = r"./data/factors/raw/Landslide/Raw"

# Output root folder (new folder)
output_root = r"./data/factors/improved/Landslide"

for subfolder in ["ToBeNormalized", "NotToBeNormalized"]:
    input_folder = os.path.join(input_root, subfolder)
    output_folder = os.path.join(output_root, subfolder)
    os.makedirs(output_folder, exist_ok=True)  # create subfolder in output

    for filename in os.listdir(input_folder):
        if filename.lower().endswith(".tif"):
            input_tif = os.path.join(input_folder, filename)
            output_tif = os.path.join(output_folder, filename)

            # Open raster and convert nodata to NaN
            with rasterio.open(input_tif) as src:
                data = src.read(1)
                nodata = src.nodata
                if nodata is None:
                    print(f"⚠️ No nodata value in {filename}, skipping...")
                    continue

                data = np.where(data == nodata, np.nan, data)
                profile = src.profile
                profile.update(nodata=nodata)

            # Save modified raster
            with rasterio.open(output_tif, "w", **profile) as dst:
                dst.write(data, 1)

            print(f"✅ Processed: {filename} -> {output_tif}")
