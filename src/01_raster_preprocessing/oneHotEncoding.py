import os
import numpy as np
import rasterio

def one_hot_encode_folder(input_folder: str, output_base: str) -> None:
    """
    Perform One-Hot Encoding for every .tif raster in a folder.

    Parameters
    ----------
    input_folder : str
        Path to the folder containing raster files to encode.
    output_base : str
        Path where the one-hot encoded folders will be saved.
    """
    os.makedirs(output_base, exist_ok=True)

    for fname in os.listdir(input_folder):
        if fname.lower().endswith(".tif"):
            in_path = os.path.join(input_folder, fname)
            factor_name = os.path.splitext(fname)[0]  # e.g., Kerala_Lithology
            print(f"Processing: {fname}")

            # Create a subfolder for this factor
            out_folder = os.path.join(output_base, factor_name)
            os.makedirs(out_folder, exist_ok=True)

            with rasterio.open(in_path) as src:
                data = src.read(1)
                meta = src.meta.copy()
                nodata = src.nodata

                # Find unique valid categories
                if np.issubdtype(data.dtype, np.floating):
                    unique_vals = np.unique(data[~np.isnan(data)])
                else:
                    unique_vals = np.unique(data[data != nodata])

                print(f"  Unique categories: {unique_vals}")

                # Create binary raster for each category
                for val in unique_vals:
                    if nodata is not None and val == nodata:
                        continue

                    out_data = (data == val).astype(np.uint8)
                    meta.update({
                        "dtype": "uint8",
                        "count": 1,
                        "nodata": 100  # valid nodata for uint8
                    })

                    # File name = original raster name + category
                    out_name = f"{factor_name}_cat{int(val)}.tif"
                    out_path = os.path.join(out_folder, out_name)

                    with rasterio.open(out_path, "w", **meta) as dst:
                        dst.write(out_data, 1)

            print(f"  ➡️ Saved one-hot rasters for {fname} in folder {out_folder}\n")
