############POINT-WISE RASTER EXTRACTION#########################
###For every vector point,all raster files were opened one by one, and the corresponding
#raster values were extracted and stored

##This is slow for large data because each raster is repeatedly opened.
####################################################################

import os
import geopandas as gpd
import rasterio
from rasterio.sample import sample_gen
import time
import os, re, numpy as np

start_time=time.time()
# ---------------------- User Inputs ----------------------
vector_shp = r"./data/points/test_area/testArea.shp"               # Path to .shp file
prepared_dataset = r"./data/factors/prepared_dataset/Flood"          # Folder containing factor folders
output_shp = r"./outputs/points_with_factors/points_with_factors_method1.shp"
# ----------------------------------------------------------

gdf = gpd.read_file(vector_shp)

# gather all raster files
rasters = [os.path.join(r, f) for r,_,fs in os.walk(prepared_dataset)
           for f in fs if f.lower().endswith(".tif")]

def cname(p):
    # remove extension and Kerala_ prefix
    n = os.path.splitext(os.path.basename(p))[0].replace("Kerala_", "")
    # if categorical (contains "_cat"), split only once
    if "_cat" in n:
        base, num = n.split("_cat", 1)  # 1 means split only at first occurrence
        return base + num               # e.g., Litho_cat0 -> Litho0
    return n


vals = {cname(r):[] for r in rasters}

for _, row in gdf.iterrows():
    pt = [(row.geometry.x, row.geometry.y)]
    for r in rasters:
        print(repr(os.path.basename(r)))
        with rasterio.open(r) as src:
            for v in src.sample(pt):
                vals[cname(r)].append(v[0] if v[0]!=src.nodata else np.nan)


for k,v in vals.items(): gdf[k] = v
gdf.to_file(output_shp)
print("✅ Saved:", output_shp)
print(f"\n⏱️ Total execution time: {time.time() - start_time:.2f} seconds")
