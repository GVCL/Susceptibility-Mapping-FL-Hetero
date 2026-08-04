## This code is used to add factrors in Inventory Points

############ RASTER-WISE POINT EXTRACTION #########################
## each raster file was opened once, and the values for all vector points were
##extracted together in a single operation

##This method is faster

#########################################################################


import os, re, numpy as np
import geopandas as gpd, rasterio
import time

start_time=time.time()


vector_shp = r"./data/points/merged/MergedLandslideNonLandslidePoints.shp"
prepared_dataset = r"./data/factors/prepared_dataset/Flood"
output_shp = r"./outputs/points_with_factors/mergedPoints_AddedFactors.shp"
# ----------------------------------------------------------

gdf = gpd.read_file(vector_shp)
coords = [(g.x, g.y) for g in gdf.geometry]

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

for r in rasters:
    with rasterio.open(r) as src:
        gdf[cname(r)] = [v[0] if v[0]!=src.nodata else np.nan
                         for v in src.sample(coords)]
    print("Added:", cname(r))

from NNIAfterNorm import fill_nulls_nearest_euclidean_gdf
fill_nulls_nearest_euclidean_gdf(gdf)

gdf.to_file(output_shp)
print("✅ Saved:", output_shp)
print(f"\n⏱️ Total execution time: {time.time() - start_time:.2f} seconds")
