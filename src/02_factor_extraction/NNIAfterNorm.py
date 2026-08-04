### AFTER FACTORS ARE ADDED , FILLING MISSING VALUES using NNI ############


import numpy as np
from scipy.spatial import cKDTree
import geopandas as gpd

def fill_nulls_cKDTree_gdf(gdf):
    """
    Fast nearest-neighbor filling of NaNs in numeric columns
    using cKDTree. Works directly on a GeoDataFrame."""
    factor_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
    coords = np.array([[geom.x, geom.y] for geom in gdf.geometry])

    for field in factor_cols:
        null_mask  = gdf[field].isna()
        valid_mask = ~null_mask
        n_null = null_mask.sum()
        print(f"Processing field: {field} → {n_null} nulls")
        if n_null == 0:
            continue

        # Build KD-Tree for valid points
        tree = cKDTree(coords[valid_mask])
        # Query all null points at once
        _, idx = tree.query(coords[null_mask], k=1)
        gdf.loc[null_mask, field] = gdf.loc[valid_mask, field].values[idx]

    return gdf



#################################EUCLIDEAN##########################
# import geopandas as gpd
# import numpy as np

# def fill_nulls_nearest_euclidean_gdf(gdf):
#     factor_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
#     coords = np.array([[geom.x, geom.y] for geom in gdf.geometry])

#     # Loop over each numeric fieldclear
#     for field in factor_cols:
#         null_mask = gdf[field].isna()
#         valid_mask = ~null_mask
#         print(f"Processing field: {field} → {null_mask.sum()} nulls")

#         valid_coords = coords[valid_mask]
#         valid_values = gdf.loc[valid_mask, field].values
#         for idx in gdf[null_mask].index:
#             dists = np.linalg.norm(valid_coords - coords[idx], axis=1)
#             gdf.at[idx, field] = valid_values[np.argmin(dists)]

#     print(f"Filled null values for field: {field}")

#     return gdf


# def fill_nulls_nearest_euclidean(shapefile, output_shapefile):
#     # Load shapefile
#     gdf = gpd.read_file(shapefile)

#     # Detect numeric factor columns (excluding geometry)
#     factor_cols = gdf.select_dtypes(include=[np.number]).columns.tolist()
#     print("Detected numeric factor columns:", factor_cols)

#     # Prepare coordinates array for all points
#     coords = np.array([[geom.x, geom.y] for geom in gdf.geometry])

#     # Loop over each numeric field
#     for field in factor_cols:
#         null_mask = gdf[field].isna()
#         valid_mask = ~null_mask
#         print(f"Processing field: {field} → {null_mask.sum()} nulls")

#         valid_coords = coords[valid_mask]
#         valid_values = gdf.loc[valid_mask, field].values
#         valid_indices = gdf.loc[valid_mask].index.values

#         # Fill nulls
#         for idx in gdf[null_mask].index:
#             point_coord = coords[idx]

#             # Compute Euclidean distances to all valid points
#             distances = np.linalg.norm(valid_coords - point_coord, axis=1)
#             nearest_idx = np.argmin(distances)

#             # Fill the value and record source
#             gdf.at[idx, field] = valid_values[nearest_idx]

#         print(f"Filled null values for field: {field}")

#     # Save the filled shapefile
#     gdf.to_file(output_shapefile)
#     print(f"All nulls filled → {output_shapefile}")
