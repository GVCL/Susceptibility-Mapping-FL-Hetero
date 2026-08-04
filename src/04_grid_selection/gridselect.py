## Code for Grid Selection

import geopandas as gpd
import itertools
import os

# ==== User Inputs ====
base_folder = r"./data/esz_zones"
grid_file = r"./data/grids/grids15x15.shp"
points_file = r"./outputs/points_with_factors/mergedPoints_AddedFactors.shp"

esz_name = input("Enter the shape file name to select grids from: ")
total_pairs = int(input("Enter total number of clusters to select: "))
grids_in_pair = int(input("Enter number of contiguous grids in each cluster: "))
exp_name=input("Enter the exp. name: ") ##Folder Name

alpha, beta = 0.5, 0.5  # weights for balance vs total points

# ==== Load Data ====
esz_folder_path = os.path.join(base_folder, esz_name)
esz_shapefiles = [f for f in os.listdir(esz_folder_path) if f.endswith(".shp")]
if not esz_shapefiles:
    raise FileNotFoundError(f"No shapefile found in {esz_folder_path}")
esz_file = os.path.join(esz_folder_path, esz_shapefiles[0])

grids = gpd.read_file(grid_file)
points = gpd.read_file(points_file)
esz = gpd.read_file(esz_file)

# Ensure same CRS
grids = grids.to_crs(esz.crs)
points = points.to_crs(esz.crs)

# ==== Count Flooded & Non-Flooded Points ====
join = gpd.sjoin(points, grids, how="left", predicate="within")
flooded_counts = join[join["label"] == 1].groupby("index_right").size()
nonflooded_counts = join[join["label"] == 0].groupby("index_right").size()

grids["flooded_count"] = grids.index.map(flooded_counts).fillna(0)
grids["nonflooded_count"] = grids.index.map(nonflooded_counts).fillna(0)

# ==== Process ESZ ====
results = []

for _, esz_zone in esz.iterrows():
    grids["overlap_area"] = grids.geometry.intersection(esz_zone.geometry).area
    grids["area_ratio"] = grids["overlap_area"] / grids.geometry.area
    esz_grids = grids[grids["area_ratio"] > 0.5]

    if esz_grids.empty:
        print(f"No grids found mostly inside {esz_name}")
        continue

    # # Neighbor dictionary (edge-touch only)
    # neighbors = {i: set() for i in esz_grids.index}
    # for i, j in itertools.combinations(esz_grids.index, 2):
    #     if esz_grids.loc[i].geometry.intersection(esz_grids.loc[j].geometry).length > 0:
    #         neighbors[i].add(j)
    #         neighbors[j].add(i)

    # # Edge and corner touch
    neighbors = {i: set() for i in esz_grids.index}
    for i, j in itertools.combinations(esz_grids.index, 2):
        inter = esz_grids.loc[i].geometry.intersection(esz_grids.loc[j].geometry)
        if not inter.is_empty:
            # ✅ Any touch counts as adjacency (edges or corners)
            neighbors[i].add(j)
            neighbors[j].add(i)

    # === CASE 1: Non-contiguous single grids ===
    if grids_in_pair == 1:
        esz_grids["total_points"] = esz_grids["flooded_count"] + esz_grids["nonflooded_count"]
        max_total_points = esz_grids["total_points"].max()

        def score_func(row):
            flooded = row["flooded_count"]
            nonflooded = row["nonflooded_count"]
            total_points = flooded + nonflooded
            if max(flooded, nonflooded) == 0:
                ratio = 0
            else:
                ratio = min(flooded, nonflooded) / max(flooded, nonflooded)
            return alpha * ratio + beta * (total_points / max_total_points if max_total_points > 0 else 0)

        esz_grids["score"] = esz_grids.apply(score_func, axis=1)
        esz_grids = esz_grids.sort_values("score", ascending=False)

        selected = []
        used = set()

        for idx, row in esz_grids.iterrows():
            if not any(idx in neighbors[u] or idx == u for u in used):
                selected.append((tuple([idx]), row["flooded_count"], row["nonflooded_count"], row["area_ratio"], row["score"]))
                used.add(idx)
            if len(selected) == total_pairs:
                break

        results.extend(selected)

    # === CASE 2: Contiguous groups of grids ===
    else:
        # DFS to find contiguous sets
        all_groups = []
        def dfs(start, size, visited):
            if len(start) == size:
                yield start
            else:
                for n in neighbors[start[-1]]:
                    if n not in visited:
                        yield from dfs(start + [n], size, visited | {n})

        for node in neighbors:
            all_groups.extend(dfs([node], grids_in_pair, {node}))

        if not all_groups:
            continue

        max_total_points = max(
            (esz_grids.loc[group, "flooded_count"].sum() + esz_grids.loc[group, "nonflooded_count"].sum())
            for group in all_groups
        )

        def group_score(group):
            total_flooded = esz_grids.loc[group, "flooded_count"].sum()
            total_nonflooded = esz_grids.loc[group, "nonflooded_count"].sum()
            total_points = total_flooded + total_nonflooded
            if max(total_flooded, total_nonflooded) == 0:
                ratio = 0
            else:
                ratio = min(total_flooded, total_nonflooded) / max(total_flooded, total_nonflooded)
            return alpha * ratio + beta * (total_points / max_total_points if max_total_points > 0 else 0)

        scored_groups = [(tuple(g),
                          esz_grids.loc[g, "flooded_count"].sum(),
                          esz_grids.loc[g, "nonflooded_count"].sum(),
                          esz_grids.loc[g, "area_ratio"].sum(),
                          group_score(g)) for g in all_groups]

        scored_groups.sort(key=lambda x: x[4], reverse=True)

        selected = []
        used = set()

        # === Select top groups ensuring inter-group non-contiguity ===
        for g, f, nf, area, score in scored_groups:
            # Check if any grid in this group touches grids in already selected groups
            if not any(u in neighbors[grid] or u == grid for grid in g for u in used):
                selected.append((g, f, nf, area, score))
                used.update(g)
            if len(selected) == total_pairs:
                break

        results.extend(selected)

# ==== Save Results ====
print(f"\nTop {total_pairs} Groups in {esz_name}:")
for pair, f, nf, area, score in results:
    print(f"Group: {pair}, Flooded: {f}, Non-Flooded: {nf}, Area: {area:.2f}, Score: {score:.2f}")

# Get final grids
selected_indices = list(set(itertools.chain.from_iterable([p for p, _, _, _, _ in results])))
selected_grids = grids.loc[selected_indices]

# Save to shapefile
output_dir = os.path.join("./outputs/selected_grids", exp_name)
os.makedirs(output_dir, exist_ok=True)
output_file = os.path.join(output_dir, f"{esz_name}_selected_groups(noVertexEdge).shp")
selected_grids.to_file(output_file)
print(f"\nOutput saved to {output_file}")
