"""Select balanced grid clusters within a zone for train/test experiment design.

Grid cells are scored on two criteria: how balanced their positive/negative
label counts are, and how many labeled points they contain relative to the
best available cluster. Clusters can be single, non-contiguous grid cells or
groups of mutually touching (edge- or corner-adjacent) cells.
"""

from __future__ import annotations

import argparse
import itertools
import logging
from collections.abc import Iterator
from pathlib import Path

import geopandas as gpd

from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)

# (grid_ids, positive_count, negative_count, area_ratio, score)
ClusterResult = tuple[tuple[int, ...], float, float, float, float]


def compute_grid_overlap(grids: gpd.GeoDataFrame, zone_geometry, min_area_ratio: float = 0.5) -> gpd.GeoDataFrame:
    """Return grid cells whose overlap with ``zone_geometry`` exceeds ``min_area_ratio``."""
    grids = grids.copy()
    grids["overlap_area"] = grids.geometry.intersection(zone_geometry).area
    grids["area_ratio"] = grids["overlap_area"] / grids.geometry.area
    return grids[grids["area_ratio"] > min_area_ratio]


def build_adjacency(candidate_grids: gpd.GeoDataFrame) -> dict[int, set[int]]:
    """Build an any-touch (edge- or corner-adjacent) neighbor map for candidate grid cells."""
    neighbors: dict[int, set[int]] = {i: set() for i in candidate_grids.index}
    for i, j in itertools.combinations(candidate_grids.index, 2):
        intersection = candidate_grids.loc[i].geometry.intersection(candidate_grids.loc[j].geometry)
        if not intersection.is_empty:
            neighbors[i].add(j)
            neighbors[j].add(i)
    return neighbors


def score_candidate(
    positive_count: float,
    negative_count: float,
    max_total_points: float,
    balance_weight: float,
    volume_weight: float,
) -> float:
    """Blend class-balance ratio and point-volume ratio into a single selection score."""
    total_points = positive_count + negative_count
    if max(positive_count, negative_count) == 0:
        balance_ratio = 0.0
    else:
        balance_ratio = min(positive_count, negative_count) / max(positive_count, negative_count)
    volume_ratio = total_points / max_total_points if max_total_points > 0 else 0.0
    return balance_weight * balance_ratio + volume_weight * volume_ratio


def select_single_grid_clusters(
    candidate_grids: gpd.GeoDataFrame,
    neighbors: dict[int, set[int]],
    cluster_count: int,
    balance_weight: float,
    volume_weight: float,
) -> list[ClusterResult]:
    """Greedily select the top-scoring, mutually non-adjacent single grid cells."""
    candidate_grids = candidate_grids.copy()
    candidate_grids["total_points"] = candidate_grids["positive_count"] + candidate_grids["negative_count"]
    max_total_points = candidate_grids["total_points"].max()

    candidate_grids["score"] = candidate_grids.apply(
        lambda row: score_candidate(
            row["positive_count"], row["negative_count"], max_total_points, balance_weight, volume_weight
        ),
        axis=1,
    )
    candidate_grids = candidate_grids.sort_values("score", ascending=False)

    selected: list[ClusterResult] = []
    used: set[int] = set()
    for idx, row in candidate_grids.iterrows():
        if not any(idx in neighbors[u] or idx == u for u in used):
            selected.append(((idx,), row["positive_count"], row["negative_count"], row["area_ratio"], row["score"]))
            used.add(idx)
        if len(selected) == cluster_count:
            break
    return selected


def find_contiguous_groups(neighbors: dict[int, set[int]], group_size: int) -> list[list[int]]:
    """Depth-first search for every set of ``group_size`` mutually contiguous grid cells."""

    def dfs(path: list[int], visited: set[int]) -> Iterator[list[int]]:
        if len(path) == group_size:
            yield path
        else:
            for neighbor in neighbors[path[-1]]:
                if neighbor not in visited:
                    yield from dfs(path + [neighbor], visited | {neighbor})

    all_groups: list[list[int]] = []
    for node in neighbors:
        all_groups.extend(dfs([node], {node}))
    return all_groups


def select_contiguous_clusters(
    candidate_grids: gpd.GeoDataFrame,
    neighbors: dict[int, set[int]],
    group_size: int,
    cluster_count: int,
    balance_weight: float,
    volume_weight: float,
) -> list[ClusterResult]:
    """Greedily select the top-scoring, mutually non-adjacent contiguous grid-cell groups."""
    all_groups = find_contiguous_groups(neighbors, group_size)
    if not all_groups:
        return []

    max_total_points = max(
        candidate_grids.loc[group, "positive_count"].sum() + candidate_grids.loc[group, "negative_count"].sum()
        for group in all_groups
    )

    def group_score(group: list[int]) -> float:
        total_positive = candidate_grids.loc[group, "positive_count"].sum()
        total_negative = candidate_grids.loc[group, "negative_count"].sum()
        return score_candidate(total_positive, total_negative, max_total_points, balance_weight, volume_weight)

    scored_groups = [
        (
            tuple(group),
            candidate_grids.loc[group, "positive_count"].sum(),
            candidate_grids.loc[group, "negative_count"].sum(),
            candidate_grids.loc[group, "area_ratio"].sum(),
            group_score(group),
        )
        for group in all_groups
    ]
    scored_groups.sort(key=lambda result: result[4], reverse=True)

    selected: list[ClusterResult] = []
    used: set[int] = set()
    for group, positive, negative, area, score in scored_groups:
        if not any(u in neighbors[grid] or u == grid for grid in group for u in used):
            selected.append((group, positive, negative, area, score))
            used.update(group)
        if len(selected) == cluster_count:
            break
    return selected


def select_balanced_clusters(
    grids: gpd.GeoDataFrame,
    points: gpd.GeoDataFrame,
    zones: gpd.GeoDataFrame,
    zone_name: str,
    cluster_count: int,
    grids_per_cluster: int,
    balance_weight: float = 0.5,
    volume_weight: float = 0.5,
    min_area_ratio: float = 0.5,
) -> tuple[list[ClusterResult], gpd.GeoDataFrame]:
    """
    Select balanced grid clusters (single cells or contiguous groups) across one or more zones.

    Parameters
    ----------
    grids : GeoDataFrame
        Grid cell polygons, indexed consistently with their geometry.
    points : GeoDataFrame
        Labeled points with a binary ``label`` column, used to score grids by
        class balance and volume.
    zones : GeoDataFrame
        One or more zone polygons to select clusters within.
    zone_name : str
        Name of the zone, used only for logging.
    cluster_count : int
        Number of clusters to select per zone.
    grids_per_cluster : int
        Number of grid cells per cluster. ``1`` selects non-contiguous single
        cells; any larger value searches for contiguous groups of that size.
    balance_weight : float, optional
        Weight given to class-balance ratio in the selection score.
    volume_weight : float, optional
        Weight given to point-volume ratio in the selection score.
    min_area_ratio : float, optional
        Minimum fraction of a grid cell's area that must overlap a zone for
        the cell to be considered part of that zone.

    Returns
    -------
    tuple[list[ClusterResult], GeoDataFrame]
        The scored cluster results, and the grid cells they cover.
    """
    grids = grids.to_crs(zones.crs)
    points = points.to_crs(zones.crs)

    joined = gpd.sjoin(points, grids, how="left", predicate="within")
    positive_counts = joined[joined["label"] == 1].groupby("index_right").size()
    negative_counts = joined[joined["label"] == 0].groupby("index_right").size()

    grids = grids.copy()
    grids["positive_count"] = grids.index.map(positive_counts).fillna(0)
    grids["negative_count"] = grids.index.map(negative_counts).fillna(0)

    results: list[ClusterResult] = []
    for _, zone in zones.iterrows():
        candidate_grids = compute_grid_overlap(grids, zone.geometry, min_area_ratio)
        if candidate_grids.empty:
            logger.info("No grids found mostly inside %s", zone_name)
            continue

        neighbors = build_adjacency(candidate_grids)
        if grids_per_cluster == 1:
            selected = select_single_grid_clusters(candidate_grids, neighbors, cluster_count, balance_weight, volume_weight)
        else:
            selected = select_contiguous_clusters(
                candidate_grids, neighbors, grids_per_cluster, cluster_count, balance_weight, volume_weight
            )
        results.extend(selected)

    selected_indices = list(set(itertools.chain.from_iterable(group for group, *_ in results)))
    selected_grids = grids.loc[selected_indices]
    return results, selected_grids


def main() -> None:
    """Interactively select grid clusters for one zone and save them to a shapefile."""
    parser = argparse.ArgumentParser(description="Select balanced grid clusters within a zone.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "partitioning")

    zone_name = input("Enter the shapefile name to select grids from: ")
    cluster_count = int(input("Enter total number of clusters to select: "))
    grids_per_cluster = int(input("Enter number of contiguous grids in each cluster: "))
    experiment_name = input("Enter the experiment name: ")  # used as the output subfolder

    zone_folder = Path(config["zone_root"]) / zone_name
    zone_shapefiles = list(zone_folder.glob("*.shp"))
    if not zone_shapefiles:
        raise FileNotFoundError(f"No shapefile found in {zone_folder}")

    grids = gpd.read_file(config["grid_shapefile"])
    points = gpd.read_file(config["points_shapefile"])
    zones = gpd.read_file(zone_shapefiles[0])

    results, selected_grids = select_balanced_clusters(
        grids,
        points,
        zones,
        zone_name,
        cluster_count,
        grids_per_cluster,
        balance_weight=config["balance_weight"],
        volume_weight=config["volume_weight"],
    )

    logger.info("Top %d groups in %s:", cluster_count, zone_name)
    for group, positive, negative, area, score in results:
        logger.info("Group: %s, Positive: %s, Negative: %s, Area: %.2f, Score: %.2f", group, positive, negative, area, score)

    output_dir = Path(config["output_dir"]) / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{zone_name}_selected_groups(noVertexEdge).shp"
    selected_grids.to_file(output_file)
    logger.info("Output saved to %s", output_file)


if __name__ == "__main__":
    main()
