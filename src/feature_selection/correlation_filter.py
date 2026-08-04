"""Drop highly correlated features from a zone's training point features.

For each pair of features above a correlation threshold, the more
redundant one (higher mean correlation with everything else) is dropped,
repeated until no pair exceeds the threshold.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.feature_selection.feature_columns import exclude_non_predictive_columns
from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.geometry import union_all
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def plot_correlation_heatmap(df: pd.DataFrame, output_path: str | Path, method: str = "pearson") -> None:
    """
    Render and save a lower-triangle correlation heatmap.

    Parameters
    ----------
    df : DataFrame
        Feature table to correlate.
    output_path : str or Path
        Destination image path.
    method : str, optional
        Correlation method passed to ``DataFrame.corr``.
    """
    plt.figure(figsize=(12, 10))
    corr = df.corr(method=method)
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, cmap="coolwarm", annot=True, fmt=".2f", cbar=True, square=True, linewidths=0.5)
    plt.title(f"Correlation heatmap ({method})", fontsize=14)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    logger.info("Correlation heatmap saved at: %s", output_path)


def drop_highly_correlated_features(
    df: pd.DataFrame, threshold: float = 0.9, method: str = "pearson"
) -> tuple[pd.DataFrame, list[str]]:
    """
    Iteratively drop the more redundant feature from each over-threshold correlated pair.

    Parameters
    ----------
    df : DataFrame
        Feature table to filter.
    threshold : float, optional
        Absolute correlation above which a pair is considered redundant.
    method : str, optional
        Correlation method passed to ``DataFrame.corr``.

    Returns
    -------
    tuple[DataFrame, list[str]]
        The filtered feature table and the list of dropped column names.
    """
    corr_matrix = df.corr(method=method).abs()
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    dropped_features = []

    while True:
        max_corr = upper.max().max()
        if pd.isna(max_corr) or max_corr <= threshold:
            break

        max_pair = np.where(upper == max_corr)
        col1 = upper.columns[max_pair[1][0]]
        col2 = upper.index[max_pair[0][0]]

        mean_corr_col1 = corr_matrix[col1].mean()
        mean_corr_col2 = corr_matrix[col2].mean()
        drop_col = col1 if mean_corr_col1 >= mean_corr_col2 else col2

        dropped_features.append(drop_col)
        logger.info("Removing '%s' due to high overall correlation (max pair r = %.2f)", drop_col, max_corr)

        df = df.drop(columns=[drop_col])
        corr_matrix = df.corr(method=method).abs()
        upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))

    return df, dropped_features


def main() -> None:
    """Clip points to a zone, plot their feature correlations, and drop redundant features."""
    parser = argparse.ArgumentParser(description="Filter out highly correlated features for one zone.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "feature_selection")

    zone_shapefile = input("Enter path to zone shapefile to clip: ").strip()
    zone_name = Path(zone_shapefile).stem
    output_dir = Path(config["output_dir"]) / zone_name
    output_dir.mkdir(parents=True, exist_ok=True)

    points_gdf = gpd.read_file(config["points_shapefile"])
    zone_gdf = gpd.read_file(zone_shapefile)

    zone_geometry = union_all(zone_gdf)
    zone_label = zone_gdf["ESZ_NAME"].iloc[0] if "ESZ_NAME" in zone_gdf.columns else config["default_zone_label"]

    points_in_zone = points_gdf[points_gdf.geometry.within(zone_geometry)]
    if len(points_in_zone) == 0:
        raise ValueError("No points inside the zone.")

    feature_cols = [c for c in points_gdf.columns if c not in ["label", "geometry"]]
    X = points_in_zone[feature_cols].copy()
    X = X.fillna(X.median())

    X = exclude_non_predictive_columns(X, config["columns_to_exclude"], config["categorical_prefixes"])
    logger.info("Excluded columns: %s (exact), %s (prefix)", config["columns_to_exclude"], config["categorical_prefixes"])

    heatmap_path = output_dir / f"correlation_heatmap_{zone_label}.png"
    plot_correlation_heatmap(X, heatmap_path, method=config["correlation_method"])

    X_filtered, dropped = drop_highly_correlated_features(
        X, threshold=config["correlation_threshold"], method=config["correlation_method"]
    )
    X_filtered.to_csv(output_dir / f"X_after_corr_{zone_label}.csv", index=False)

    logger.info("Dropped features due to correlation: %s", dropped)


if __name__ == "__main__":
    main()
