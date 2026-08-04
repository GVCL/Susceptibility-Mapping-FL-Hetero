"""Drop multicollinear features from a zone's correlation-filtered dataset using VIF.

Reads the output of :mod:`src.feature_selection.correlation_filter` and
iteratively removes the feature with the highest Variance Inflation Factor
until every remaining feature is below the configured threshold.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from statsmodels.stats.outliers_influence import variance_inflation_factor

from src.feature_selection.feature_columns import exclude_non_predictive_columns
from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.geometry import union_all
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def compute_vif(X: pd.DataFrame) -> pd.DataFrame:
    """
    Compute the Variance Inflation Factor for every numeric, non-constant column.

    Parameters
    ----------
    X : DataFrame
        Feature table (may include non-numeric columns, which are ignored).

    Returns
    -------
    DataFrame
        Columns ``feature`` and ``VIF``.
    """
    X_num = X.select_dtypes(include=[np.number])
    X_num = X_num.loc[:, X_num.var() != 0]
    X_num = X_num.replace([np.inf, -np.inf], np.nan)
    X_num = X_num.fillna(X_num.median())

    vif_values = []
    for i in range(X_num.shape[1]):
        try:
            vif_values.append(variance_inflation_factor(X_num.values, i))
        except Exception as exc:
            logger.warning("VIF failed for %s: %s", X_num.columns[i], exc)
            vif_values.append(np.nan)

    return pd.DataFrame({"feature": X_num.columns, "VIF": vif_values})


def drop_high_vif_features(X: pd.DataFrame, threshold: float = 10.0) -> tuple[pd.DataFrame, list[dict]]:
    """
    Iteratively drop the highest-VIF feature until all remaining features are below the threshold.

    Parameters
    ----------
    X : DataFrame
        Feature table to filter.
    threshold : float, optional
        Maximum acceptable VIF.

    Returns
    -------
    tuple[DataFrame, list[dict]]
        The filtered feature table and a log of ``{"feature", "VIF"}`` removals.
    """
    X_proc = X.copy()
    removal_log = []

    while True:
        vif_df = compute_vif(X_proc)
        if vif_df.shape[0] == 0:
            break

        max_vif = vif_df["VIF"].max()
        if pd.isna(max_vif) or max_vif <= threshold:
            break

        worst_row = vif_df.sort_values("VIF", ascending=False).iloc[0]
        drop_col, drop_vif = worst_row["feature"], worst_row["VIF"]

        logger.info("Removing %s (VIF=%.2f)", drop_col, drop_vif)
        removal_log.append({"feature": drop_col, "VIF": drop_vif})
        X_proc = X_proc.drop(columns=[drop_col])

    return X_proc, removal_log


def main() -> None:
    """Load a zone's correlation-filtered features and drop high-VIF ones."""
    parser = argparse.ArgumentParser(description="Filter out high-VIF features for one zone.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "feature_selection")
    zone_label_default = config["default_zone_label"]

    zone_shapefile = input("Enter path to zone shapefile to clip: ").strip()
    zone_name = Path(zone_shapefile).stem
    output_dir = Path(config["output_dir"]) / zone_name
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Output directory: %s", output_dir)

    corr_features_csv = output_dir / f"X_after_corr_{zone_label_default}.csv"
    logger.info("Using correlation-filtered features CSV: %s", corr_features_csv)

    points_gdf = gpd.read_file(config["points_shapefile"])
    zone_gdf = gpd.read_file(zone_shapefile)

    zone_geometry = union_all(zone_gdf)
    zone_label = zone_gdf["ESZ_NAME"].iloc[0] if "ESZ_NAME" in zone_gdf.columns else zone_label_default

    points_in_zone = points_gdf[points_gdf.geometry.within(zone_geometry)]
    if len(points_in_zone) == 0:
        raise ValueError("No points inside the zone.")

    X_corr = pd.read_csv(corr_features_csv)
    X_corr = exclude_non_predictive_columns(X_corr, config["columns_to_exclude"], config["categorical_prefixes"])
    logger.info("Excluded exact columns: %s", config["columns_to_exclude"])
    logger.info("Excluded prefixed columns: %s", config["categorical_prefixes"])

    all_vif_df = compute_vif(X_corr)
    all_vif_df.sort_values(by="VIF", ascending=False).to_csv(
        output_dir / f"vif_all_features_{zone_label}.csv", index=False
    )

    X_vif, vif_removal_log = drop_high_vif_features(X_corr, threshold=config["vif_threshold"])

    final_vif_df = compute_vif(X_vif)
    final_vif_df.sort_values(by="VIF", ascending=False).to_csv(
        output_dir / f"final_vif_values_{zone_label}.csv", index=False
    )

    filtered_csv = output_dir / f"X_after_vif_{zone_label}.csv"
    X_vif.to_csv(filtered_csv, index=False)

    removal_log_csv = output_dir / f"vif_removal_log_{zone_label}.csv"
    pd.DataFrame(vif_removal_log).to_csv(removal_log_csv, index=False)

    logger.info("Features removed due to high VIF:")
    if vif_removal_log:
        for entry in vif_removal_log:
            logger.info("  %s (VIF=%.2f)", entry["feature"], entry["VIF"])
    else:
        logger.info("  None removed (all below threshold)")

    logger.info("Filtered feature dataset saved to: %s", filtered_csv)
    logger.info("Removal log saved to: %s", removal_log_csv)


if __name__ == "__main__":
    main()
