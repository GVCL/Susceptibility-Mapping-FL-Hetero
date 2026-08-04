"""Rank a zone's VIF-filtered features by gradient-boosted importance and group them.

Reads the output of :mod:`src.feature_selection.vif_filter`, ranks the
remaining (plus re-attached categorical) features by XGBoost feature
importance, then rolls individual features up into named factor groups.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

from src.feature_selection.feature_columns import select_prefixed_columns
from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.geometry import union_all
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def coerce_numeric_features(X: pd.DataFrame) -> pd.DataFrame:
    """Coerce every column to numeric, filling unparseable/missing values with the column median."""
    X = X.copy()
    X = X.apply(pd.to_numeric, errors="coerce")
    return X.fillna(X.median())


def infer_feature_group(column: str) -> str:
    """
    Map a feature column name to its named factor group, for aggregating importance scores.

    Falls back to the column name itself when no group prefix/keyword matches.
    """
    column_lower = column.lower()

    if column.startswith("Litho"):
        return "Lithology"
    if column.startswith("SoilType"):
        return "SoilType"
    if "lulc" in column_lower or column.startswith("cat"):
        return "LULC"
    if column_lower.startswith("flow"):
        return "Flow"
    if column_lower.startswith("slope"):
        return "Slope"
    if column_lower.startswith("elev"):
        return "Elevation"
    if column_lower.startswith("precip") or column_lower.startswith("rain"):
        return "Rainfall"
    if "curv" in column_lower:
        return "Curvature"
    return column


def select_top_features_by_importance(X: pd.DataFrame, y: pd.Series, top_n: int) -> tuple[list[str], np.ndarray]:
    """
    Rank features by XGBoost feature importance and return the top ``top_n``.

    Parameters
    ----------
    X : DataFrame
        Feature table.
    y : Series
        Binary target labels.
    top_n : int
        Number of top-ranked features to return.

    Returns
    -------
    tuple[list[str], np.ndarray]
        Selected feature names and their importance scores, both sorted
        descending by importance.
    """
    model = XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.05,
        random_state=42,
        n_jobs=-1,
        eval_metric="logloss",
    )

    X = coerce_numeric_features(X)
    model.fit(X, y)
    importances = model.feature_importances_

    order = np.argsort(importances)[::-1]
    selected = X.columns[order][:top_n].tolist()
    scores = importances[order][:top_n]
    return selected, scores


def main() -> None:
    """Rank a zone's VIF-filtered features by importance and save top features and groups."""
    parser = argparse.ArgumentParser(description="Rank and group features by importance for one zone.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "feature_selection")
    zone_label_default = config["default_zone_label"]

    zone_shapefile = input("Enter path to zone shapefile: ").strip()
    zone_name = Path(zone_shapefile).stem
    output_dir = Path(config["output_dir"]) / zone_name
    output_dir.mkdir(parents=True, exist_ok=True)
    logger.info("Using output directory: %s", output_dir)

    vif_features_csv = output_dir / f"X_after_vif_{zone_label_default}.csv"
    logger.info("Using VIF-filtered features CSV: %s", vif_features_csv)
    X = pd.read_csv(vif_features_csv)

    points = gpd.read_file(config["points_shapefile"])
    zone_gdf = gpd.read_file(zone_shapefile)
    zone_geometry = union_all(zone_gdf)

    points_in_zone = points[points.geometry.within(zone_geometry)]
    y = points_in_zone["label"].reset_index(drop=True)

    if len(X) != len(y):
        raise ValueError(
            f"Row mismatch: X has {len(X)} rows but clipped labels have {len(y)} rows. "
            f"This means {vif_features_csv.name} was not generated from the same clipped points."
        )

    cat_cols = select_prefixed_columns(points_in_zone.columns, config["categorical_prefixes"])
    if cat_cols:
        X_cat = points_in_zone[cat_cols].reset_index(drop=True)
        X = pd.concat([X.reset_index(drop=True), X_cat], axis=1)
        logger.info("Re-attached %d categorical dummy columns for importance ranking:", len(cat_cols))
        for col in cat_cols:
            logger.info("  - %s", col)
    else:
        logger.info("No categorical dummy columns found to re-attach.")

    selected_features, scores = select_top_features_by_importance(X, y, config["top_features"])

    top_features_df = pd.DataFrame({"feature": selected_features, "importance": scores})
    top_features_df.to_csv(output_dir / "final_top_raw_features.csv", index=False)

    logger.info("Top features selected:")
    for feature in selected_features:
        logger.info("  - %s", feature)

    top_features_df["group"] = top_features_df["feature"].apply(infer_feature_group)
    group_scores = top_features_df.groupby("group")["importance"].sum().sort_values(ascending=False)
    top_groups = group_scores.head(config["top_feature_groups"])

    logger.info("Top feature groups for %s:", zone_name)
    for group in top_groups.index:
        logger.info("  - %s", group)

    top_groups.to_csv(output_dir / "final_top10_groups.csv")
    logger.info("Done. Saved final_top_raw_features.csv and final_top10_groups.csv to %s", output_dir)


if __name__ == "__main__":
    main()
