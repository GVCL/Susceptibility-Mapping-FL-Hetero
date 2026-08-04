"""Interactively train and tune a Random Forest susceptibility classifier.

Points inside a set of user-selected grid cells form the training set;
every other point is held out for testing. The user also selects which
detected factors (features) to train on before the model is fit, baseline
evaluated, tuned, and saved.
"""

from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import geopandas as gpd
import joblib
from sklearn.ensemble import RandomForestClassifier

from src.modeling.evaluation_metrics import evaluate_classifier
from src.modeling.factor_detection import detect_available_factors
from src.modeling.hyperparameter_tuning import tune_random_forest
from src.utils.config import DEFAULT_CONFIG_PATH, get_section, load_config
from src.utils.logging_config import setup_logging

logger = logging.getLogger(__name__)


def split_points_by_grid_selection(
    points: gpd.GeoDataFrame, grids: gpd.GeoDataFrame, selected_grid_ids: list
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """
    Split points into a training set (inside the selected grids) and a test set (everywhere else).

    Parameters
    ----------
    points : GeoDataFrame
        Labeled points with factor columns.
    grids : GeoDataFrame
        Grid cell polygons with an ``id`` column.
    selected_grid_ids : list
        Grid ``id`` values whose points should be used for training.

    Returns
    -------
    tuple[GeoDataFrame, GeoDataFrame]
        ``(train_points, test_points)``.
    """
    selected_grids = grids[grids["id"].isin(selected_grid_ids)]
    train_points = gpd.sjoin(points, selected_grids, how="inner", predicate="within")
    test_points = points[~points.index.isin(train_points.index)]
    return train_points, test_points


def resolve_selected_columns(available_factors: dict[str, str], selected_keys: list[str], columns: list[str]) -> list[str]:
    """Map user-selected factor numbers to their (possibly one-hot expanded) column names."""
    selected_cols = []
    for key in selected_keys:
        factor_name = available_factors.get(key)
        if factor_name:
            selected_cols.extend(col for col in columns if col.startswith(factor_name))
    return selected_cols


def main() -> None:
    """Run the interactive train/tune/save workflow."""
    parser = argparse.ArgumentParser(description="Train and tune a Random Forest susceptibility classifier.")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH, help="Path to a pipeline config YAML.")
    args = parser.parse_args()

    setup_logging()
    config = get_section(load_config(args.config), "modeling")
    start_time = time.time()

    grids = gpd.read_file(config["grid_shapefile"])
    points = gpd.read_file(config["points_shapefile"])
    if grids.crs != points.crs:
        points = points.to_crs(grids.crs)

    logger.info("Available grid labels: %s", grids["id"].unique())
    selected_labels = input("Enter 8 grid labels (comma-separated): ").split(",")
    if grids["id"].dtype.kind in "iuf":
        selected_labels = [int(label.strip()) for label in selected_labels]
    else:
        selected_labels = [label.strip() for label in selected_labels]

    train_points, test_points = split_points_by_grid_selection(points, grids, selected_labels)
    logger.info("Points in selected grids (training): %d", len(train_points))
    logger.info("Points outside selected grids (testing): %d", len(test_points))

    model_folder = Path(config["model_output_dir"])
    model_folder.mkdir(parents=True, exist_ok=True)
    train_points_path = model_folder / "points_in_train_area.shp"
    train_points.to_file(train_points_path)
    logger.info("Saved training-area points to: %s", train_points_path)

    available_factors = detect_available_factors(train_points)
    selected_keys = [
        key.strip() for key in input("\nEnter factor numbers (comma-separated, e.g., 1,3): ").split(",") if key.strip()
    ]
    selected_cols = resolve_selected_columns(available_factors, selected_keys, train_points.columns.tolist())
    logger.info("Selected columns for training: %s", selected_cols)

    target_col = input("Enter the target column (label): ").strip()

    X_train, y_train = train_points[selected_cols], train_points[target_col]
    X_test, y_test = test_points[selected_cols], test_points[target_col]

    model = RandomForestClassifier(n_estimators=config["baseline_n_estimators"], random_state=42)
    model.fit(X_train, y_train)

    logger.info("Baseline model evaluation (before tuning):")
    evaluate_classifier(model, X_train, y_train, X_test, y_test)

    best_model, metrics = tune_random_forest(
        X_train,
        y_train,
        X_test,
        y_test,
        scoring_metric="roc_auc",
        compute_auc=True,
        use_bayes=True,
        n_iter_bayes=config["bayesian_search_iterations"],
        param_grid=config["random_forest_param_grid"],
        cv=config["cross_validation_folds"],
    )
    logger.info("Stored metrics: %s", metrics)

    model_name = input("\nEnter a name for the saved model (without extension): ").strip() or "trained_model"
    model_path = model_folder / f"{model_name}.pkl"
    joblib.dump(best_model, model_path)
    logger.info("Model saved to: %s", model_path)

    logger.info("Total execution time: %.2f seconds", time.time() - start_time)


if __name__ == "__main__":
    main()
