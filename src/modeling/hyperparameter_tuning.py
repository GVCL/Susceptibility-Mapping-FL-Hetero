"""Random Forest hyperparameter tuning via grid search, optionally refined with Bayesian search.

Two tuning stages:

1. An exhaustive :class:`~sklearn.model_selection.GridSearchCV` over a fixed
   parameter grid.
2. An optional :class:`~skopt.BayesSearchCV` pass that narrows the search
   space around the grid search result for a smarter, probabilistic refinement.
"""

from __future__ import annotations

import logging
import time

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV
from skopt import BayesSearchCV
from skopt.space import Categorical, Integer

from src.modeling.evaluation_metrics import evaluate_classifier

logger = logging.getLogger(__name__)

DEFAULT_PARAM_GRID = {
    "n_estimators": [100, 200, 300],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
    "bootstrap": [True, False],
}


def tune_random_forest(
    X_train,
    y_train,
    X_test,
    y_test,
    scoring_metric: str = "roc_auc",
    compute_auc: bool = True,
    use_bayes: bool = True,
    n_iter_bayes: int = 20,
    param_grid: dict | None = None,
    cv: int = 5,
) -> tuple[RandomForestClassifier, dict[str, float]]:
    """
    Tune a Random Forest classifier and evaluate the resulting best model.

    Parameters
    ----------
    X_train, y_train : array-like
        Training data.
    X_test, y_test : array-like
        Test data used for final evaluation.
    scoring_metric : str, optional
        Metric name used by both search stages (e.g. ``"accuracy"``, ``"f1"``, ``"roc_auc"``).
    compute_auc : bool, optional
        Whether the final evaluation should also report ROC-AUC.
    use_bayes : bool, optional
        Whether to refine the grid-search result with Bayesian optimization.
    n_iter_bayes : int, optional
        Number of Bayesian optimization iterations, when enabled.
    param_grid : dict, optional
        Grid search parameter grid. Defaults to :data:`DEFAULT_PARAM_GRID`.
    cv : int, optional
        Number of cross-validation folds for both search stages.

    Returns
    -------
    tuple[RandomForestClassifier, dict[str, float]]
        The best fitted model and its evaluation metrics.
    """
    start_time = time.time()
    param_grid = param_grid or DEFAULT_PARAM_GRID

    grid_search = GridSearchCV(
        estimator=RandomForestClassifier(random_state=42),
        param_grid=param_grid,
        cv=cv,
        n_jobs=-1,
        verbose=2,
        scoring=scoring_metric,
    )

    logger.info("Starting RandomForest grid search...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    best_params = grid_search.best_params_
    logger.info("Best parameters from grid search: %s", best_params)

    logger.info("Evaluation of grid-search-tuned model:")
    metrics = evaluate_classifier(best_model, X_train, y_train, X_test, y_test, compute_auc=compute_auc)

    if use_bayes:
        logger.info("Starting Bayesian optimization within grid search ranges...")

        search_spaces = {
            "n_estimators": Integer(
                max(50, best_params["n_estimators"] - 50),
                best_params["n_estimators"] + 50,
            ),
            "max_depth": Integer(
                5 if best_params["max_depth"] is None else max(5, best_params["max_depth"] - 5),
                30 if best_params["max_depth"] is None else best_params["max_depth"] + 5,
            ),
            "min_samples_split": Integer(
                max(2, best_params["min_samples_split"] - 2),
                best_params["min_samples_split"] + 2,
            ),
            "min_samples_leaf": Integer(
                max(1, best_params["min_samples_leaf"] - 1),
                best_params["min_samples_leaf"] + 1,
            ),
            "bootstrap": Categorical([best_params["bootstrap"]]),
        }

        bayes_search = BayesSearchCV(
            estimator=RandomForestClassifier(random_state=42),
            search_spaces=search_spaces,
            n_iter=n_iter_bayes,
            cv=cv,
            n_jobs=-1,
            scoring=scoring_metric,
            verbose=2,
        )
        bayes_search.fit(X_train, y_train)

        logger.info("Best parameters from Bayesian optimization: %s", bayes_search.best_params_)
        best_model = bayes_search.best_estimator_

    logger.info("Final evaluation of tuned model:")
    metrics = evaluate_classifier(best_model, X_train, y_train, X_test, y_test, compute_auc=compute_auc)

    logger.info("Tuning time: %.2f seconds", time.time() - start_time)
    return best_model, metrics
