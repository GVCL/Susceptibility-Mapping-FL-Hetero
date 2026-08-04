"""Classifier evaluation: accuracy, an F1-optimal decision threshold, and ROC-AUC."""

from __future__ import annotations

import logging

from sklearn.base import ClassifierMixin
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

logger = logging.getLogger(__name__)


def evaluate_classifier(
    model: ClassifierMixin,
    X_train,
    y_train,
    X_test,
    y_test,
    compute_auc: bool = True,
) -> dict[str, float]:
    """
    Evaluate a fitted binary classifier at its F1-optimal decision threshold.

    Rather than using the default 0.5 probability threshold, this scans the
    precision-recall curve on the test set and picks the threshold that
    maximizes F1, then reports metrics at that threshold.

    Parameters
    ----------
    model : ClassifierMixin
        A fitted classifier exposing ``predict`` and ``predict_proba``.
    X_train, y_train : array-like
        Training features and labels (used only to report training accuracy).
    X_test, y_test : array-like
        Test features and labels used for threshold selection and evaluation.
    compute_auc : bool, optional
        Whether to also compute and report ROC-AUC (binary targets only).

    Returns
    -------
    dict[str, float]
        ``train_acc``, ``test_acc``, ``precision``, ``recall``, ``f1``, and
        (if requested and applicable) ``auc``.
    """
    y_train_pred = model.predict(X_train)
    train_acc = accuracy_score(y_train, y_train_pred)
    logger.info("Training accuracy: %.3f", train_acc)

    y_prob = model.predict_proba(X_test)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = f1_scores.argmax()
    best_threshold = thresholds[best_idx]
    logger.info("Auto-selected threshold: %.3f (F1=%.3f)", best_threshold, f1_scores[best_idx])

    y_test_pred = (y_prob >= best_threshold).astype(int)

    precision = precision_score(y_test, y_test_pred, zero_division=0)
    recall = recall_score(y_test, y_test_pred, zero_division=0)
    f1 = f1_score(y_test, y_test_pred, zero_division=0)
    test_acc = accuracy_score(y_test, y_test_pred)

    logger.info("Testing accuracy: %.3f", test_acc)
    logger.info("Precision: %.3f", precision)
    logger.info("Recall: %.3f", recall)
    logger.info("F1 Score: %.3f", f1)
    logger.info("Classification report:\n%s", classification_report(y_test, y_test_pred))

    metrics = {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }

    if compute_auc and len(set(y_test)) == 2:
        auc = roc_auc_score(y_test, y_prob)
        logger.info("AUC score: %.3f", auc)
        metrics["auc"] = auc

    return metrics
