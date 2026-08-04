import numpy as np
from sklearn.ensemble import RandomForestClassifier

from src.modeling.evaluation_metrics import evaluate_classifier


def test_evaluate_classifier_reports_core_metrics_and_auc():
    rng = np.random.default_rng(3)
    n = 100
    X_train = rng.normal(size=(n, 2))
    y_train = (X_train[:, 0] > 0).astype(int)
    X_test = rng.normal(size=(n, 2))
    y_test = (X_test[:, 0] > 0).astype(int)

    model = RandomForestClassifier(n_estimators=50, random_state=42).fit(X_train, y_train)

    metrics = evaluate_classifier(model, X_train, y_train, X_test, y_test)

    assert set(metrics) == {"train_acc", "test_acc", "precision", "recall", "f1", "auc"}
    assert 0.0 <= metrics["auc"] <= 1.0
    assert metrics["train_acc"] > 0.5


def test_evaluate_classifier_skips_auc_when_disabled():
    rng = np.random.default_rng(4)
    n = 40
    X = rng.normal(size=(n, 2))
    y = (X[:, 0] > 0).astype(int)

    model = RandomForestClassifier(n_estimators=20, random_state=42).fit(X, y)

    metrics = evaluate_classifier(model, X, y, X, y, compute_auc=False)

    assert "auc" not in metrics
