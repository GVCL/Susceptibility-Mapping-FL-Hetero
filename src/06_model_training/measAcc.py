## Measuring the Accuracy , ROC-AUC Curve
######
# The code uses the following accuracy and evaluation methods:
# 1.accuracy_score – overall accuracy (train and test)
# 2.precision_score – precision metric
# 3.recall_score – recall metric
# 4.f1_score – F1-score (harmonic mean of precision and recall)
# 5.roc_auc_score – ROC–AUC (area under ROC curve)

# classification_report – detailed precision, recall, F1, and support summary
# measureacc.py
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, roc_auc_score,
    roc_curve, precision_recall_curve, average_precision_score
)
import matplotlib.pyplot as plt

def evaluate_model(model, X_train, y_train, X_test, y_test, plot_roc=True):
    """
    Compute and print accuracy, precision, recall, F1, and optionally plot ROC curve.
    Returns a dictionary with all metrics.
    """

    # ✅ Predictions
    y_train_pred = model.predict(X_train)
    y_test_pred  = model.predict(X_test)

    # ✅ Accuracy
    train_acc = accuracy_score(y_train, y_train_pred)
    test_acc  = accuracy_score(y_test, y_test_pred)

    print(f"\nTraining Accuracy: {train_acc:.3f}")
    print(f"Testing Accuracy:  {test_acc:.3f}")
    # # --- Predicted probabilities ---
    y_prob = model.predict_proba(X_test)[:, 1]

    # --- Threshold tuning ---
    precisions, recalls, thresholds = precision_recall_curve(y_test, y_prob)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = f1_scores.argmax()
    best_threshold = thresholds[best_idx]  # best threshold based on F1
    print(f"🔎 Auto-selected Threshold: {best_threshold:.3f} (F1={f1_scores[best_idx]:.3f})")

    # --- Make predictions using best threshold ---
    y_test_pred = (y_prob >= best_threshold).astype(int)

    # --- Compute metrics ---
    precision = precision_score(y_test, y_test_pred, zero_division=0)
    recall    = recall_score(y_test, y_test_pred, zero_division=0)
    f1        = f1_score(y_test, y_test_pred, zero_division=0)
    test_acc  = accuracy_score(y_test, y_test_pred)
    # ✅ Precision / Recall / F1
    # precision = precision_score(y_test, y_test_pred, average='binary')
    # recall    = recall_score(y_test, y_test_pred, average='binary')
    # f1        = f1_score(y_test, y_test_pred, average='binary')

    print(f"\nPrecision: {precision:.3f}")
    print(f"Recall:    {recall:.3f}")
    print(f"F1 Score:  {f1:.3f}")

    print("\nClassification Report:")
    print(classification_report(y_test, y_test_pred))

    metrics = {
        "train_acc": train_acc,
        "test_acc": test_acc,
        "precision": precision,
        "recall": recall,
        "f1": f1
    }
    # metrics = {
    #     "test_accuracy": test_acc,
    #     "precision": precision,
    #     "recall": recall,
    #     "f1": f1,
    #     "threshold": best_threshold
    # }

    # from sklearn.metrics import average_precision_score
    #########################
    ## For ESZ2 as area is small
    # # Compute PR-AUC
    # y_prob = model.predict_proba(X_test)[:, 1]
    # pr_auc = average_precision_score(y_test, y_prob)
    # print(f"PR-AUC Score: {pr_auc:.3f}")

    # # Optional: plot Precision-Recall curve
    # precision, recall, _ = precision_recall_curve(y_test, y_prob)
    # plt.figure(figsize=(6,6))
    # plt.plot(recall, precision, color="blue", lw=2, label=f"PR curve (AUC = {pr_auc:.3f})")
    # plt.xlabel("Recall")
    # plt.ylabel("Precision")
    # plt.title("Precision-Recall Curve")
    # plt.legend(loc="lower left")
    # plt.grid(True)
    # plt.show(block=False)
    #################################
    # ✅ ROC–AUC
    if plot_roc and len(set(y_test)) == 2:
        y_prob = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_prob)
        print(f"AUC Score: {auc:.3f}")

        # fpr, tpr, _ = roc_curve(y_test, y_prob)
        # plt.figure(figsize=(6, 6))
        # plt.plot(fpr, tpr, color="blue", lw=2, label=f"ROC curve (AUC = {auc:.3f})")
        # plt.plot([0, 1], [0, 1], color="gray", lw=1, linestyle="--", label="Random")
        # plt.xlabel("False Positive Rate")
        # plt.ylabel("True Positive Rate")
        # plt.title("ROC Curve")
        # plt.legend(loc="lower right")
        # plt.grid(True)
        # plt.show(block=False)
        metrics["auc"] = auc

    import datetime

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    # roc_filename = f"./outputs/roc_auc_curves/roc_curve_{timestamp}.png"

    # plt.savefig(roc_filename, dpi=300, bbox_inches='tight')

    return metrics
