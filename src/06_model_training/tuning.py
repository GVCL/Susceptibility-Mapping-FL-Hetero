
#######################################
# The code uses two tuning methods:
# 1.Grid Search Cross-Validation (GridSearchCV) — for exhaustive search over predefined parameter grids.
# 2.Bayesian Optimization (BayesSearchCV) — for smarter, probabilistic search within refined parameter ranges.

# tuning_module.py
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
import joblib
import os
import time
from skopt import BayesSearchCV
from skopt.space import Integer, Categorical

# 🔗 Import the evaluation function
from measAcc import evaluate_model   # <-- Make sure measAcc.py is in the same folder or PYTHONPATH

def tune_random_forest(X_train, y_train, X_test, y_test,
                       scoring_metric='roc_auc', plot_roc=True,
                       use_bayes=True, n_iter_bayes=20):
# def tune_random_forest(X_train, y_train, X_test, y_test,
#                        scoring_metric='average_precision', plot_roc=True,
#                        use_bayes=True, n_iter_bayes=20):

    """
    Hyperparameter tuning for RandomForestClassifier + automatic evaluation + model saving.

    Parameters:
        X_train, y_train : Training data
        X_test, y_test   : Testing data
        save_folder      : Directory to save the tuned model
        scoring_metric   : Metric for GridSearchCV ('accuracy', 'f1', 'roc_auc', etc.)
        model_name       : Name of the saved model file (without extension)
        plot_roc         : Whether to show the ROC curve if binary classification

    Returns:
        best_model : The best RandomForest model after tuning
        metrics    : Dictionary of evaluation results
    """
    start_time = time.time()

    param_grid = {
        'n_estimators': [100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'bootstrap': [True, False]
    }

    rf = RandomForestClassifier(random_state=42)
    grid_search = GridSearchCV(
        estimator=rf,
        param_grid=param_grid,
        cv=5,
        n_jobs=-1,
        verbose=2,
        scoring=scoring_metric
    )

    print("\n🔎 Starting RandomForest tuning...")
    grid_search.fit(X_train, y_train)

    best_model = grid_search.best_estimator_
    print("\n✅ Best Parameters:", grid_search.best_params_)

    best_params = grid_search.best_params_
    print("\n✅ Best Parameters from Grid Search:", best_params)

    # ✅ Evaluate using shared function
    print("\n📊 Evaluation of Tuned Model:")
    metrics = evaluate_model(best_model, X_train, y_train, X_test, y_test, plot_roc=plot_roc)

        # ----- Step 2: Optional Bayesian Optimization -----
    if use_bayes:
        print("\n🚀 Starting Bayesian Optimization within GridSearch ranges...")

        # Narrow ranges based on grid best
        search_spaces = {
            'n_estimators': Integer(
                max(50, best_params['n_estimators'] - 50),
                best_params['n_estimators'] + 50
            ),
            'max_depth': Integer(
                5 if best_params['max_depth'] is None else max(5, best_params['max_depth'] - 5),
                30 if best_params['max_depth'] is None else best_params['max_depth'] + 5
            ),
            'min_samples_split': Integer(
                max(2, best_params['min_samples_split'] - 2),
                best_params['min_samples_split'] + 2
            ),
            'min_samples_leaf': Integer(
                max(1, best_params['min_samples_leaf'] - 1),
                best_params['min_samples_leaf'] + 1
            ),
            'bootstrap': Categorical([best_params['bootstrap']])
        }

        bayes = BayesSearchCV(
            estimator=RandomForestClassifier(random_state=42),
            search_spaces=search_spaces,
            n_iter=n_iter_bayes,       # number of smart iterations
            cv=5,
            n_jobs=-1,
            scoring=scoring_metric,
            verbose=2
        )
        bayes.fit(X_train, y_train)

        print("\n🎯 Best Parameters from Bayesian Optimization:", bayes.best_params_)
        best_model = bayes.best_estimator_  # override with Bayesian result

    # ----- Step 3: Final Evaluation -----
    print("\n📊 Final Evaluation of Tuned Model:")
    metrics = evaluate_model(best_model, X_train, y_train, X_test, y_test, plot_roc=plot_roc)

    print(f"⏱️ Tuning time: {time.time() - start_time:.2f} seconds")

    return best_model,metrics
