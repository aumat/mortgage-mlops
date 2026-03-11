import os
import sys
import json
import pickle
import warnings
sys.path.insert(0, os.getcwd())
import pandas as pd
import mlflow
import mlflow.sklearn
import optuna

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    cross_val_score
)

# Suppress Optuna's per-trial logs — we handle logging ourselves
optuna.logging.set_verbosity(optuna.logging.WARNING)

# Suppress sklearn warnings during HPT (e.g. convergence warnings)
warnings.filterwarnings("ignore")

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))

from src.features.build_features import prepare_features
from src.models.models_config import MODELS
from src.models.evaluate import (
    compute_metrics,
    log_confusion_matrix,
    log_feature_importance,
    print_classification_report
)

# ---------------------------------------------------------------------------
# CONFIG
# ---------------------------------------------------------------------------

PRIMARY_METRIC  = "f1"
N_TRIALS        = 50        # number of Optuna trials per model
CV_FOLDS        = 5
EXPERIMENT_NAME = "mortgage-approval"


# ---------------------------------------------------------------------------
# OPTUNA OBJECTIVE FACTORY
# Returns a closure — a function that Optuna calls on each trial.
# We close over X_train, y_train, config, cv so the objective has
# everything it needs without using global variables.
# ---------------------------------------------------------------------------

def make_objective(config, X_train, y_train, cv):
    """
    Build an Optuna objective function for a given model config.

    Each call to objective(trial) does:
      1. Sample hyperparameters from the search space
      2. Instantiate the model with those params
      3. Cross-validate and return the mean CV score

    Optuna maximizes this return value across trials using TPE,
    which is smarter than random search — it learns which regions
    of the param space are promising and samples there more often.
    """
    def objective(trial):
        # Sample hyperparameters for this trial
        params = config["optuna_params"](trial)

        # Combine with fixed params (random_state, verbosity etc.)
        model = config["model_class"](**config["fixed_params"], **params)

        # Cross-validate — returns array of per-fold scores
        scores = cross_val_score(
            model, X_train, y_train,
            cv=cv,
            scoring=PRIMARY_METRIC,
            n_jobs=-1
        )
        return scores.mean()

    return objective


# ---------------------------------------------------------------------------
# MAIN TRAINING FUNCTION
# ---------------------------------------------------------------------------

def train():

    # ------------------------------------------------------------------
    # 1. Load and prepare data
    # ------------------------------------------------------------------
    print("Loading data...")
    df = pd.read_csv("data/raw/mortgage_data.csv")
    X, y, encoding_map = prepare_features(df, is_training=True)

    os.makedirs("models", exist_ok=True)
    with open("models/encoding_map.pkl", "wb") as f:
        pickle.dump(encoding_map, f)
    print("Encoding map saved.")

    # ------------------------------------------------------------------
    # 2. Train/test split — test set is touched only once at the very end
    # ------------------------------------------------------------------
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")
    print(f"Approval rate — Train: {y_train.mean():.1%} | Test: {y_test.mean():.1%}\n")

    # ------------------------------------------------------------------
    # 3. Cross-validation strategy shared across all models
    # ------------------------------------------------------------------
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=42)

    # ------------------------------------------------------------------
    # 4. MLflow setup
    # ------------------------------------------------------------------
    mlflow.set_experiment(EXPERIMENT_NAME)

    best_run = {
        "model_name": None,
        "model":      None,
        "metric":     -1,
        "run_id":     None,
        "metrics":    {}
    }

    # ------------------------------------------------------------------
    # 5. Optuna study per model
    # ------------------------------------------------------------------
    for model_name, config in MODELS.items():

        print(f"\n{'='*55}")
        print(f"  Model : {model_name.upper()}")
        print(f"  Trials: {N_TRIALS} | CV Folds: {CV_FOLDS}")
        print(f"{'='*55}")

        with mlflow.start_run(run_name=model_name) as run:

            mlflow.set_tag("model_type", model_name)

            # ----------------------------------------------------------
            # Create Optuna study — direction=maximize because we want
            # the highest F1 score possible
            # ----------------------------------------------------------
            study = optuna.create_study(
                direction="maximize",
                sampler=optuna.samplers.TPESampler(seed=42)
            )

            # Build the objective and run optimization
            objective = make_objective(config, X_train, y_train, cv)
            study.optimize(objective, n_trials=N_TRIALS, show_progress_bar=True)

            best_trial  = study.best_trial
            best_params = best_trial.params
            best_cv_score = best_trial.value

            print(f"\n  Best CV {PRIMARY_METRIC}: {best_cv_score:.4f}")
            print(f"  Best params: {best_params}")

            # ----------------------------------------------------------
            # Retrain on full training set with best params found
            # Cross-validation only uses a subset for training each fold,
            # so we retrain on 100% of X_train to get the final model
            # ----------------------------------------------------------
            final_model = config["model_class"](
                **config["fixed_params"],
                **best_params
            )
            final_model.fit(X_train, y_train)

            # ----------------------------------------------------------
            # Evaluate on test set — only done once per model
            # ----------------------------------------------------------
            y_pred = final_model.predict(X_test)
            y_prob = (
                final_model.predict_proba(X_test)[:, 1]
                if hasattr(final_model, "predict_proba") else None
            )
            metrics = compute_metrics(y_test, y_pred, y_prob)

            # ----------------------------------------------------------
            # Log to MLflow
            # ----------------------------------------------------------
            mlflow.log_params(best_params)
            mlflow.log_metrics(metrics)
            mlflow.log_metric("cv_best_score", best_cv_score)
            mlflow.log_param("n_trials", N_TRIALS)
            mlflow.log_param("cv_folds", CV_FOLDS)
            mlflow.log_param("primary_metric", PRIMARY_METRIC)
            mlflow.sklearn.log_model(final_model, "model")

            log_confusion_matrix(y_test, y_pred, model_name)
            log_feature_importance(final_model, list(X.columns), model_name)
            print_classification_report(y_test, y_pred, model_name)

            print(f"  Test metrics: { {k: f'{v:.4f}' for k, v in metrics.items()} }")

            # ----------------------------------------------------------
            # Track best model across all models
            # ----------------------------------------------------------
            if metrics[PRIMARY_METRIC] > best_run["metric"]:
                best_run = {
                    "model_name": model_name,
                    "model":      final_model,
                    "metric":     metrics[PRIMARY_METRIC],
                    "run_id":     run.info.run_id,
                    "metrics":    metrics
                }

    # ------------------------------------------------------------------
    # 6. Save the best model
    # ------------------------------------------------------------------
    print(f"\n{'='*55}")
    print(f"  WINNER : {best_run['model_name'].upper()}")
    print(f"  {PRIMARY_METRIC.upper()}    : {best_run['metric']:.4f}")
    print(f"  Run ID : {best_run['run_id']}")
    print(f"{'='*55}\n")

    with open("models/best_model.pkl", "wb") as f:
        pickle.dump(best_run["model"], f)

    summary = {
        "model_name":     best_run["model_name"],
        "run_id":         best_run["run_id"],
        "primary_metric": PRIMARY_METRIC,
        "metrics":        {k: round(v, 4) for k, v in best_run["metrics"].items()},
        "experiment":     EXPERIMENT_NAME,
        "n_trials":       N_TRIALS,
        "cv_folds":       CV_FOLDS
    }
    with open("models/best_model_info.json", "w") as f:
        json.dump(summary, f, indent=2)

    print("Saved: models/best_model.pkl")
    print("Saved: models/best_model_info.json")
    print("Saved: models/encoding_map.pkl")
    print("\nRun: mlflow ui  →  http://localhost:5000")


if __name__ == "__main__":
    train()