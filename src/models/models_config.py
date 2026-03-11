from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    ExtraTreesClassifier,
    AdaBoostClassifier
)
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


# ---------------------------------------------------------------------------
# MODEL REGISTRY
# Each entry defines:
#   model_class:   the estimator class (not instance — Optuna creates instances)
#   fixed_params:  params that never change (e.g. random_state, verbosity)
#   optuna_params: a function that takes an Optuna trial and returns a param dict
#                  Optuna calls this every trial with a new set of suggestions
# ---------------------------------------------------------------------------

MODELS = {
    "random_forest": {
        "model_class":   RandomForestClassifier,
        "fixed_params":  {"random_state": 42},
        "optuna_params": lambda trial: {
            "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
            "max_depth":         trial.suggest_categorical("max_depth", [3, 5, 10, None]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 4),
            "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2"])
        }
    },

    "extra_trees": {
        "model_class":   ExtraTreesClassifier,
        "fixed_params":  {"random_state": 42},
        "optuna_params": lambda trial: {
            "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
            "max_depth":         trial.suggest_categorical("max_depth", [3, 5, 10, None]),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 10),
            "min_samples_leaf":  trial.suggest_int("min_samples_leaf", 1, 4),
            "max_features":      trial.suggest_categorical("max_features", ["sqrt", "log2"])
        }
    },

    "gradient_boosting": {
        "model_class":   GradientBoostingClassifier,
        "fixed_params":  {"random_state": 42},
        "optuna_params": lambda trial: {
            "n_estimators":     trial.suggest_int("n_estimators", 50, 300),
            "learning_rate":    trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":        trial.suggest_int("max_depth", 3, 8),
            "subsample":        trial.suggest_float("subsample", 0.6, 1.0),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 4)
        }
    },

    "adaboost": {
        "model_class":   AdaBoostClassifier,
        "fixed_params":  {"random_state": 42},
        "optuna_params": lambda trial: {
            "n_estimators":  trial.suggest_int("n_estimators", 50, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 1.0, log=True)
        }
    },

    "xgboost": {
        "model_class":  XGBClassifier,
        "fixed_params": {
            "random_state": 42,
            "eval_metric":  "logloss",
            "verbosity":    0
        },
        "optuna_params": lambda trial: {
            "n_estimators":      trial.suggest_int("n_estimators", 50, 300),
            "learning_rate":     trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":         trial.suggest_int("max_depth", 3, 8),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "gamma":             trial.suggest_float("gamma", 0, 0.5),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True)
        }
    },

    "lightgbm": {
        "model_class":  LGBMClassifier,
        "fixed_params": {
            "random_state": 42,
            "verbosity":    -1
        },
        "optuna_params": lambda trial: {
            "n_estimators":    trial.suggest_int("n_estimators", 50, 300),
            "learning_rate":   trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "max_depth":       trial.suggest_int("max_depth", 3, 8),
            "num_leaves":      trial.suggest_int("num_leaves", 15, 127),
            "subsample":       trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":       trial.suggest_float("reg_alpha", 1e-4, 1.0, log=True),
            "reg_lambda":      trial.suggest_float("reg_lambda", 1e-4, 1.0, log=True)
        }
    }
}