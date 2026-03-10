# model_training.py

"""Data Load
   ↓
Preprocessing
   ↓
SMOTE (imbalance fix)
   ↓
Model Training
   ↓
Hyperparameter Tuning
   ↓
Cross Validation
   ↓
Overfit Check
   ↓
Best Model Selection
   ↓
Save Model"""


from pathlib import Path
import json
import joblib
import os

from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.metrics import f1_score
from imblearn.pipeline import Pipeline
from imblearn.over_sampling import SMOTE

from data_preprocessing import (
    X_train,
    X_test,
    y_train,
    y_test,
    create_preprocessing_pipeline,
)
from model_building import build_models


# ---------------------------------------------------------------------
# Hyperparameter Grid Configuration
# ---------------------------------------------------------------------

def get_param_grids():
    """
    Defines model-specific hyperparameter search spaces for GridSearchCV.

    Notes:
        - scale_pos_weight for XGBoost is computed dynamically based on
          class imbalance in the training data.
        - SMOTE hyperparameters are also tuned jointly within the pipeline.
    """

    # Compute baseline class imbalance ratio for XGBoost
    scale_pos_base = (y_train == 0).sum() / (y_train == 1).sum()

    return {
        "LogisticRegression": {
            # Regularization strength
            "model__C": [0.1, 1.0, 10.0],

            # Optimization solver
            "model__solver": ["liblinear", "lbfgs"],

            # Built-in imbalance handling
            "model__class_weight": [None, "balanced"],

            # SMOTE neighborhood size
            "smote__k_neighbors": [3, 5],
        },

        "RandomForest": {
            # Number of trees
            "model__n_estimators": [80, 120, 160],

            # Tree depth control
            "model__max_depth": [None, 8, 10, 20],

            # Node splitting constraint
            "model__min_samples_split": [2, 5],

            # Optional class weighting
            "model__class_weight": [None, "balanced"],

            # SMOTE neighborhood tuning
            "smote__k_neighbors": [3, 5],
        },

        "XGBoost": {
            # Boosting rounds
            "model__n_estimators": [80, 120],

            # Learning rate
            "model__learning_rate": [0.05, 0.1],

            # Tree complexity
            "model__max_depth": [3, 4],

            # Row sampling
            "model__subsample": [0.8, 1.0],

            # Column sampling
            "model__colsample_bytree": [0.8, 1.0],

            # Class imbalance correction
            "model__scale_pos_weight": [1.0, round(scale_pos_base, 3)],

            # SMOTE configuration
            "smote__k_neighbors": [3, 5],
        },
    }


# ---------------------------------------------------------------------
# Model Training with Cross-Validation + Hyperparameter Tuning
# ---------------------------------------------------------------------

def train_with_cv_and_tuning(models, X_train, y_train):
    """
    Trains multiple models using:
        - Stratified K-Fold Cross-Validation
        - GridSearch-based hyperparameter optimization
        - SMOTE for imbalance handling inside the CV loop

    """

    # Stratified split preserves class distribution across folds
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)

    param_grids = get_param_grids()

    best_pipelines = {}
    training_summary = {}

    # Default single-process to avoid multiprocessing permission issues
    # in restricted environments. Can be overridden if needed.
    grid_n_jobs = int(os.getenv("GRIDSEARCH_N_JOBS", "1"))

    for model_name, model in models.items():
        print(f"\nTraining model: {model_name}")

        # Full training pipeline:
        # SMOTE is applied only within CV folds (no leakage).
        pipeline = Pipeline([
            ("preprocessor", create_preprocessing_pipeline()),
            ("smote", SMOTE(random_state=42)),
            ("model", model),
        ])

        # Grid search over model + SMOTE hyperparameters
        grid = GridSearchCV(
            estimator=pipeline,
            param_grid=param_grids[model_name],
            scoring="f1",  # F1 chosen due to class imbalance
            cv=cv,
            n_jobs=grid_n_jobs,
            verbose=0,
        )

        grid.fit(X_train, y_train)

        # Store best performing pipeline
        best_pipelines[model_name] = grid.best_estimator_

        # Log best configuration and CV performance
        training_summary[model_name] = {
            "best_params": grid.best_params_,
            "best_cv_f1": float(grid.best_score_),
        }

        print(f"Best CV F1: {grid.best_score_:.4f}")
        print(f"Best Params: {grid.best_params_}")

    return best_pipelines, training_summary


# ---------------------------------------------------------------------
# Overfitting and Underfitting check
# --------------------------------------------------------------------- 

def compute_fit_diagnostics(best_pipeline, cv_f1, X_train, y_train, X_test, y_test):
    """
    Compute train/test F1 and classify fit quality.

    Heuristics:
        - Overfit: high train-test gap
        - Underfit: both train and test too low
        - Good fit: otherwise
    """
    train_pred = best_pipeline.predict(X_train)
    test_pred = best_pipeline.predict(X_test)

    train_f1 = float(f1_score(y_train, train_pred, zero_division=0))
    test_f1 = float(f1_score(y_test, test_pred, zero_division=0))
    gap_train_test = train_f1 - test_f1
    gap_cv_test = float(cv_f1) - test_f1

    if train_f1 < 0.65 and test_f1 < 0.65:
        fit_status = "underfit"
    elif gap_train_test > 0.10:
        fit_status = "overfit"
    else:
        fit_status = "good_fit"

    return {
        "train_f1": train_f1,
        "test_f1": test_f1,
        "gap_train_test": float(gap_train_test),
        "gap_cv_test": float(gap_cv_test),
        "fit_status": fit_status,
    }


# ---------------------------------------------------------------------
# Model Selection Logic
# ---------------------------------------------------------------------

def select_best_model_by_cv(training_summary):
    """
    Selects the best model based on highest cross-validated F1 score.
    """
    return max(
        training_summary,
        key=lambda name: training_summary[name]["best_cv_f1"]
    )


# ---------------------------------------------------------------------
# Artifact Persistence
# ---------------------------------------------------------------------

def save_training_artifacts(best_pipeline, summary, output_dir="artifacts"):
    """
    Persists trained artifacts to disk:
        - Best model
        - Preprocessing pipeline
        - Training summary metadata
    """

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # Extract fitted components
    best_model = best_pipeline.named_steps["model"]
    preprocessor = best_pipeline.named_steps["preprocessor"]

    # Save model and preprocessing pipeline separately
    joblib.dump(best_model, output_path / "best_model.pkl")
    joblib.dump(preprocessor, output_path / "preprocessor.pkl")

    # Save training metadata
    with open(output_path / "training_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=4)

    print(f"\nArtifacts saved in: {output_path.resolve()}")


# ---------------------------------------------------------------------
# End-to-End Training Orchestration
# ---------------------------------------------------------------------

def run_training_pipeline():
    """
    Executes the complete training workflow:
        1. Build candidate models
        2. Perform CV-based tuning
        3. Select best model
        4. Persist artifacts
    """

    models = build_models()

    best_pipelines, training_summary = train_with_cv_and_tuning(
        models,
        X_train,
        y_train,
    )

    # Add overfit/underfit diagnostics using holdout test set.
    for model_name, best_pipeline in best_pipelines.items():
        diagnostics = compute_fit_diagnostics(
            best_pipeline=best_pipeline,
            cv_f1=training_summary[model_name]["best_cv_f1"],
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
        )
        training_summary[model_name].update(diagnostics)

        print(
            f"{model_name} -> "
            f"train_f1: {diagnostics['train_f1']:.4f}, "
            f"test_f1: {diagnostics['test_f1']:.4f}, "
            f"fit_status: {diagnostics['fit_status']}"
        )

    best_model_name = select_best_model_by_cv(training_summary)
    best_pipeline = best_pipelines[best_model_name]

    final_summary = {
        "all_models": training_summary,
        "selected_best_model": best_model_name,
        "selection_basis": "best_cv_f1",
    }

    print("\n==================== TRAINING COMPLETED ====================")
    print(f"Selected Best Model: {best_model_name}")

    save_training_artifacts(best_pipeline, final_summary)


# ---------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------

if __name__ == "__main__":
    run_training_pipeline()
