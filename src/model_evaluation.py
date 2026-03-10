"""
model_evaluation.py

Purpose:
Evaluate the trained model using the saved artifacts on the holdout test dataset.

This script:
1. Loads the trained model and preprocessing pipeline
2. Applies preprocessing to the test dataset
3. Generates predictions using a probability threshold
4. Computes evaluation metrics
5. Saves results to the artifacts directory
"""

# -------------------------------------------------------------------
# Standard library imports
# -------------------------------------------------------------------

from pathlib import Path   # For robust file path handling
import json                # For saving evaluation outputs
import joblib              # For loading serialized models
import numpy as np         # Numerical utilities

# -------------------------------------------------------------------
# Sklearn evaluation metrics
# -------------------------------------------------------------------

from sklearn.metrics import (
    accuracy_score,        # Overall classification accuracy
    precision_score,       # Precision for positive class
    recall_score,          # Recall for positive class
    f1_score,              # Harmonic mean of precision & recall
    roc_auc_score,         # Area under ROC curve
    confusion_matrix,      # Confusion matrix
    classification_report, # Detailed classification metrics
)

# -------------------------------------------------------------------
# Import holdout test dataset
# -------------------------------------------------------------------

from data_preprocessing import X_test, y_test


# -------------------------------------------------------------------
# Prediction threshold
# -------------------------------------------------------------------

# Default classification threshold applied on predicted probabilities.
# Can be adjusted later for business requirements.
THRESHOLD = 0.50


# -------------------------------------------------------------------
# Locate artifacts directory
# -------------------------------------------------------------------

def resolve_artifacts_dir() -> Path:
    """
    Locate the artifacts directory where trained model files are stored.

    This function checks several possible locations in case the script
    is executed from different working directories.
    """

    candidates = [
        Path("artifacts"),                                   # Current working directory
        Path(__file__).resolve().parent.parent / "artifacts", # Project root
        Path(__file__).resolve().parent / "artifacts",        # Same directory as script
    ]

    for directory in candidates:
        if (directory / "best_model.pkl").exists() and (directory / "preprocessor.pkl").exists():
            return directory

    # If artifacts cannot be found, raise an error
    raise FileNotFoundError(
        "Artifacts not found. Expected best_model.pkl and preprocessor.pkl in artifacts/."
    )


# -------------------------------------------------------------------
# Load trained artifacts
# -------------------------------------------------------------------

def load_artifacts(artifacts_dir: Path):
    """
    Load the trained model and preprocessing pipeline from disk.
    """

    model = joblib.load(artifacts_dir / "best_model.pkl")
    preprocessor = joblib.load(artifacts_dir / "preprocessor.pkl")

    return model, preprocessor


# -------------------------------------------------------------------
# Prediction logic
# -------------------------------------------------------------------

def get_predictions(model, X_processed, threshold: float):
    """
    Generate predictions using the trained model.

    If the model supports probability predictions (predict_proba),
    a threshold is applied to convert probabilities into class labels.
    """

    # Check if model supports probability prediction
    if hasattr(model, "predict_proba"):

        # Probability of positive class
        y_proba = model.predict_proba(X_processed)[:, 1]

        # Apply threshold to convert probability to class
        y_pred = (y_proba >= threshold).astype(int)

        return y_pred, y_proba

    # If model does not support probabilities, fallback to direct prediction
    y_pred = model.predict(X_processed)

    return y_pred, None


# -------------------------------------------------------------------
# Model evaluation
# -------------------------------------------------------------------

def evaluate_model(model, preprocessor, X_holdout, y_holdout, threshold: float):
    """
    Evaluate the model performance on holdout test data.

    Steps:
        1. Transform features using the saved preprocessor
        2. Generate predictions
        3. Compute evaluation metrics
    """

    # Apply the same preprocessing used during training
    X_processed = preprocessor.transform(X_holdout)

    # Generate predictions
    y_pred, y_proba = get_predictions(model, X_processed, threshold)

    # Calculate core evaluation metrics
    metrics = {
        "threshold": threshold,

        # Basic classification metrics
        "accuracy": float(accuracy_score(y_holdout, y_pred)),
        "precision": float(precision_score(y_holdout, y_pred, zero_division=0)),
        "recall": float(recall_score(y_holdout, y_pred, zero_division=0)),
        "f1": float(f1_score(y_holdout, y_pred, zero_division=0)),

        # Confusion matrix converted to list for JSON compatibility
        "confusion_matrix": confusion_matrix(y_holdout, y_pred).tolist(),
    }

    # Compute ROC-AUC only if probability predictions exist
    if y_proba is not None:
        metrics["roc_auc"] = float(roc_auc_score(y_holdout, y_proba))

    # Text version of classification report
    report_text = classification_report(y_holdout, y_pred, digits=4, zero_division=0)

    # Dictionary version (useful for saving JSON results)
    report_dict = classification_report(
        y_holdout,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    return metrics, report_text, report_dict


# -------------------------------------------------------------------
# Save evaluation outputs
# -------------------------------------------------------------------

def save_outputs(artifacts_dir: Path, metrics: dict, report_text: str, report_dict: dict):
    """
    Save evaluation results to the artifacts directory.

    Files generated:
        - evaluation_metrics.json
        - classification_report.txt
    """

    # Save structured metrics
    with open(artifacts_dir / "evaluation_metrics.json", "w", encoding="utf-8") as f:
        json.dump({"metrics": metrics, "classification_report": report_dict}, f, indent=4)

    # Save human-readable report
    with open(artifacts_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report_text)


# -------------------------------------------------------------------
# Main evaluation pipeline
# -------------------------------------------------------------------

def run_evaluation_pipeline():
    """
    Complete evaluation workflow:

        1. Locate saved artifacts
        2. Load trained model
        3. Run evaluation on test dataset
        4. Save evaluation results
    """

    # Locate artifacts directory
    artifacts_dir = resolve_artifacts_dir()

    # Load model and preprocessing pipeline
    model, preprocessor = load_artifacts(artifacts_dir)

    # Evaluate model on holdout dataset
    metrics, report_text, report_dict = evaluate_model(
        model=model,
        preprocessor=preprocessor,
        X_holdout=X_test,
        y_holdout=y_test,
        threshold=THRESHOLD,
    )

    # Save results
    save_outputs(artifacts_dir, metrics, report_text, report_dict)

    # Print evaluation summary
    print("\n==================== EVALUATION SUMMARY ====================")

    for key, value in metrics.items():
        print(f"{key}: {value}")

    print("\nClassification Report:")
    print(report_text)

    print(f"\nSaved in: {artifacts_dir.resolve()}")


# -------------------------------------------------------------------
# Script entry point
# -------------------------------------------------------------------

if __name__ == "__main__":
    run_evaluation_pipeline()