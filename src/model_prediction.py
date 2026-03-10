# -------------------------------------------------------------------
# model_prediction.py
# -------------------------------------------------------------------
"""
Purpose:
This script performs churn prediction for new customer data using the
trained machine learning model and preprocessing pipeline.

Workflow Overview:
1. Load trained model and preprocessing artifacts
2. Load new customer data from CSV
3. Apply the same preprocessing and feature engineering used in training
4. Generate churn probability predictions
5. Convert probabilities into class labels using threshold
6. Save results to a CSV file

This ensures inference consistency with the training pipeline.
"""

# -------------------------------------------------------------------
# Standard Library Imports
# -------------------------------------------------------------------

from pathlib import Path       # Platform-independent file path handling
import argparse                # Command line interface argument parsing


# -------------------------------------------------------------------
# Third-Party Libraries
# -------------------------------------------------------------------

import joblib                  # Used to load trained ML model artifacts
import numpy as np             # Numerical operations
import pandas as pd            # Data manipulation and dataframe handling


# -------------------------------------------------------------------
# Project Module Import
# -------------------------------------------------------------------

# Feature engineering logic reused from training pipeline
from feature_engineering import add_engineered_features


# -------------------------------------------------------------------
# Default Probability Threshold
# -------------------------------------------------------------------

# If predicted probability >= threshold → classify as churn
DEFAULT_THRESHOLD = 0.525


# -------------------------------------------------------------------
# Extract Selected Features from Preprocessor
# -------------------------------------------------------------------

def get_preprocessor_selected_features(preprocessor) -> list[str]:
    """
    Extract the raw input feature columns used by the trained preprocessor.

    The ColumnTransformer stores which columns were used in each
    transformation step. This function retrieves those columns.

    This ensures that prediction uses the exact same features as training.
    """

    selected = []

    # Loop through transformer steps
    for name, _, columns in getattr(preprocessor, "transformers", []):

        # Skip remainder columns
        if name == "remainder" or columns is None:
            continue

        # If single column
        if isinstance(columns, str):
            selected.append(columns)

        # If list of columns
        else:
            selected.extend(list(columns))

    return selected


# -------------------------------------------------------------------
# Validate Feature Alignment
# -------------------------------------------------------------------

def validate_feature_alignment(preprocessor) -> None:
    """
    Ensure prediction features match training features.

    This prevents a very common production error where the
    saved preprocessor expects different columns than the
    current preprocessing script.

    If mismatch occurs → force retraining.
    """

    from data_preprocessing import get_selected_raw_features

    # Expected features from training pipeline
    expected_features = get_selected_raw_features()

    # Features stored in trained artifact
    artifact_features = get_preprocessor_selected_features(preprocessor)

    if set(expected_features) != set(artifact_features):

        missing_in_artifact = sorted(set(expected_features) - set(artifact_features))
        extra_in_artifact = sorted(set(artifact_features) - set(expected_features))

        raise ValueError(
            "Feature mismatch detected between current data_preprocessing "
            "selection and saved preprocessor artifact.\n"
            f"Expected selected features count: {len(expected_features)}\n"
            f"Artifact features count: {len(artifact_features)}\n"
            f"Missing in artifact: {missing_in_artifact}\n"
            f"Extra in artifact: {extra_in_artifact}\n"
            "Run: python main.py --mode train"
        )


# -------------------------------------------------------------------
# Locate Artifacts Directory
# -------------------------------------------------------------------

def resolve_artifacts_dir() -> Path:
    """
    Locate the directory containing trained artifacts.

    Artifacts include:
        - best_model.pkl
        - preprocessor.pkl

    This function checks multiple possible project paths so the
    script works regardless of where it is executed from.
    """

    candidates = [
        Path("artifacts"),                                    # project root
        Path(__file__).resolve().parent.parent / "artifacts",  # parent directory
        Path(__file__).resolve().parent / "artifacts",         # script directory
    ]

    for directory in candidates:
        if (directory / "best_model.pkl").exists() and (directory / "preprocessor.pkl").exists():
            return directory

    raise FileNotFoundError(
        "Artifacts not found: best_model.pkl and preprocessor.pkl are required."
    )


# -------------------------------------------------------------------
# Locate Input CSV File
# -------------------------------------------------------------------

def resolve_input_csv(input_csv: str | None = None) -> Path:
    """
    Locate input CSV containing new customer records.

    Priority:
        1. CLI provided path
        2. data/new_customers.csv
        3. new_customers.csv in root
    """

    if input_csv:
        path = Path(input_csv)

        if path.exists():
            return path

        raise FileNotFoundError(f"Input file not found: {path}")

    candidates = [
        Path("data/new_customers.csv"),
        Path("new_customers.csv"),
        Path(__file__).resolve().parent.parent / "data" / "new_customers.csv",
    ]

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "No input CSV found. Create `data/new_customers.csv`."
    )


# -------------------------------------------------------------------
# Input Preprocessing
# -------------------------------------------------------------------

def preprocess_input(raw_df: pd.DataFrame) -> pd.DataFrame:
    """
    Apply the same preprocessing logic used during training.

    Steps:
    - Remove target column if present
    - Remove identifier columns
    - Fix numeric fields
    - Convert categorical variables
    - Apply feature engineering
    """

    df = raw_df.copy()

    # Remove target column if present
    if "Churn" in df.columns:
        df = df.drop("Churn", axis=1)

    # Remove unique customer identifier
    if "customerID" in df.columns:
        df = df.drop("customerID", axis=1)

    # Convert TotalCharges to numeric
    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Convert SeniorCitizen to categorical values
    if "SeniorCitizen" in df.columns:
        df["SeniorCitizen"] = df["SeniorCitizen"].replace(
            {0: "No", 1: "Yes", "0": "No", "1": "Yes"}
        )

    # Apply custom engineered features used in training
    df = add_engineered_features(df)

    return df


# -------------------------------------------------------------------
# Prediction Function
# -------------------------------------------------------------------

def predict_customers(
    model,
    preprocessor,
    input_df: pd.DataFrame,
    threshold: float = DEFAULT_THRESHOLD,
) -> pd.DataFrame:
    """
    Generate churn predictions for new customers.

    Pipeline:
        Raw Input
            ↓
        Preprocessing
            ↓
        Feature Transformation
            ↓
        Probability Prediction
            ↓
        Threshold Classification
    """

    # Apply preprocessing
    processed_df = preprocess_input(input_df)

    # Ensure feature alignment with training schema
    required_features = get_preprocessor_selected_features(preprocessor)

    required = set(required_features)

    missing = sorted(required.difference(processed_df.columns))

    if missing:
        raise ValueError(f"Missing required input columns: {missing}")

    processed_df = processed_df[required_features]

    # Transform features using saved preprocessor
    X_processed = preprocessor.transform(processed_df)

    # ---------------------------------------------------------------
    # Prediction Phase
    # ---------------------------------------------------------------

    if hasattr(model, "predict_proba"):

        # Get probability of churn class
        churn_proba = model.predict_proba(X_processed)[:, 1]

        # Convert probability to binary prediction
        churn_pred = (churn_proba >= threshold).astype(int)

    else:

        # For models without probability support
        churn_pred = model.predict(X_processed)

        churn_proba = np.full(shape=len(churn_pred), fill_value=np.nan)

    # ---------------------------------------------------------------
    # Construct Output DataFrame
    # ---------------------------------------------------------------

    result = processed_df.copy()

    result["churn_probability"] = churn_proba

    result["predicted_churn"] = churn_pred

    result["predicted_churn_label"] = result["predicted_churn"].map(
        {0: "No", 1: "Yes"}
    )

    return result


# -------------------------------------------------------------------
# End-to-End Prediction Pipeline
# -------------------------------------------------------------------

def run_prediction_pipeline(
    input_csv: str | None = None,
    output_csv: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
):
    """
    Execute the full inference workflow.

    Steps:
        1. Load trained model artifacts
        2. Load input data
        3. Run churn prediction
        4. Save results
    """

    # Locate artifacts directory
    artifacts_dir = resolve_artifacts_dir()

    # Load trained artifacts
    model = joblib.load(artifacts_dir / "best_model.pkl")
    preprocessor = joblib.load(artifacts_dir / "preprocessor.pkl")

    # Validate feature alignment
    validate_feature_alignment(preprocessor)

    # Load input data
    input_path = resolve_input_csv(input_csv)

    raw_input = pd.read_csv(input_path)

    # Generate predictions
    predictions = predict_customers(
        model,
        preprocessor,
        raw_input,
        threshold=threshold
    )

    # Determine output path
    if output_csv:
        output_path = Path(output_csv)
    else:
        output_path = artifacts_dir / "predictions.csv"

    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save predictions
    predictions.to_csv(output_path, index=False)

    # Print summary
    print(f"Input rows: {len(raw_input)}")
    print(f"Threshold: {threshold}")
    print(f"Predictions saved to: {output_path.resolve()}")
    print(predictions.head())


# -------------------------------------------------------------------
# CLI Entry Point
# -------------------------------------------------------------------

if __name__ == "__main__":

    # Create CLI argument parser
    parser = argparse.ArgumentParser(
        description="Predict customer churn from CSV input."
    )

    # Input CSV argument
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Path to input CSV (default: data/new_customers.csv)",
    )

    # Output CSV argument
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save predictions CSV",
    )

    # Probability threshold argument
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help="Probability threshold for class 1",
    )

    args = parser.parse_args()

    # Run full prediction pipeline
    run_prediction_pipeline(
        input_csv=args.input,
        output_csv=args.output,
        threshold=args.threshold,
    )