# data_preprocessing.py

from pathlib import Path
import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.feature_selection import chi2

from feature_engineering import add_engineered_features


# ---------------------------------------------------------------------
# Data Loading Configuration
# ---------------------------------------------------------------------

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "WA_Fn-UseC_-Telco-Customer-Churn.csv"
df = pd.read_csv(DATA_PATH)


# ---------------------------------------------------------------------
# Data Cleaning & Feature Engineering
# ---------------------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Applies dataset-specific preprocessing steps:
        - Converts monetary columns to numeric with safe coercion
        - Maps binary indicators to categorical labels
        - Removes non-informative identifier columns
        - Adds engineered domain-specific features
    """
    df = df.copy()

    # Convert TotalCharges to numeric (invalid parsing coerced to NaN → filled with 0)
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce").fillna(0)

    # Convert binary indicator to categorical representation
    df["SeniorCitizen"] = df["SeniorCitizen"].map({0: "No", 1: "Yes"})

    # Remove unique identifier (non-predictive)
    df = df.drop("customerID", axis=1)

    # Add custom engineered features
    df = add_engineered_features(df)

    return df


# ---------------------------------------------------------------------
# Feature Selection
# ---------------------------------------------------------------------

def select_features_by_pearson_chi2(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    numeric_candidates: list,
    categorical_candidates: list,
    corr_threshold: float = 0.05,
    pvalue_threshold: float = 0.05,
):
    """
    Performs univariate feature selection separately for numeric and categorical features.

    Numeric Features:
        - Computes Pearson correlation with the binary target.
        - Selects features whose absolute correlation exceeds the specified threshold.

    Categorical Features:
        - Applies One-Hot Encoding.
        - Performs Chi-square test against the target.
        - Selects a feature if at least one encoded category achieves
          a statistically significant p-value.

    Feature selection is performed strictly on training data to prevent data leakage.
    """

    # Ensure only valid columns present in training data are considered
    numeric_candidates = [c for c in numeric_candidates if c in X_train.columns]
    categorical_candidates = [c for c in categorical_candidates if c in X_train.columns]

    # ----- Univariate selection using Pearson correlation (numeric features) -----

    selected_numeric = []
    numeric_corr = {}

    for col in numeric_candidates:

        # Skip constant features
        if X_train[col].nunique() <= 1:
            numeric_corr[col] = 0.0
            continue

        corr = np.corrcoef(X_train[col], y_train)[0, 1]
        corr = 0.0 if np.isnan(corr) else float(corr)

        numeric_corr[col] = corr

        if abs(corr) >= corr_threshold:
            selected_numeric.append(col)

    # ----- Univariate selection using Chi-square test (categorical features) -----

    selected_categorical = []
    categorical_pvalues = {}

    if categorical_candidates:

        ohe = OneHotEncoder(handle_unknown="ignore")
        X_cat = ohe.fit_transform(X_train[categorical_candidates])

        _, p_values = chi2(X_cat, y_train)
        feature_names = ohe.get_feature_names_out(categorical_candidates)

        for col in categorical_candidates:

            # Identify encoded columns corresponding to the original feature
            idx = [
                i for i, name in enumerate(feature_names)
                if name.startswith(f"{col}_")
            ]

            if not idx:
                continue

            # Use the minimum p-value across categories as representative signal
            col_p = float(np.min(p_values[idx]))
            categorical_pvalues[col] = col_p

            if col_p < pvalue_threshold:
                selected_categorical.append(col)

    # Fallback mechanism: retain all candidates if no feature meets threshold
    # Prevents downstream pipeline failures due to empty feature sets
    if not selected_numeric:
        selected_numeric = numeric_candidates.copy()

    if not selected_categorical:
        selected_categorical = categorical_candidates.copy()

    diagnostics = {
        "numeric_corr": numeric_corr,
        "categorical_pvalues": categorical_pvalues,
    }

    return selected_numeric, selected_categorical, diagnostics


# ---------------------------------------------------------------------
# Preprocessing Pipeline
# ---------------------------------------------------------------------

def create_preprocessing_pipeline(
    numeric_features=None,
    categorical_features=None,
):
    """
    Builds a ColumnTransformer-based preprocessing pipeline:
        - Standard scaling for numeric features
        - One-hot encoding (drop first to avoid multicollinearity)
    """

    if numeric_features is None:
        numeric_features = SELECTED_NUMERIC_FEATURES

    if categorical_features is None:
        categorical_features = SELECTED_CATEGORICAL_FEATURES

    return ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), categorical_features),
    ])


# ---------------------------------------------------------------------
# Train-Test Split
# ---------------------------------------------------------------------

def prepare_data():
    """
    Cleans raw dataset and performs stratified train-test split.
    Target encoding is applied after cleaning.
    """

    df_clean = clean_data(df)

    X = df_clean.drop("Churn", axis=1)
    y = LabelEncoder().fit_transform(df_clean["Churn"])

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------
# Execution: Data Preparation & Feature Selection
# ---------------------------------------------------------------------

# Step 1: Train-test split
X_train, X_test, y_train, y_test = prepare_data()


# Step 2: Define candidate feature pools
NUMERIC_CANDIDATES = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
    "avg_monthly_spend",
    "service_count",
]

CATEGORICAL_CANDIDATES = [
    "Contract",
    "InternetService",
    "PaymentMethod",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "PhoneService",
    "MultipleLines",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "PaperlessBilling",
    "is_month_to_month",
    "is_electronic_check",
    "tenure_group",
]


# Step 3: Perform feature selection using training data only (prevents leakage)
(
    SELECTED_NUMERIC_FEATURES,
    SELECTED_CATEGORICAL_FEATURES,
    FEATURE_SELECTION_DIAGNOSTICS,
) = select_features_by_pearson_chi2(
    X_train=X_train,
    y_train=y_train,
    numeric_candidates=NUMERIC_CANDIDATES,
    categorical_candidates=CATEGORICAL_CANDIDATES,
    corr_threshold=0.05,
    pvalue_threshold=0.05,
)


def get_selected_raw_features() -> list:
    """Return selected raw feature names in training order."""
    return list(SELECTED_NUMERIC_FEATURES) + list(SELECTED_CATEGORICAL_FEATURES)


if __name__ == "__main__":
    print("Selected numeric features:", SELECTED_NUMERIC_FEATURES)
    print("Selected categorical features:", SELECTED_CATEGORICAL_FEATURES)
    print(
        "Total selected raw features:",
        len(SELECTED_NUMERIC_FEATURES) + len(SELECTED_CATEGORICAL_FEATURES),
    )
