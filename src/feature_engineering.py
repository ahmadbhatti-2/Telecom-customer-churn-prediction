# feature_engineering.py

# feature_engineering.py
"""
Feature engineering utilities for churn modeling.
"""

import numpy as np
import pandas as pd


def normalize_service_labels(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize service labels to avoid category fragmentation."""
    df = df.copy()
    service_cols = [
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]

    for col in service_cols:
        if col in df.columns:
            df[col] = df[col].replace({
                "No internet service": "No",
                "No phone service": "No",
            })

    return df


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create deterministic, leakage-free engineered features."""
    df = normalize_service_labels(df)

    df["avg_monthly_spend"] = np.where(
        df["tenure"] > 0,
        df["TotalCharges"] / df["tenure"],
        df["MonthlyCharges"],
    )

    df["is_month_to_month"] = np.where(df["Contract"] == "Month-to-month", "Yes", "No")
    df["is_electronic_check"] = np.where(df["PaymentMethod"] == "Electronic check", "Yes", "No")

    service_cols = [
        "PhoneService",
        "MultipleLines",
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ]
    available_service_cols = [c for c in service_cols if c in df.columns]
    df["service_count"] = (df[available_service_cols] == "Yes").sum(axis=1)

    df["tenure_group"] = pd.cut(
        df["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-12", "13-24", "25-48", "49+"],
    ).astype(str)

    return df