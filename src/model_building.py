# model_building.py

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier


def build_models():
    return {
        "LogisticRegression": LogisticRegression(random_state=42, max_iter=1000),
        "RandomForest": RandomForestClassifier(random_state=42),
        "XGBoost": XGBClassifier(
            random_state=42,
            objective="binary:logistic",
            eval_metric="logloss",
            n_jobs=-1,
        ),
    }


if __name__ == "__main__":
    models = build_models()
    print("Models created:", list(models.keys()))
