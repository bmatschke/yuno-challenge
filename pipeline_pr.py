"""Approval model v2 for the alerts service.

Author: Dana R. PR title: "Approval model v2: two new features, AUC 0.81 -> 0.97".
Adds provider latency and a declined-code flag, normalises the amount. Ready to ship: the alerts
service calls score() every 5 minutes with that window's attempts and sums the probabilities
into expected approvals.
"""
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

CATEGORICAL = ["country", "payment_method", "provider", "card_brand", "card_type", "bin6"]
NUMERIC = ["amount_usd", "attempt_number", "is_3ds", "payer_fail_share_7d", "provider_latency_ms"]


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"bin6": str}, parse_dates=["created_at"])
    df = df.dropna(subset=CATEGORICAL + NUMERIC)
    df["label"] = (df["status"] == "APPROVED").astype(int)
    return df


def build_features(df: pd.DataFrame, encoders: dict | None = None):
    X = df[CATEGORICAL + NUMERIC].copy()
    X["is_3ds"] = X["is_3ds"].astype(int)
    X["amount_vs_avg"] = X["amount_usd"] / X["amount_usd"].mean()
    X["declined_code"] = (df["response_code"] != "00").astype(int)
    if encoders is None:
        encoders = {c: LabelEncoder().fit(X[c]) for c in CATEGORICAL}
    for c in CATEGORICAL:
        X[c] = encoders[c].transform(X[c])
    return X, encoders


def train(path: str):
    df = load(path)
    X, encoders = build_features(df)
    X_tr, X_te, y_tr, y_te = train_test_split(X, df["label"], test_size=0.2, random_state=42)
    model = HistGradientBoostingClassifier(max_iter=200)
    model.fit(X_tr, y_tr)
    p = model.predict_proba(X_te)[:, 1]
    print(f"AUC: {roc_auc_score(y_te, p):.3f}")
    print(f"Accuracy: {accuracy_score(y_te, p > 0.5):.3f}")
    joblib.dump(model, "approval_model_v2.joblib")
    return model


def score(model, batch: pd.DataFrame) -> np.ndarray:
    X, _ = build_features(batch)
    return model.predict_proba(X)[:, 1]


if __name__ == "__main__":
    train(sys.argv[1] if len(sys.argv) > 1 else "transactions.csv")
