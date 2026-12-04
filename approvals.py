"""Attempt eligibility, label timing and the request-time scorer."""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder

CELL = ["merchant_id", "country", "payment_method", "provider"]
KEY = ["window", *CELL]
GRACE = {"CARD": pd.Timedelta(minutes=1), "PIX": pd.Timedelta(minutes=20), "OXXO": pd.Timedelta(days=3)}
VALID = pd.Timestamp("2026-09-28", tz="UTC")
TEST = pd.Timestamp("2026-10-12", tz="UTC")
AS_OF = pd.Timestamp("2026-10-26", tz="UTC")
EMBARGO = pd.Timedelta(hours=1)
REQUEST = [
    *CELL,
    "created_at",
    "card_brand",
    "card_type",
    "issuer_country",
    "bin6",
    "amount_usd",
    "installments",
    "attempt_number",
    "payer_attempts_7d",
    "payer_fail_share_7d",
]


def read_extract(path):
    return pd.read_csv(
        path,
        dtype={"bin6": "string", "response_code": "string"},
        parse_dates=["created_at", "updated_at"],
    )


def prepare(raw):
    data = raw.drop_duplicates().copy()
    if (
        data.transaction_id.duplicated().any()
        or data.duplicated(["payment_id", "attempt_number"]).any()
    ):
        raise ValueError("Conflicting attempt records require reconciliation")
    data = data.loc[~data.is_test].sort_values(["created_at", "transaction_id"]).copy()
    if (
        not data.payment_method.isin(GRACE).all()
        or not data.status.isin(["APPROVED", "DECLINED", "ERROR", "PENDING"]).all()
    ):
        raise ValueError("New payment method or status requires an explicit outcome contract")
    data["window"] = data.created_at.dt.floor("5min")
    data["close"] = data.window + pd.Timedelta(minutes=5)
    data["due"] = data.close + data.payment_method.map(GRACE)
    data["known"] = data.status.ne("PENDING") & data.updated_at.le(data.due)
    data["y"] = data.status.eq("APPROVED").astype(int)
    return data


def training(data, cutoff):
    return data.loc[(data.created_at < cutoff - EMBARGO) & (data.due <= cutoff) & data.known]


def request_features(batch):
    """Pure per-request transform, shared by fitting, replay and serving."""
    f = batch[
        ["merchant_id", "country", "payment_method", "provider", "card_brand", "card_type"]
    ].copy()
    f["bin6"] = batch.bin6.astype("string")
    f["route"] = f.country + "|" + f.payment_method + "|" + f.provider
    f["hour_block"] = (pd.to_datetime(batch.created_at, utc=True).dt.hour // 6).astype(str)
    card = batch.payment_method.eq("CARD")
    f["issuer_location"] = np.select(
        [~card, batch.issuer_country.isna(), batch.issuer_country.eq(batch.country).fillna(False)],
        ["non-card", "unknown", "domestic"],
        default="foreign",
    )
    f["attempt"] = batch.attempt_number.clip(upper=3).astype(str)
    f["installments"] = batch.installments.astype(str)
    f = f.fillna("missing")
    f["log_amount"] = np.log1p(batch.amount_usd)
    f["card_log_amount"] = f.log_amount * card
    f["log_history"] = np.log1p(batch.payer_attempts_7d)
    f["fail_share"] = batch.payer_fail_share_7d.fillna(0.5)
    f["share_missing"] = batch.payer_fail_share_7d.isna().astype(int)
    return f


def make_model(c, include_bin):
    cats = [
        "merchant_id",
        "country",
        "payment_method",
        "provider",
        "card_brand",
        "card_type",
        "route",
        "hour_block",
        "issuer_location",
        "attempt",
        "installments",
    ]
    if include_bin:
        cats.append("bin6")
    nums = ["log_amount", "card_log_amount", "log_history", "fail_share", "share_missing"]
    encode = ColumnTransformer(
        [("categories", OneHotEncoder(handle_unknown="ignore"), cats), ("numbers", "passthrough", nums)]
    )
    return Pipeline(
        [
            ("features", FunctionTransformer(request_features)),
            ("encode", encode),
            ("model", LogisticRegression(C=c, solver="lbfgs", max_iter=3500, tol=1e-6)),
        ]
    )


def score(model, requests):
    """One P(approved) per real attempt. Input contains only pre-dispatch fields."""
    if requests.empty:
        return np.empty(0)
    return model.predict_proba(requests[REQUEST])[:, 1]
