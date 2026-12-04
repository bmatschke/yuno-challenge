"""Reproduce data checks, PR demonstrations and the Nova routing comparison."""
import argparse
from pathlib import Path
import os
import subprocess
import sys
import tempfile

import joblib

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

import pipeline_pr as pr
from approvals import AS_OF, REQUEST, TEST, VALID, prepare, read_extract, training


def audit_history(unique):
    """Reconstruct both history fields independently from timestamps and final status updates."""
    ordered = unique.sort_values(["payer_id", "created_at"])
    created = ordered.created_at.to_numpy(dtype="datetime64[s]").astype("int64")
    updated = ordered.updated_at.to_numpy(dtype="datetime64[s]").astype("int64")
    terminal = ordered.status.ne("PENDING").to_numpy()
    failed = ordered.status.isin(["DECLINED", "ERROR"]).to_numpy()
    counts = np.zeros(len(ordered), dtype=int)
    shares = np.full(len(ordered), np.nan)
    for idx in ordered.groupby("payer_id", sort=False).indices.values():
        times = created[idx]
        cutoff = times - 3600
        start = times.searchsorted(times - 7 * 86400)
        stop = times.searchsorted(cutoff, side="right")
        counts[idx] = stop - start
        for j in np.flatnonzero(stop > start):
            prior = idx[start[j] : stop[j]]
            resolved = prior[terminal[prior] & (updated[prior] <= cutoff[j])]
            if len(resolved):
                shares[idx[j]] = failed[resolved].mean()
    same_count = counts == ordered.payer_attempts_7d
    same_share = np.isclose(shares, ordered.payer_fail_share_7d, atol=0.000051, rtol=0, equal_nan=True)
    print("History count / fail-share matches:", same_count.sum(), same_share.sum(), "/", len(ordered))
    print(pd.crosstab(ordered.payer_attempts_7d.eq(0), ordered.payer_fail_share_7d.isna()))


def describe(raw, d):
    unique = raw.drop_duplicates()
    print(
        "Raw / exact duplicates / unique / test / real:",
        len(raw),
        raw.duplicated().sum(),
        len(unique),
        unique.is_test.sum(),
        len(d),
    )
    print("Duplicate IDs after deduplication:", unique.transaction_id.duplicated().sum())
    print("Unique test traffic:")
    print(
        unique.loc[unique.is_test]
        .groupby(["merchant_id", "status", "amount_usd"])
        .payer_id.agg(["size", "nunique"])
    )
    print(pd.crosstab(d.payment_method, d.status))
    print(pd.crosstab(d.merchant_id, d.country))
    print(pd.crosstab(d.country, d.currency))
    print("Attempt number vs terminal approval on real traffic:")
    print(d.loc[d.known].groupby("attempt_number").y.agg(["size", "mean"]))
    times = d.groupby("payment_id").created_at.agg(["min", "max"])
    print("Max time between first and last attempt:", (times["max"] - times["min"]).max())
    print("PENDING created_at span")
    print(d.loc[d.status == "PENDING"].groupby("payment_method").created_at.agg(["min", "max"]))
    done = d.loc[d.status != "PENDING"].copy()
    done["delay_s"] = (done.updated_at - done.created_at).dt.total_seconds()
    done["after_close"] = done.updated_at.gt(done.close)
    print("Terminal outcome delay and late approvals at the original 5-minute close")
    print(done.groupby("payment_method").delay_s.agg(["median", "max"]))
    print("Max terminal delay visible before validation:")
    print(done.loc[done.updated_at < VALID].groupby("payment_method").delay_s.max())
    print(done.loc[done.y.eq(1)].groupby("payment_method").after_close.agg(["sum", "size", "mean"]))
    voucher = d.loc[d.payment_method == "OXXO"].copy()
    print("OXXO status by cohort maturity at extract cutoff")
    print(pd.crosstab(voucher.due.le(AS_OF), voucher.status))
    print("Post-response fields")
    print(pd.crosstab(unique.response_code, unique.status))
    print(d.loc[d.payment_method == "CARD"].groupby("status").provider_latency_ms.median())
    lifetime = unique.status.eq("APPROVED").groupby(unique.payer_id).transform("sum")
    print(
        "Full-extract payer approvals reproduced:", lifetime.eq(unique.payer_lifetime_approvals).sum()
    )
    singles = unique.groupby("payer_id").payer_id.transform("size").eq(1)
    print(
        "Singletons whose lifetime feature equals their label:",
        lifetime[singles].eq(unique.status[singles].eq("APPROVED")).sum(),
        "/",
        singles.sum(),
    )
    audit_history(unique)
    tr = training(d, VALID).copy()
    print("Pre-validation feature evidence (terminal, mature fit rows):")
    print(tr.groupby("payment_method")[["card_type", "card_brand", "bin6", "issuer_country"]].count())
    tr["amount_quartile"] = pd.qcut(tr.amount_usd, 4)
    tr["hour_block"] = tr.created_at.dt.hour // 6
    tr["issuer_location"] = np.where(
        tr.payment_method.ne("CARD"),
        "non-card",
        np.where(tr.country.eq(tr.issuer_country), "domestic", "foreign"),
    )
    for field in [
        "merchant_id",
        "payment_method",
        "attempt_number",
        "installments",
        "hour_block",
        "amount_quartile",
        "issuer_location",
        "card_brand",
        "card_type",
    ]:
        print(tr.groupby(field, observed=True).y.agg(["size", "mean"]).round(4).T)
    print("3DS request timing unspecified; flag by method:", pd.crosstab(tr.payment_method, tr.is_3ds))
    print("Real distinct BINs:", d.bin6.nunique())
    print(
        "ORBITPAY first creation / count:",
        d.loc[d.provider.eq("ORBITPAY"), "created_at"].min(),
        d.provider.eq("ORBITPAY").sum(),
    )


def review(path):
    kept = pr.load(str(path))
    print(
        "PR retained rows / duplicate IDs / pending / test / approval rate:",
        len(kept),
        kept.transaction_id.duplicated().sum(),
        kept.status.eq("PENDING").sum(),
        kept.is_test.sum(),
        kept.label.mean(),
    )
    print(kept.groupby("payment_method").size())
    x, _ = pr.build_features(kept)
    train_idx, test_idx = train_test_split(kept.index, test_size=0.2, random_state=42)
    tr, te = kept.loc[train_idx], kept.loc[test_idx]
    print(
        "PR split shared payment IDs / transaction IDs:",
        len(set(tr.payment_id) & set(te.payment_id)),
        len(set(tr.transaction_id) & set(te.transaction_id)),
    )
    print("PR training max date / evaluation min date:", tr.created_at.max(), te.created_at.min())
    print(
        "Random split ORBITPAY train / test rows:",
        tr.provider.eq("ORBITPAY").sum(),
        te.provider.eq("ORBITPAY").sum(),
    )
    with tempfile.TemporaryDirectory() as tmp:
        env = {
            **os.environ,
            "OMP_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
        }
        subprocess.run([sys.executable, pr.__file__, str(path)], cwd=tmp, env=env, check=True)
        model = joblib.load(Path(tmp) / "approval_model_v2.joblib")
    print(
        "Response flag alone, approval AUC:",
        roc_auc_score(te.label, 1 - x.loc[test_idx, "declined_code"]),
    )
    for cols in [["declined_code"], ["declined_code", "provider_latency_ms"]]:
        safe_x = x.drop(columns=cols)
        m = clone(model).set_params(random_state=42).fit(safe_x.loc[train_idx], tr.label)
        print(
            "Same PR split without",
            cols,
            "AUC:",
            roc_auc_score(te.label, m.predict_proba(safe_x.loc[test_idx])[:, 1]),
        )
    one = kept.loc[(kept.provider == "PAYNOVA") & (kept.amount_usd > 100)].iloc[:1]
    solo, _ = pr.build_features(one)
    print("Same row full vs singleton (PR), provider / relative amount:")
    print(
        pd.concat([x.loc[one.index], solo], keys=["full", "singleton"])[["provider", "amount_vs_avg"]]
    )
    train_only = kept.loc[kept.created_at < TEST]
    _, past = pr.build_features(train_only)
    cold = kept.loc[kept.provider == "ORBITPAY"].iloc[:1]
    try:
        pr.build_features(cold, past)
    except ValueError as e:
        print("Fresh ORBITPAY with frozen pre-Oct-12 PR encoders:", e)
    try:
        pr.score(model, one[REQUEST + ["is_3ds"]])
    except KeyError as e:
        print("Original score() on a pre-dispatch request:", e)


def standardized(table):
    weights = table["n"].sum(axis=1) / table["n"].to_numpy().sum()
    return table["rate"].mul(weights, axis=0).sum()


def nova(d):
    n = d.loc[
        d.merchant_id.eq("m_nova")
        & d.country.eq("MX")
        & d.payment_method.eq("CARD")
        & d.known
        & d.due.le(AS_OF)
    ].copy()
    n["foreign"] = n.issuer_country.ne("MX")
    n["prepaid"] = n.card_type.eq("PREPAID")
    print("Nova MX card observed approval by provider")
    print(n.groupby("provider").y.agg(["size", "sum", "mean"]))
    for label, subset in [("All attempts", n), ("First attempts", n.loc[n.attempt_number == 1])]:
        tab = subset.groupby(["foreign", "prepaid", "provider"]).y.agg(n="size", rate="mean").unstack()
        print(label, "\n", tab.round(4), "\nStandardized:\n", standardized(tab))
    print("Share foreign or prepaid:")
    print((n.foreign | n.prepaid).groupby(n.provider).mean())
    # Cluster bootstrap: a sampled payment brings all of its attempts and routing decisions.
    strata = n.groupby(["foreign", "prepaid"]).ngroup().to_numpy()
    groups = 2 * strata + n.provider.eq("PAYNOVA").to_numpy()
    payment, ids = pd.factorize(n.payment_id)
    rng = np.random.default_rng(42)
    diffs = []
    for _ in range(2000):
        weights = np.bincount(rng.integers(len(ids), size=len(ids)), minlength=len(ids))[payment]
        count = np.bincount(groups, weights=weights, minlength=8).reshape(4, 2)
        if count.min() == 0:
            continue
        successes = np.bincount(groups, weights=weights * n.y, minlength=8).reshape(4, 2)
        rates = successes / count
        diffs.append(np.average(rates[:, 1] - rates[:, 0], weights=count.sum(axis=1)))
    print(
        "Standardized PAYNOVA minus LUMEN, payment-bootstrap 95% interval (pp):",
        np.percentile(diffs, [2.5, 97.5]) * 100,
        "valid draws",
        len(diffs),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("transactions.csv"))
    path = parser.parse_args().csv.resolve()
    raw = read_extract(path)
    data = prepare(raw)
    describe(raw, data)
    with threadpool_limits(limits=1):
        review(path)
    nova(data)
