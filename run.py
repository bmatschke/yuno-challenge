"""Fit on earlier data, choose on validation, freeze, replay on later traffic."""
import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from approvals import (
    AS_OF,
    CELL,
    EMBARGO,
    KEY,
    REQUEST,
    TEST,
    VALID,
    make_model,
    prepare,
    read_extract,
    score,
    training,
)
from evaluation import (
    aggregate,
    alert_diagnostics,
    baselines,
    compare_alert_periods,
    mature_windows,
    paired_interval,
    reliability,
    summarize,
)


def cohorts(data):
    initial = training(data, VALID)
    val = data.loc[(data.created_at >= VALID) & (data.created_at < TEST - EMBARGO)]
    _, val = mature_windows(val, TEST)
    final = training(data, TEST)
    late = data.loc[data.created_at >= TEST]
    mature, test = mature_windows(late, AS_OF)
    for left, right in [(initial, val), (val, test), (final, test)]:
        assert set(left.payment_id).isdisjoint(right.payment_id)
        assert left.created_at.max() < right.created_at.min()
    print(
        "Initial fit / validation / final fit / test attempts:",
        *(len(x) for x in (initial, val, final, test)),
    )
    print("Test eligibility (nonempty windows)")
    rows = []
    for method, full in late.groupby("payment_method"):
        eligible = mature.loc[mature.payment_method == method]
        complete = test.loc[test.payment_method == method]
        rows.append(
            [
                method,
                len(full),
                full.groupby(KEY).ngroups,
                len(eligible),
                eligible.groupby(KEY).ngroups,
                (~eligible.known).sum(),
                len(complete),
                complete.groupby(KEY).ngroups,
            ]
        )
    print(
        pd.DataFrame(
            rows,
            columns=[
                "method",
                "all_rows",
                "all_windows",
                "due_rows",
                "due_windows",
                "unknown_due_rows",
                "comp_rows",
                "comp_windows",
            ],
        ).to_string(index=False)
    )
    return initial, val, final, mature, test


def choose(initial, val):
    results = []
    for c in (0.03, 0.3, 3.0):
        for include_bin in (False, True):
            model = make_model(c, include_bin).fit(initial[REQUEST], initial.y)
            w = aggregate(val, score(model, val))
            rmse = np.sqrt(((w.expected - w.observed) ** 2).mean())
            results.append((rmse, c, include_bin))
    candidates = pd.DataFrame(results, columns=["val_rmse", "C", "BIN"]).sort_values("val_rmse")
    print(candidates.to_string(index=False))
    _, c, include_bin = min(results)
    return c, include_bin


def replay(test, p_by_model, output):
    metrics, cells, bins = [], [], []
    cell_windows = aggregate(test, p_by_model["cell"])
    scopes = {
        "All": np.ones(len(test), dtype=bool),
        "Meridian": test.merchant_id.eq("m_meridian").to_numpy(),
    }
    for name, p in p_by_model.items():
        windows = aggregate(test, p).join(alert_diagnostics(test, p), validate="one_to_one")
        windows.to_csv(output / f"windows_{name}.csv")
        grouped = windows.groupby(CELL).agg(
            windows=("n", "size"),
            attempts=("n", "sum"),
            expected=("expected", "sum"),
            observed=("observed", "sum"),
        )
        grouped["bias_pp"] = (grouped.expected - grouped.observed) / grouped.attempts * 100
        cells.append(grouped.assign(model=name))
        for scope, select in scopes.items():
            w = (
                windows
                if scope == "All"
                else windows.xs("m_meridian", level="merchant_id", drop_level=False)
            )
            metrics.append(dict(scope=scope, model=name, **summarize(w, test.loc[select], p[select])))
            bins.append(reliability(w).assign(scope=scope, model=name))
            if name == "logistic":
                if scope == "Meridian":
                    timing = w.assign(
                        flags_at_close=w.tail_at_close <= 0.05, flags_due=w["tail"] <= 0.05
                    )
                    timing = timing.groupby("payment_method")[
                        ["n", "expected", "visible_at_close", "observed", "flags_at_close", "flags_due"]
                    ].sum()
                    print("Meridian approval counts and 5% flags at close vs due")
                    print(timing.round(2).to_string())
                ci = paired_interval(w, cell_windows.loc[w.index])
                print(scope, "paired day-bootstrap 95% interval for MAE(model) - MAE(cell):", ci)
                print(scope, "window size distribution:", w.n.value_counts().sort_index().to_dict())
    summary = pd.DataFrame(metrics).set_index(["scope", "model"]).sort_index()
    print(summary.T.round(5).to_string())
    print("Model window reliability")
    calibration = pd.concat(bins)
    print(calibration.loc[calibration.model == "logistic"].round(4).to_string())
    calibration.to_csv(output / "reliability.csv", index_label="expected_rate_band")
    summary.to_csv(output / "metrics.csv")
    detail = pd.concat(cells)
    detail.to_csv(output / "cells.csv")
    print("Model cell totals")
    print(detail.loc[detail.model == "logistic"].round(3).to_string())


def run(path, output):
    output.mkdir(parents=True, exist_ok=True)
    initial, val, final, mature, test = cohorts(prepare(read_extract(path)))
    c, include_bin = choose(initial, val)
    model = make_model(c, include_bin).fit(final[REQUEST], final.y)
    artifact = output / "approval_model.joblib"
    joblib.dump(model, artifact)
    restored = joblib.load(artifact)
    p = score(restored, test)
    # Exercise the same cold provider request in isolation, in a batch and after serialization.
    samples = test.groupby("payment_method").head(2)
    cold = test.loc[~test.provider.isin(final.provider.unique())].head(1)
    samples = pd.concat([cold, samples]).drop_duplicates("transaction_id")
    for idx in samples.index:
        position = test.index.get_loc(idx)
        np.testing.assert_allclose(score(model, test.loc[[idx]]), p[[position]], atol=1e-12, rtol=0)
        np.testing.assert_allclose(score(restored, test.loc[[idx]]), p[[position]], atol=1e-12, rtol=0)
    bounds = mature.assign(
        p=score(restored, mature), lower=mature.y * mature.known, unknown=~mature.known
    )
    print("All due attempts, including incomplete windows (approved count bounds)")
    for scope, s in [("All", bounds), ("Meridian", bounds.loc[bounds.merchant_id == "m_meridian"])]:
        print(
            scope,
            len(s),
            "expected",
            round(s.p.sum(), 2),
            "observed",
            s.lower.sum(),
            "to",
            s.lower.sum() + s.unknown.sum(),
        )
    replay(test, {**baselines(final, test), "logistic": p}, output)
    periods = compare_alert_periods(bounds.loc[bounds.merchant_id.eq("m_meridian")], AS_OF)
    periods.to_csv(output / "meridian_alert_periods.csv")
    print("Meridian cell half-hours with at least one 1% flag, actual vs all-failed outcomes")
    print(periods.to_string())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", nargs="?", type=Path, default=Path("transactions.csv"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        run(args.csv, args.output)
