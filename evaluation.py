"""Out-of-time replay at the same grain as paging."""
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from approvals import CELL, GRACE, KEY


def baselines(train, test):
    rate = train.y.mean()
    # Back off to the same merchant, country and method for a previously unseen provider.
    parent = CELL[:-1]
    prior = test.join(train.groupby(parent).y.mean().rename("parent"), on=parent).parent.fillna(rate)
    stats = test[CELL].join(train.groupby(CELL).y.agg(["sum", "count"]), on=CELL)
    smoothed = (stats["sum"].fillna(0) + 20 * prior) / (stats["count"].fillna(0) + 20)
    return {"global": np.full(len(test), rate), "cell": smoothed.to_numpy()}


def mature_windows(data, end):
    mature = data.loc[data.due <= end]
    complete = mature.groupby(KEY).known.transform("all")
    return mature, mature.loc[complete]


def aggregate(data, p):
    frame = data[KEY + ["y"]].assign(p=p)
    return frame.groupby(KEY, sort=True).agg(
        n=("p", "size"), expected=("p", "sum"), observed=("y", "sum")
    )


def count_distribution(probabilities):
    # Probability mass function of the count, conditional on independent Bernoulli attempts.
    distribution = np.array([1.0])
    for p in probabilities:
        distribution = np.convolve(distribution, [1 - p, p])
    return distribution


def alert_diagnostics(data, p):
    frame = data[KEY + ["y"]].assign(p=p, visible=data.y * data.updated_at.le(data.close))
    result = []
    for key, group in frame.groupby(KEY, sort=True):
        probs = group.p.to_numpy()
        cdf = count_distribution(probs).cumsum()
        null_05 = cdf[cdf <= 0.05].max(initial=0.0)
        visible = int(group.visible.sum())
        result.append((*key, cdf[int(group.y.sum())], cdf[0], null_05, visible, cdf[visible]))
    return pd.DataFrame(
        result, columns=KEY + ["tail", "zero_tail", "null_05", "visible_at_close", "tail_at_close"]
    ).set_index(KEY)


def summarize(w, data, p):
    error = w.expected - w.observed
    multiple = w.n.gt(1)
    return dict(
        attempts=len(data),
        windows=len(w),
        observed=int(w.observed.sum()),
        expected=w.expected.sum(),
        bias_pp=100 * error.sum() / w.n.sum(),
        mae=error.abs().mean(),
        multi_attempt_windows=int(multiple.sum()),
        multi_attempt_mae=error[multiple].abs().mean(),
        rmse=np.sqrt((error**2).mean()),
        bias_per_window=error.mean(),
        p95_deficit=error.quantile(0.95),
        flags_05=(w["tail"] <= 0.05).sum(),
        flags_01=(w["tail"] <= 0.01).sum(),
        detectable_01=(w.zero_tail <= 0.01).sum(),
        null_flags_05=w.null_05.sum(),
        brier=brier_score_loss(data.y, p),
        logloss=log_loss(data.y, p),
        auc=roc_auc_score(data.y, p),
    )


def compare_alert_periods(mature, cutoff):
    """Compare two alert rules on identical complete, nonempty half-hours per cell."""
    block = pd.Timedelta(minutes=30)
    data = mature.assign(half_hour=mature.created_at.dt.floor("30min"))
    block_due = data.half_hour + block + data.payment_method.map(GRACE)
    complete = data.groupby(["half_hour", *CELL]).known.transform("all")
    data = data.loc[block_due.le(cutoff) & complete]

    rows = []
    for minutes in (5, 30):
        window = data.created_at.dt.floor(f"{minutes}min")
        batch = data.assign(window=window, close=window + pd.Timedelta(minutes=minutes))
        w = alert_diagnostics(batch, batch.p).reset_index()
        flags = w.assign(
            half_hour=pd.to_datetime(w.window, utc=True).dt.floor("30min"),
            observed_flag=w["tail"].le(0.01),
            all_failed_flag=w.zero_tail.le(0.01),
        )
        blocks = flags.groupby(["half_hour", *CELL])[["observed_flag", "all_failed_flag"]].any()
        rows.append(
            {
                "rule_minutes": minutes,
                "attempts": len(data),
                "cell_half_hours": len(blocks),
                "blocks_flagged_observed": int(blocks.observed_flag.sum()),
                "blocks_flagged_all_failed": int(blocks.all_failed_flag.sum()),
            }
        )
    return pd.DataFrame(rows).set_index("rule_minutes")


def reliability(w):
    # Bin windows by expected approval *rate*. Report weighted rates within each band.
    bands = pd.cut(w.expected / w.n, [0, 0.4, 0.6, 0.8, 1], include_lowest=True)
    tab = w.groupby(bands, observed=True).agg(
        windows=("n", "size"),
        attempts=("n", "sum"),
        expected=("expected", "sum"),
        observed=("observed", "sum"),
    )
    tab["expected_rate"] = tab.expected / tab.attempts
    tab["observed_rate"] = tab.observed / tab.attempts
    return tab


def paired_interval(model, baseline):
    """Resample entire UTC days together across models; interval for the MAE difference."""
    if not model.index.equals(baseline.index):
        raise ValueError("Paired windows differ")
    diff = (model.expected - model.observed).abs() - (baseline.expected - baseline.observed).abs()
    daily = diff.groupby(diff.index.get_level_values("window").floor("D")).agg(["sum", "count"])
    draws = np.random.default_rng(42).integers(0, len(daily), size=(10000, len(daily)))
    estimates = daily["sum"].to_numpy()[draws].sum(axis=1) / daily["count"].to_numpy()[draws].sum(
        axis=1
    )
    return np.quantile(estimates, [0.025, 0.975])
