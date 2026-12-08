"""Calculations for displaying committed results and validation expectations."""

from itertools import product

import numpy as np
import pandas as pd

from dashboard.data_loader import KEY, TRIAL_KEY

BASELINES = ("fixed_50", "fixed_2048")
HIGHLIGHTS = ("fixed_50", "fixed_2048", "budget_30", "budget_50", "q0.9")


def pareto_mask(frame, cost, quality, *, higher_is_better):
    """Keep every non-dominated row, including exact ties and duplicate policies."""
    values = frame[[cost, quality]].to_numpy(dtype=float, copy=True)
    if higher_is_better:
        values[:, 1] *= -1
    no_worse = (values[:, None] <= values[None, :]).all(axis=2)
    strictly_better = (values[:, None] < values[None, :]).any(axis=2)
    return pd.Series(~(no_worse & strictly_better).any(axis=0), index=frame.index)


def relative_improvement(value, baseline, *, higher_is_better=False):
    if pd.isna(baseline) or baseline == 0:
        return np.nan
    difference = value - baseline if higher_is_better else baseline - value
    return 100 * difference / baseline


def quality_difference(value, baseline):
    return value - baseline


def relative_performance(selected, comparison, baseline, metric, *, higher_is_better=False):
    matched = comparison.loc[comparison.profile.eq(baseline), ["environment", "workers", metric]]
    pairs = selected.merge(
        matched.rename(columns={metric: "baseline_value"}), on=["environment", "workers"],
        how="left", validate="many_to_one",
    )
    sign = 1 if higher_is_better else -1
    pairs["improvement"] = (
        100 * sign * (pairs[metric] - pairs.baseline_value)
        / pairs.baseline_value.where(pairs.baseline_value.ne(0))
    )
    return pairs


def equivalent_policies(quality, plans):
    groups = {}
    for row in quality.itertuples():
        plan = plans.get(row.profile, row._asdict())
        a, b, p = (plan[k] for k in ("k_a", "k_b", "prob_b"))
        threshold = int(p * 2**64)
        identity = (a,) if a == b or threshold == 0 else (b,) if threshold == 2**64 else (a, b, threshold)
        groups.setdefault(identity, []).append(row.profile)
    return [group for group in groups.values() if len(group) > 1]


def benchmark_totals(summaries):
    return {
        "requests": sum(s["requests"] for s in summaries),
        "errors": sum(s["errors"] for s in summaries),
        "max_score_delta": max(s["max_score_delta"] for s in summaries),
        "environments": len({r["environment"] for s in summaries for r in s["scenarios"]}),
    }


def completeness(summary, trials):
    records = []
    for s in summary["scenarios"]:
        actual = trials.loc[trials.environment.eq(s["environment"])]
        planned = set(product(s["workers"], s["profiles"], range(1, s["repeats"] + 1)))
        keys = set(actual[KEY[1:] + ["repeat"]].itertuples(index=False, name=None))
        records.append({
            "Environment": s["environment"], "Expected trials": len(planned),
            "Actual trials": len(actual), "Missing": len(planned - keys),
            "Unexpected": len(keys - planned), "Duplicates": len(actual) - len(keys),
            "Requests per trial": s["sample"], "Expected requests": len(planned) * s["sample"],
            "Measured requests": int(actual.requests.sum()),
            "Wrong request count": int(actual.requests.ne(s["sample"]).sum()),
            "Errors": int(actual.errors.sum()),
        })
    return pd.DataFrame(records)


def timing_caveat(selected, windows):
    """Report uncertainty only for timing groups contributing to the current view."""
    flags = windows.loc[windows.disposition.eq("retained_overlap_uncertain")]
    keys = TRIAL_KEY if "repeat" in selected else KEY
    affected = flags.merge(selected[keys].drop_duplicates(), on=keys, how="inner")
    if affected.empty:
        return None
    return (
        f"Execution integrity · {len(affected)} retained local_direct trial(s) contribute to this "
        "timing selection and have sleep overlap that could not be resolved. "
        "Interpret these timings with that uncertainty. Confirmed interrupted trials use replacement measurements."
    )


def calibration_resources(table, plan):
    rows = {row["k"]: row for row in table["rows"]}
    a, b = rows[plan["k_a"]], rows[plan["k_b"]]
    p = plan["prob_b"]
    return {
        "Tokens": plan["expected_tokens"],
        "Logical payload bytes": 16 * plan["expected_tokens"],
        "Linear MACs": (1 - p) * a["mean_macs"] + p * b["mean_macs"],
    }
