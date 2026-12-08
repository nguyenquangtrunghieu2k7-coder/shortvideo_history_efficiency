"""Vector figures for measured scalability and the matched canonical frontier."""

import matplotlib.pyplot as plt
import pandas as pd

from scripts.scientific_figures import OUT, FIXED, FULL, INK, TEAL, RUST, save

DATA = OUT/"scalability"
COLOR = {"fixed_50": FIXED, "fixed_2048": FULL, "budget_30": TEAL, "budget_50": "#2B60A0"}
LABEL = {"fixed_50": "Fixed-50", "fixed_2048": "Full-2048", "budget_30": "Global Budget-30",
         "budget_50": "Global Budget-50"}


def concurrency():
    table = pd.read_csv(DATA/"concurrency_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.4), layout="constrained")
    panels = [
        ("rps", "Achieved throughput (requests/s)"), ("p95_ms", "Median trial p95 latency (ms)"),
        ("mean_model_ms", "Mean model interval (ms/request)"),
        ("container_cpu_pct_of_one_core", "Container CPU (% of one core)"),
    ]
    for ax, (metric, unit) in zip(axes.flat, panels):
        for p, r in table.groupby("profile"):
            ax.plot(r.workers, r[metric], "o-", color=COLOR[p], label=LABEL[p])
        ax.set(xlabel="Closed-loop workers", ylabel=unit, xticks=[1,4,8,16,32])
        if metric in ("p95_ms", "mean_model_ms"):
            ax.set_yscale("log")
    fig.suptitle("Global Docker concurrency · three matched 256-example repeats")
    fig.legend(handles=axes[0, 0].get_legend_handles_labels()[0], loc="outside lower center", ncol=3, frameon=False)
    save(fig, "final_concurrency")


def traffic():
    offered = pd.read_csv(DATA/"offered_summary.csv")
    sustained = pd.read_csv(DATA/"sustained_windows.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4), layout="constrained")
    axis = axes[0, 0]
    lim = float(offered.offered_rps.max())
    axis.plot([lim*.2, lim], [lim*.2, lim], color="#A6ACB7", ls=":", label="Offered equals achieved")
    for policy, data in offered.groupby("profile"):
        data = data.sort_values("offered_rps")
        color = COLOR[policy]
        axis.plot(data.offered_rps, data.achieved_rps_during_offering, "o-", color=color, label=LABEL[policy])
        axes[0, 1].plot(data.offered_rps, data.drop_pct, "o-", color=color)
    for policy, data in sustained.groupby("profile"):
        axes[1, 0].plot(data.offset_s, data.rps, "o-", color=COLOR[policy])
        axes[1, 1].plot(data.offset_s, data.p95_ms, "o-", color=COLOR[policy])
    axis.set(xlabel="Offered rate (requests/s)", ylabel="Completed during offering (requests/s)")
    axes[0, 1].set(xlabel="Offered rate (requests/s)", ylabel="Queue drops (% of offered)")
    axes[1, 0].set(xlabel="Sustained window start (s)", ylabel="Completions / second in 30 s bin")
    axes[1, 1].set(xlabel="Sustained window start (s)", ylabel="30 s p95 response latency (ms)")
    fig.suptitle("Bounded open-loop admission and two 300-second sustained runs")
    fig.legend(handles=axis.get_legend_handles_labels()[0], loc="outside lower center", ncol=3, frameon=False)
    save(fig, "final_offered_sustained")


def storage():
    frame = pd.read_csv(DATA/"storage_summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 6.1), layout="constrained")
    build = frame.drop_duplicates("scale").sort_values("scale")
    axes[0, 0].plot(build.scale, build.snapshot_bytes/1024**2, "o-", color=INK)
    axes[0, 1].plot(build.scale, build.build_verify_s, "o-", color=INK)
    axes[0, 0].set_ylabel("Signed snapshot (MiB)")
    axes[0, 1].set_ylabel("Build and structural verification (s)")
    for (profile, working_set), rows in frame.groupby(["profile", "working_set"]):
        rows = rows.sort_values("scale")
        style = "-" if working_set == "fixed" else "--"
        tag = LABEL[profile] + " · " + working_set
        axes[1, 0].plot(rows.scale, rows.native_index_p95_ms, color=COLOR[profile], ls=style, marker="o", label=tag)
        axes[1, 1].plot(rows.scale, rows.p95_ms, color=COLOR[profile], ls=style, marker="o")
    axes[1, 0].set_ylabel("Native indexed lookup p95 (ms)")
    axes[1, 1].set_ylabel("Docker HTTP median p95 (ms)")
    for ax in axes.flat:
        ax.set(xlabel="Snapshot cardinality multiplier", xticks=[1,2,5,10])
    fig.suptitle("Synthetic cardinality only · fixed and expanding keyspace workloads")
    fig.legend(handles=axes[1, 0].get_legend_handles_labels()[0], loc="outside lower center", ncol=2, frameon=False)
    save(fig, "final_storage_cardinality")


def measured_frontier():
    frame = pd.read_csv(OUT/"frontier/measured_canonical_pareto.csv")
    native = frame.query("suite=='Matched native CPU' and quality_metric=='auc'")
    metrics = [("p95_ms","Median trial p95 latency (ms)"), ("rps","Throughput (requests/s)"),
               ("mean_selector_ms","Mean selector interval (ms/request)"),
               ("cpu_seconds_per_request","Process CPU (ms/request)")]
    styles = {"global": (TEAL, "o"), "m4": (FIXED, "s"), "m5": (RUST, "^")}
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 6.3), layout="constrained")
    for ax, (metric, label) in zip(axes.flat, metrics):
        points = native.loc[native.resource_metric.eq(metric)].copy()
        if metric == "cpu_seconds_per_request":
            points["resource"] *= 1000
        frontier = points.loc[points.non_dominated].sort_values("resource")
        ax.plot(frontier.resource, frontier.quality, ls=":", color="#758095", label="Observed frontier")
        for group, rows in points.groupby("engine"):
            c, m = styles[group]
            ax.scatter(rows.resource, rows.quality, color=c, marker=m, s=36, label=group.upper())
        ax.set(xlabel=label, ylabel="AUC on matched sample")
    fig.suptitle("Matched native CPU HTTP frontier · optimized engines, 256 common examples")
    fig.legend(handles=axes[0, 0].get_legend_handles_labels()[0], loc="outside lower center", ncol=4, frameon=False)
    save(fig, "final_measured_frontier")


if __name__ == "__main__":
    concurrency()
    traffic()
    storage()
    measured_frontier()
