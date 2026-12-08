"""Generate vector figures from aggregate scientific results only."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GLOBAL = ROOT / "reports/global_release_v1"
OUT = GLOBAL / "scientific_evaluation"
INK, INDIGO, TEAL, BLUE, RUST = "#212432", "#57438F", "#057D73", "#2B60A0", "#B25338"
FIXED, FULL = INDIGO, "#303F58"
POLICY_COLORS = {"recent_50": FIXED, "recent_2048": FULL, "global_budget_30": TEAL,
                 "global_budget_50": BLUE, "m4_random50": "#8F6F5C", "m4_merge": "#677587"}
LABELS = {"recent_50": "Fixed-50", "recent_2048": "Full-2048", "global_budget_30": "Global Budget-30",
          "global_budget_50": "Global Budget-50", "m4_random50": "Random-50", "m4_merge": "Token merging"}
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "text.color": INK, "axes.labelcolor": INK,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": .2,
    "axes.axisbelow": True, "svg.fonttype": "none", "svg.hashsalt": "global-scientific-evaluation", "pdf.fonttype": 42,
})


def save(fig, name):
    out = OUT/"figures"
    out.mkdir(exist_ok=True, parents=True)
    svg = out/f"{name}.svg"
    fig.savefig(svg, bbox_inches="tight", metadata={"Date": None})
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().splitlines())+"\n")
    fig.savefig(out/f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    plt.close(fig)


def dataset():
    bins = pd.read_csv(OUT/"dataset/history_distribution.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), layout="constrained", sharey=True)
    for ax, (protocol, title) in zip(axes, (
        ("ranker_consumed", "Ranker-consumed split keys"),
        ("chronological_phase7", "Separate chronological Phase 7 splits"),
    )):
        split = bins.query("protocol == @protocol and split != 'all'")
        for (name, rows), color in zip(split.groupby("split", sort=False), (INDIGO, TEAL, RUST)):
            share = 100*rows.examples/rows.examples.sum()
            ax.step(rows.lower_inclusive, share, where="post", color=color, lw=1.8, label=name.title())
            ax.scatter([2048], [share.iloc[-1]], color=color, s=16)
        ax.set(title=title, xlabel="History length (tokens)", xlim=(0, 2100), xticks=[0, 512, 1024, 1536, 2048])
    axes[0].set_ylabel("Examples in bin (%)")
    axes[1].legend(frameon=False)
    fig.suptitle("KuaiRand histories by split · 64-token bins and a separate cap point")
    save(fig, "history_distribution")


def fixed_grid(data):
    fixed = data.loc[data.policy.str.fullmatch(r"recent_\d+")].copy()
    fixed["k"] = fixed.policy.str.split("_").str[-1].astype(int)
    fixed = fixed.sort_values("k")
    x = np.arange(len(fixed))
    panels = [("auc", "AUC", 1), ("gauc", "gAUC", 1), ("logloss", "Log loss", 1),
              ("read_tokens", "Mean read tokens / request", 1),
              ("linear_macs", "Mean linear MACs (millions) / request", 1e6),
              ("logical_bytes", "Mean logical payload (kB) / request", 1000)]
    fig, axes = plt.subplots(2, 3, figsize=(11.8, 6.2), layout="constrained", sharex=True)
    for ax, (field, label, divisor) in zip(axes.flat, panels):
        ax.plot(x, fixed[field]/divisor, color=FIXED, marker="o", ms=4, lw=1.6)
        ax.set(ylabel=label, xticks=x, xticklabels=fixed.k)
        ax.yaxis.set_major_locator(MaxNLocator(5))
        ax.tick_params(axis="x", rotation=54)
    for ax in axes[1]:
        ax.set_xlabel("Nominal recent-K budget")
    fig.suptitle("Fixed truncation on 6,455 frozen examples · offline quality and resource proxies")
    save(fig, "fixed_k_quality_resources")


def policy_comparison(data):
    labels = {
        **LABELS, "recent_0": "No history", "m4_semantic50": "Semantic-50", "m4_adaptive": "Historical adaptive",
        "m4_prune": "Token pruning", "m4_hybrid": "Hybrid", "m6_m5_extra_trees__q0.9_cap50": "M6 learned / cap 50",
    }
    values = data.set_index("policy").loc[list(labels)].reset_index()
    y = np.arange(len(values))
    fig, (quality, resource) = plt.subplots(1, 2, figsize=(10.5, 5.8), layout="constrained", sharey=True)
    colors = [POLICY_COLORS.get(key, "#728094") for key in values.policy]
    quality.hlines(y, values.delta_auc_lo95, values.delta_auc_hi95, color=colors, lw=1.55)
    quality.scatter(values.delta_auc, y, c=colors, s=28, zorder=3)
    quality.axvline(0, color="#637083", lw=1, ls=":")
    quality.set(xlabel="Absolute ΔAUC versus Full-2048 (95% paired CI)",
                yticks=y, yticklabels=values.policy.map(labels))
    quality.invert_yaxis()
    resource.scatter(values.read_tokens, y, c=colors, marker="o", s=28, label="Read tokens")
    resource.scatter(values.model_tokens, y, c=colors, marker="x", s=32, label="Model tokens")
    resource.set(xlabel="Mean tokens / request", xscale="symlog")
    resource.legend(frameon=False)
    fig.suptitle("Representative history policies on the paired exploratory test")
    save(fig, "unified_policy_comparison")


def offline_frontiers(data):
    labels = {"auc": "AUC ↑", "gauc": "gAUC ↑", "logloss": "Log loss ↓"}
    fig, axes = plt.subplots(2, 3, figsize=(11.9, 6.7), layout="constrained")
    for c, (quality, y_label) in enumerate(labels.items()):
        for r, (resource, x_label) in enumerate((
            ("read_tokens", "Mean read tokens / request"), ("logical_bytes", "Mean logical payload (B / request)"),
        )):
            ax = axes[r, c]
            rows = data.query("quality_metric == @quality and resource_metric == @resource")
            fixed = rows[rows.policy.str.fullmatch(r"recent_\d+")].sort_values("resource")
            unified = rows.drop_duplicates(["resource", "quality"])
            frontier = unified.loc[unified.non_dominated].sort_values("resource")
            ax.scatter(unified.resource, unified.quality, c="#A3ABB7", s=9, alpha=.55)
            ax.scatter(fixed.resource, fixed.quality, c=FIXED, s=18, alpha=.8)
            ax.plot(frontier.resource, frontier.quality, c=INK, ls=":", lw=1.4)
            for key in ("global_budget_30", "global_budget_50"):
                marker = rows.loc[rows.policy.eq(key)]
                ax.scatter(marker.resource, marker.quality, color=POLICY_COLORS[key], s=39, marker="D", zorder=4,
                           edgecolors="white", linewidths=.55)
            ax.set(xscale="symlog", xlabel=x_label, ylabel=y_label)
            ax.yaxis.set_major_locator(MaxNLocator(5))
    handles = [
        Line2D([], [], marker="o", linestyle="", color="#A3ABB7", label="Comparable policies"),
        Line2D([], [], marker="o", linestyle="", color=FIXED, label="Fixed recent-K"),
        Line2D([], [], ls=":", color=INK, label="Empirical frontier"),
        *[Line2D([], [], marker="D", linestyle="", color=POLICY_COLORS[k], label=LABELS[k])
          for k in ("global_budget_30", "global_budget_50")],
    ]
    fig.suptitle("Offline quality–resource frontiers · lower resource use preferred")
    fig.legend(handles=handles, loc="outside lower center", ncol=3, frameon=False)
    save(fig, "offline_pareto")


def matched_budget(data):
    styles = {
        "Context-free optimized mixture": ("Context-free reference", "#49576E", "s"),
        "Best feasible fixed recent-K": ("Fixed recent-K", FIXED, "o"),
        "Feasible published Global plan": ("Published Global", TEAL, "D"),
        "Feasible context-aware selector": ("Context-aware", RUST, "^"),
    }
    fig, axes = plt.subplots(2, 2, figsize=(10.8, 6.9), layout="constrained")
    for i, (constraint, title, unit) in enumerate((
        ("read_tokens", "Mean read-token cap", "tokens / request"),
        ("normalized_cost", "Normalized resource cap", "index units"),
    )):
        subset = data.loc[data.constraint.eq(constraint)]
        xs = sorted(subset.target.unique())
        for offset, (family, (label, color, symbol)) in zip((-.21, -.07, .07, .21), styles.items()):
            rows = subset.loc[subset.family_comparator.eq(family) & subset.policy.notna()]
            x = np.array([xs.index(value) for value in rows.target])+offset
            axes[0, i].vlines(x, rows.delta_auc_lo95, rows.delta_auc_hi95, color=color, lw=1.25)
            axes[0, i].scatter(x, rows.delta_auc, color=color, marker=symbol, s=30, label=label)
            axes[1, i].scatter(x, rows.test_minus_target, color=color, marker=symbol, s=30)
        for ax in axes[:, i]:
            ax.axhline(0, color="#637083", lw=1, ls=":")
            ax.set(xticks=range(len(xs)), xticklabels=[f"{v:g}" for v in xs])
        axes[0, i].set(title=title, ylabel="ΔAUC versus context-free reference\n(95% paired CI)")
        axes[1, i].set(xlabel=f"Validation target ({unit})", ylabel=f"Test value minus target\n({unit})")
    fig.suptitle("Validation-selected comparisons and realized test budget mismatch")
    fig.legend(handles=axes[0, 0].get_legend_handles_labels()[0], loc="outside lower center", ncol=4, frameon=False)
    save(fig, "matched_budget_uncertainty")


def cohorts(data, uncertainty):
    ids = ["recent_50", "global_budget_30", "global_budget_50", "recent_2048"]
    subset = data.loc[data.policy.isin(ids) & data.cohort.ne("all")]
    axis = subset.loc[subset.policy.eq(ids[0]), ["cohort", "examples"]]
    names = list(axis.cohort)
    fig, (quality, tokens) = plt.subplots(2, 1, figsize=(9.4, 6.5), sharex=True, layout="constrained")
    x = np.arange(len(names))
    for offset, policy in zip((-.16, 0., .16), ids[:-1]):
        rows = uncertainty.loc[uncertainty.policy.eq(policy)].set_index("cohort").loc[names]
        color = POLICY_COLORS[policy]
        quality.vlines(x+offset, rows.delta_auc_lo95, rows.delta_auc_hi95, color=color, lw=1.35)
        quality.scatter(x+offset, rows.delta_auc, color=color, s=24)
    for policy in ids:
        rows = subset.loc[subset.policy.eq(policy)].set_index("cohort").loc[names]
        tokens.plot(x, rows.read_tokens, "o-", color=POLICY_COLORS[policy], lw=1.6, label=LABELS[policy])
    quality.axhline(0, color="#637083", lw=1, ls=":")
    quality.set_ylabel("ΔAUC versus Full-2048\n(95% paired CI)")
    tokens.set(ylabel="Mean read tokens / request", yscale="log", xlabel="Available history tokens · cohort size",
               xticks=x, xticklabels=[f"{cohort}\nn={n:,}" for cohort, n in axis.itertuples(index=False)])
    fig.legend(handles=tokens.get_legend_handles_labels()[0], loc="outside lower center", ncol=4, frameon=False)
    fig.suptitle("History length and the quality–resource trade-off")
    save(fig, "history_length_cohorts")


def existing_docker():
    trial = pd.read_csv(GLOBAL/"docker_benchmark/trials.csv")
    summary = pd.read_csv(GLOBAL/"docker_benchmark/comparison.csv")
    profiles = {"fixed_50": "recent_50", "fixed_2048": "recent_2048",
                "budget_30": "global_budget_30", "budget_50": "global_budget_50"}
    fig, axes = plt.subplots(1, 2, figsize=(10.3, 3.7), layout="constrained")
    for ax, (key, label) in zip(axes, (("rps", "Throughput (requests/s)"), ("p95_ms", "p95 latency (ms)"))):
        for profile, policy in profiles.items():
            color = POLICY_COLORS[policy]
            measured = trial.loc[trial.profile.eq(profile)]
            values = summary.loc[summary.profile.eq(profile)].sort_values("workers")
            ax.scatter(measured.workers, measured[key], c=color, s=9, alpha=.25)
            ax.plot(values.workers, values[key], "o-", color=color, lw=1.45, label=LABELS[policy])
        ax.set(xticks=[1, 4, 8], xlabel="Concurrent workers", ylabel=label)
    fig.suptitle("Existing Docker concurrency evidence · 256 examples per trial")
    fig.legend(handles=axes[0].get_legend_handles_labels()[0], loc="outside lower center", ncol=4, frameon=False)
    save(fig, "docker_existing_concurrency")


def policies():
    data = pd.read_csv(OUT/"policy_comparison/unified_policies.csv")
    fixed_grid(data)
    policy_comparison(data)
    offline_frontiers(pd.read_csv(OUT/"frontier/offline_pareto.csv"))
    matched_budget(pd.read_csv(OUT/"frontier/matched_budget.csv"))
    cohorts(pd.read_csv(OUT/"policy_comparison/history_cohorts.csv"),
            pd.read_csv(OUT/"policy_comparison/cohort_uncertainty.csv"))
    existing_docker()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("dataset", "policies", "all"), default="all")
    group = parser.parse_args().group
    if group in ("dataset", "all"):
        dataset()
    if group in ("policies", "all"):
        policies()
