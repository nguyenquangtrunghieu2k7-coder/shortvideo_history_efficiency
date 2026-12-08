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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=("dataset",), default="dataset")
    parser.parse_args()
    dataset()
