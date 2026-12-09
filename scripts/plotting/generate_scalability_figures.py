"""Generate Batch 08 vector figures for Chapter 7 (System Performance & Scalability).

Reads directly from committed authoritative CSV artifacts in the research
repository at canonical revision 8561ac6 via git show (csv.DictReader).
Outputs vector PDFs under figures/scalability/ and editable SVGs under
figures/source/ with embedded selectable glyphs (pdf.fonttype=42, svg.fonttype='none').
"""
from __future__ import annotations

import argparse
import csv
import io
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures" / "scalability"
OUT_SVG = ROOT / "figures" / "source"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_SVG.mkdir(parents=True, exist_ok=True)

DEFAULT_REPO = Path("/Users/nguyenquangtrunghieu/shortvideo_history_efficiency")
DEFAULT_CANON = "8561ac6790066b39171c30f026ad4118644eda8d"
SE_DIR = "reports/global_release_v1/scientific_evaluation"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.4,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

NAVY = "#1B365D"      # Global History Policy (GHP)
TEAL = "#0F766E"      # Fixed-K / Fixed-50
CHARCOAL = "#374151"  # Full History
ORANGE = "#C25E00"    # Learned Adaptive
PURPLE = "#6D4C9E"    # Lazy Adaptive
OLIVE = "#5C6F3B"     # Semantic / Random
BORDER = "#CBD5E1"
INK = "#111827"


def git_read(repo: Path, rev: str, rel_path: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(repo), "show", f"{rev}:{rel_path}"],
        text=True,
    )


def read_csv_git(repo: Path, rev: str, rel_path: str) -> list[dict[str, str]]:
    return list(csv.DictReader(io.StringIO(git_read(repo, rev, rel_path))))


def save_fig(fig: plt.Figure, stem: str) -> None:
    pdf_path = OUT_PDF / f"{stem}.pdf"
    svg_path = OUT_SVG / f"{stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} and {svg_path.relative_to(ROOT)}")


def make_fig_sys_01_matched_serving(repo: Path, canon: str) -> None:
    """FIG-SYS-01: Strictly separate Native CPU matched pilot & Published Docker (8w) measured frontiers."""
    nm = read_csv_git(repo, canon, f"{SE_DIR}/scalability/native_matched_summary.csv")
    mp = read_csv_git(repo, canon, f"{SE_DIR}/frontier/measured_canonical_points.csv")
    dock8 = [r for r in mp if r["suite"] == "Published Docker" and r["workers"] == "8"]

    def native_style(p: str):
        if p.startswith("budget_"):
            return dict(color=NAVY, marker="o", s=46, ec=INK, lw=0.7, zorder=5)
        if p == "fixed_50":
            return dict(color=TEAL, marker="s", s=44, ec=INK, lw=0.7, zorder=5)
        if p == "fixed_2048":
            return dict(color=CHARCOAL, marker="D", s=48, ec=INK, lw=0.7, zorder=5)
        if p == "adaptive":
            return dict(color=PURPLE, marker="v", s=48, ec=INK, lw=0.7, zorder=5)
        if p.startswith("m5_") or p.startswith("m6_"):
            return dict(color=ORANGE, marker="^", s=46, ec=INK, lw=0.7, zorder=5)
        return dict(color=OLIVE, marker="o", s=44, fc="white", ec=OLIVE, lw=1.3, zorder=4)

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 2.48))

    # Panel (a): Matched Native CPU pilot (256 keys, 1 client, 2 Torch threads)
    ax = axes[0]
    pts_n = []
    by_n = {}
    for r in nm:
        x, y = float(r["p95_ms"]), float(r["auc"])
        by_n[r["profile"]] = (x, y)
        pts_n.append((x, y))
        ax.scatter([x], [y], **native_style(r["profile"]))

    # Native Pareto step/polyline (min p95, max AUC)
    nd_n = []
    best_y = -1.0
    for x, y in sorted(pts_n):
        if y > best_y + 1e-12:
            nd_n.append((x, y))
            best_y = y
    ax.plot([p[0] for p in nd_n], [p[1] for p in nd_n], color=INK, lw=1.25, ls="--", zorder=3, label="Native empirical frontier")

    ann_n = [
        ("m5_zero_shortcut", "Learned shortcut\n(0.411 ms)", (0.49, 0.6968), ORANGE),
        ("budget_30", "GHP B30 / Fixed-50\n(0.416–0.420 ms)", (0.48, 0.7135), NAVY),
        ("semantic50", "Semantic-50\n(0.624 ms, 0.736)", (0.76, 0.7350), OLIVE),
        ("adaptive", "Lazy Adapt.", (0.71, 0.7072), PURPLE),
        ("random50", "Random-50", (0.79, 0.7252), OLIVE),
        ("m6_winner_cap50", "Learned q0.9 cap50\n(0.925 ms)", (0.76, 0.6946), ORANGE),
        ("fixed_2048", "Full History\n(1.173 ms)", (0.99, 0.7295), CHARCOAL),
    ]
    for key, txt, xy_t, col in ann_n:
        x0, y0 = by_n[key]
        ha = "center" if key == "m6_winner_cap50" else "left"
        ax.annotate(txt, xy=(x0, y0), xytext=xy_t, ha=ha, fontsize=6.55, color=col, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.7))

    ax.set_xlim(0.35, 1.32)
    ax.set_ylim(0.692, 0.741)
    ax.set_title("(a) Matched Native CPU Pilot (1 Client, 2 Threads; Measured HTTP AUC)", fontsize=8.1, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Median trial p95 latency (ms, lower is better)", fontsize=7.6, color=INK)
    ax.set_ylabel("Matched 256-key AUC (higher is better)", fontsize=7.6, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel (b): Published Docker Suite (8 workers, 2 CPUs / 6 GiB, 256 keys, parity-verified AUC)
    ax = axes[1]
    pts_d = []
    by_d = {}
    for r in dock8:
        p = r["profile"]
        x, y = float(r["p95_ms"]), float(r["auc"])
        by_d[p] = (x, y)
        pts_d.append((x, y))
        if p == "fixed_2048" or p == "q1":
            st = dict(color=CHARCOAL, marker="D", s=44, ec=INK, lw=0.7, zorder=5)
        elif p.startswith("fixed_"):
            st = dict(color=TEAL, marker="s", s=40, ec=INK, lw=0.6, zorder=4)
        else:
            st = dict(color=NAVY, marker="o", s=38, ec=INK, lw=0.6, zorder=4)
        ax.scatter([x], [y], **st)

    nd_d = []
    best_y = -1.0
    for x, y in sorted(pts_d):
        if y > best_y + 1e-12:
            nd_d.append((x, y))
            best_y = y
    ax.plot([p[0] for p in nd_d], [p[1] for p in nd_d], color=INK, lw=1.25, ls="--", zorder=3, label="Docker 8w empirical frontier")

    ann_d = [
        ("fixed_0", "Fixed-0 / q<=0.75", (48.10, 0.6948), TEAL),
        ("budget_30", "GHP B30 (48.4 ms)", (48.62, 0.7130), NAVY),
        ("fixed_50", "Fixed-50 (47.8 ms)", (47.25, 0.7355), TEAL),
        ("budget_100", "GHP B100 / q0.99\n(48.4 ms, 0.732)", (48.72, 0.7335), NAVY),
        ("fixed_2048", "Full-2048\n(51.5 ms)", (50.25, 0.7202), CHARCOAL),
    ]
    for key, txt, xy_t, col in ann_d:
        x0, y0 = by_d[key]
        ax.annotate(txt, xy=(x0, y0), xytext=xy_t, fontsize=6.55, color=col, fontweight="bold",
                    arrowprops=dict(arrowstyle="->", color=col, lw=0.7))

    ax.set_xlim(47.2, 52.1)
    ax.set_ylim(0.692, 0.741)
    ax.set_title("(b) Published Docker Suite (8 Workers, 2 CPUs / 6 GiB; Parity-Verified AUC)", fontsize=8.1, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Median trial p95 latency (ms, lower is better)", fontsize=7.6, color=INK)
    ax.set_ylabel("Matched 256-key AUC (higher is better)", fontsize=7.6, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", fontsize=6.7, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig_sys_01_matched_serving")


def make_fig_sys_02_concurrency(repo: Path, canon: str) -> None:
    """FIG-SYS-02: Extended closed-loop concurrency (1–32 workers, Docker 2 CPUs / 6 GiB)."""
    rows = read_csv_git(repo, canon, f"{SE_DIR}/scalability/concurrency_summary.csv")
    ws = [1, 4, 8, 16, 32]
    data = {p: {} for p in ("budget_30", "fixed_50", "fixed_2048")}
    for r in rows:
        data[r["profile"]][int(r["workers"])] = r

    styles = [
        ("budget_30", "GHP Budget-30", NAVY, "-", "o"),
        ("fixed_50", "Fixed-50", TEAL, "--", "s"),
        ("fixed_2048", "Full History", CHARCOAL, ":", "D"),
    ]

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 2.38))
    x_idx = np.arange(len(ws))

    # Panel (a): Throughput vs. Workers
    ax = axes[0]
    for p, lbl, col, ls, mk in styles:
        y = [float(data[p][w]["rps"]) for w in ws]
        ax.plot(x_idx, y, color=col, lw=1.8, ls=ls, marker=mk, ms=5.2, zorder=4, label=lbl)
    ax.annotate("578.9 req/s\n(10.25x Full)", xy=(4, float(data["budget_30"][32]["rps"])), xytext=(2.55, 520),
                fontsize=6.9, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.annotate("522.9 req/s", xy=(4, float(data["fixed_50"][32]["rps"])), xytext=(2.75, 425),
                fontsize=6.8, color=TEAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.annotate("56.5 req/s\n(saturation)", xy=(4, float(data["fixed_2048"][32]["rps"])), xytext=(2.72, 95),
                fontsize=6.8, color=CHARCOAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.75))
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(w) for w in ws], fontsize=7.6)
    ax.set_ylim(0, 645)
    ax.set_title("(a) Closed-Loop Throughput vs. Concurrency", fontsize=8.5, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Concurrent HTTP workers (2 CPUs, 6 GiB Docker)", fontsize=7.7, color=INK)
    ax.set_ylabel("Median trial throughput (req/s)", fontsize=7.7, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.9, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel (b): Tail Latency p95 & p99 vs. Workers (log scale)
    ax = axes[1]
    for p, lbl, col, ls, mk in styles:
        p95 = [float(data[p][w]["p95_ms"]) for w in ws]
        p99 = [float(data[p][w]["p99_ms"]) for w in ws]
        ax.plot(x_idx, p95, color=col, lw=1.8, ls=ls, marker=mk, ms=5.0, zorder=4, label=f"{lbl} p95")
        ax.plot(x_idx, p99, color=col, lw=1.0, ls=":", marker=mk, ms=3.4, mfc="white", alpha=0.85, zorder=3)
    ax.set_yscale("log")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([str(w) for w in ws], fontsize=7.6)
    ax.set_ylim(27, 3200)
    ax.annotate("Full p95: 1,430.6 ms\n(p99: 1,906.2 ms)", xy=(4, float(data["fixed_2048"][32]["p95_ms"])), xytext=(1.55, 1180),
                fontsize=6.8, color=CHARCOAL, fontweight="bold", arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.75))
    ax.annotate("B30 p95: 70.1 ms\n(-95.1% vs. Full)", xy=(4, float(data["budget_30"][32]["p95_ms"])), xytext=(3.95, 132),
                ha="right", fontsize=6.7, color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.text(0.05, 31.5, "Open markers / thin dotted: p99", fontsize=6.5, color=CHARCOAL, style="italic")
    ax.set_title("(b) Tail Latency p95 & p99 (Log Scale)", fontsize=8.5, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Concurrent HTTP workers (2 CPUs, 6 GiB Docker)", fontsize=7.7, color=INK)
    ax.set_ylabel("Median trial latency (ms, log scale)", fontsize=7.7, color=INK)
    ax.grid(True, which="both", linestyle=":", linewidth=0.5, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.6, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig_sys_02_concurrency")


def make_fig_sys_03_offered_load(repo: Path, canon: str) -> None:
    """FIG-SYS-03: Open-loop offered-load sweep (32 workers, 64-slot FIFO) on absolute offered RPS."""
    rows = read_csv_git(repo, canon, f"{SE_DIR}/scalability/offered_summary.csv")
    by_p = {"fixed_50": [], "budget_30": []}
    for r in rows:
        by_p[r["profile"]].append(r)
    for k in by_p:
        by_p[k].sort(key=lambda x: float(x["offered_rps"]))

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.24))
    cfg = [("budget_30", "GHP Budget-30", NAVY, "-", "o"), ("fixed_50", "Fixed-50", TEAL, "--", "s")]

    # Panel (a): Offered vs Achieved RPS
    ax = axes[0]
    ax.plot([250, 1200], [250, 1200], color=CHARCOAL, lw=1.0, ls=":", zorder=2, label="Identity ($y = x$)")
    for p, lbl, col, ls, mk in cfg:
        x = [float(r["offered_rps"]) for r in by_p[p]]
        y = [float(r["achieved_rps_during_offering"]) for r in by_p[p]]
        ax.plot(x, y, color=col, lw=1.7, ls=ls, marker=mk, ms=4.8, zorder=4, label=lbl)
    ax.annotate("Fixed-50 peak:\n726.3 req/s", xy=(784.37, 726.32), xytext=(690, 880), fontsize=6.5, color=TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.annotate("B30: 704.1 req/s", xy=(1157.78, 704.12), xytext=(770, 500), fontsize=6.5, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7))
    ax.set_xlim(270, 1210)
    ax.set_ylim(270, 1080)
    ax.set_title("(a) Achieved vs. Offered RPS", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Absolute offered arrival rate (req/s)", fontsize=7.5, color=INK)
    ax.set_ylabel("Achieved RPS during offering", fontsize=7.5, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.5, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel (b): Pre-Admission Drop Rate (%)
    ax = axes[1]
    for p, lbl, col, ls, mk in cfg:
        x = [float(r["offered_rps"]) for r in by_p[p]]
        y = [float(r["drop_pct"]) for r in by_p[p]]
        ax.plot(x, y, color=col, lw=1.7, ls=ls, marker=mk, ms=4.8, zorder=4, label=lbl)
    ax.annotate("38.9% drops", xy=(1157.78, 38.86), xytext=(820, 41.2), fontsize=6.5, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.7))
    ax.annotate("37.8% drops", xy=(1045.83, 37.83), xytext=(620, 31.0), fontsize=6.5, color=TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.set_xlim(270, 1210)
    ax.set_ylim(-2, 46)
    ax.set_title("(b) Pre-Admission Drop Rate", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Absolute offered arrival rate (req/s)", fontsize=7.5, color=INK)
    ax.set_ylabel("Dropped / offered (%)", fontsize=7.5, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel (c): Queue p95 Latency
    ax = axes[2]
    for p, lbl, col, ls, mk in cfg:
        x = [float(r["offered_rps"]) for r in by_p[p]]
        y = [float(r["queue_p95_ms"]) for r in by_p[p]]
        ax.plot(x, y, color=col, lw=1.7, ls=ls, marker=mk, ms=4.8, zorder=4, label=lbl)
    ax.annotate("149.7 ms", xy=(1045.83, 149.71), xytext=(690, 146), fontsize=6.5, color=TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.set_xlim(270, 1210)
    ax.set_ylim(-6, 168)
    ax.set_title("(c) Client Admission Queue p95", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Absolute offered arrival rate (req/s)", fontsize=7.5, color=INK)
    ax.set_ylabel("Queue p95 delay (ms)", fontsize=7.5, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig_sys_03_offered_load")


def make_fig_sys_04_storage(repo: Path, canon: str) -> None:
    """FIG-SYS-04: Isolated 1x–10x storage cardinality scaling (separate native sub-ms & Docker panels)."""
    rows = read_csv_git(repo, canon, f"{SE_DIR}/scalability/storage_summary.csv")
    scales = [1, 2, 5, 10]
    x = np.arange(len(scales))

    by_key = {(int(r["scale"]), r["working_set"], r["profile"]): r for r in rows}
    mibs = [int(by_key[(s, "spanning", "fixed_50")]["snapshot_bytes"]) / (1024**2) for s in scales]
    tok_m = [int(by_key[(s, "spanning", "fixed_50")]["token_rows"]) / 1e6 for s in scales]

    fig, axes = plt.subplots(1, 3, figsize=(10.4, 2.24))

    # Panel (a): Snapshot Size (MiB) & Stored Token Rows
    ax = axes[0]
    bars = ax.bar(x, mibs, width=0.52, color="#DCE4EE", edgecolor=NAVY, lw=1.0, zorder=3, label="Snapshot size (MiB)")
    for xi, m in zip(x, mibs):
        ax.text(xi, m + 95, f"{m:.0f}", ha="center", va="bottom", fontsize=6.7, color=NAVY, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x" for s in scales], fontsize=7.6)
    ax.set_ylim(0, 2900)
    ax.set_ylabel("Snapshot size (MiB)", fontsize=7.5, color=NAVY)
    ax.set_xlabel("Cloned keyspace scale factor", fontsize=7.5, color=INK)
    ax.set_title("(a) Snapshot Footprint & Token Rows", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(x, tok_m, color=TEAL, lw=1.5, ls="--", marker="s", ms=4.5, zorder=4, label="Token rows (M)")
    ax2.set_ylabel("Stored token rows (millions)", fontsize=7.4, color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL, labelsize=7.2)
    ax2.set_ylim(0, 108)

    # Panel (b): Warm Native Sequential Indexed Lookup p95 (sub-ms!)
    ax = axes[1]
    for prof, lbl, col, mk in [("fixed_50", "Fixed-50 spanning", TEAL, "s"), ("fixed_2048", "Full-2048 spanning", CHARCOAL, "D")]:
        y = [float(by_key[(s, "spanning", prof)]["native_index_p95_ms"]) for s in scales]
        ax.plot(x, y, color=col, lw=1.7, marker=mk, ms=4.8, zorder=4, label=lbl)
    ax.annotate("0.119 -> 0.122 ms", xy=(3, 0.1223), xytext=(1.15, 0.036), fontsize=6.7, color=TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.annotate("0.371 -> 0.390 ms", xy=(3, 0.3896), xytext=(0.75, 0.445), fontsize=6.7, color=CHARCOAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x" for s in scales], fontsize=7.6)
    ax.set_ylim(0, 0.52)
    ax.set_title("(b) Warm Native Indexed Lookup p95", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Cloned keyspace scale factor", fontsize=7.5, color=INK)
    ax.set_ylabel("Native lookup p95 (ms, warm)", fontsize=7.5, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", fontsize=6.5, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel (c): End-to-End Docker HTTP p95 (8 workers, fixed vs spanning)
    ax = axes[2]
    series = [
        ("fixed_50", "spanning", "Fixed-50 (spanning)", TEAL, "-", "s"),
        ("fixed_50", "fixed", "Fixed-50 (fixed keys)", TEAL, ":", "o"),
        ("fixed_2048", "spanning", "Full-2048 (spanning)", CHARCOAL, "--", "D"),
        ("fixed_2048", "fixed", "Full-2048 (fixed keys)", ORANGE, "-.", "^"),
    ]
    for prof, ws, lbl, col, ls, mk in series:
        y = [float(by_key[(s, ws, prof)]["p95_ms"]) for s in scales]
        ax.plot(x, y, color=col, lw=1.55, ls=ls, marker=mk, ms=4.5, zorder=4, label=lbl)
    ax.annotate("Full fixed: 68.0 ms", xy=(3, 68.04), xytext=(1.1, 69.5), fontsize=6.5, color=ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.7))
    ax.set_xticks(x)
    ax.set_xticklabels([f"{s}x" for s in scales], fontsize=7.6)
    ax.set_ylim(25, 76)
    ax.set_title("(c) Docker HTTP p95 (8w; Fixed vs. Spanning)", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Cloned keyspace scale factor", fontsize=7.5, color=INK)
    ax.set_ylabel("Docker HTTP p95 (ms)", fontsize=7.5, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower left", fontsize=5.9, frameon=True, facecolor="white", edgecolor=BORDER, ncol=1)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig_sys_04_storage_cardinality")


def make_fig_sys_05_network(repo: Path, canon: str) -> None:
    """FIG-SYS-05: 5-environment controlled storage network sensitivity (8 workers)."""
    rows = read_csv_git(repo, canon, "reports/global_release_v1/cloud_sensitivity/comparison.csv")
    envs = ["local_direct", "rpc_loopback", "same_zone_fast", "remote_moderate", "remote_constrained"]
    env_labels = ["Local direct\n(no RPC)", "RPC\nloopback", "Same-zone\n0.5ms/1G", "Remote mod.\n2ms/100M", "Remote const.\n10ms/10M"]
    by_ep = {(r["environment"], r["profile"]): r for r in rows if r["workers"] == "8"}

    fig, axes = plt.subplots(1, 2, figsize=(9.8, 2.32), gridspec_kw={"width_ratios": [1.35, 1.0]})
    x = np.arange(len(envs))

    # Panel (a): 8w p95 across all 5 controlled environments
    ax = axes[0]
    w = 0.25
    profs = [("budget_30", "GHP Budget-30", NAVY, -w), ("fixed_50", "Fixed-50", TEAL, 0.0), ("fixed_2048", "Full History", CHARCOAL, w)]
    for p, lbl, col, dx in profs:
        vals = [float(by_ep[(e, p)]["p95_ms"]) for e in envs]
        ax.bar(x + dx, vals, width=w, color=col, edgecolor=INK, lw=0.6, alpha=0.88, zorder=3, label=lbl)
    # Direct values on remote_constrained
    for p, _, col, dx in profs:
        v = float(by_ep[("remote_constrained", p)]["p95_ms"])
        ax.text(4 + dx, v + 1.3, f"{v:.1f}", ha="center", va="bottom", fontsize=6.4, color=col, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(env_labels, fontsize=6.9)
    ax.set_ylim(0, 90)
    ax.set_title("(a) 8-Worker Median Trial p95 Across Controlled RPC Environments", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.set_ylabel("Median trial p95 latency (ms)", fontsize=7.6, color=INK)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.7, frameon=True, facecolor="white", edgecolor=BORDER, ncol=3)

    # Panel (b): Remote constrained (10 ms / 10 Mbps) RPC bytes & mean injected delay
    ax = axes[1]
    px = np.arange(3)
    pnames = ["GHP\nBudget-30", "Fixed-50", "Full\nHistory"]
    pkeys = ["budget_30", "fixed_50", "fixed_2048"]
    rpc_b = [float(by_ep[("remote_constrained", k)]["mean_rpc_body_bytes"]) for k in pkeys]
    inj_ms = [float(by_ep[("remote_constrained", k)]["mean_injected_ms"]) for k in pkeys]
    cols = [NAVY, TEAL, CHARCOAL]

    ax.bar(px, [b / 1000.0 for b in rpc_b], width=0.48, color=cols, edgecolor=INK, lw=0.6, alpha=0.82, zorder=3)
    for xi, b in zip(px, rpc_b):
        ax.text(xi, b / 1000.0 + 0.22, f"{b:,.0f} B", ha="center", va="bottom", fontsize=6.8, color=INK, fontweight="bold")
    ax.set_xticks(px)
    ax.set_xticklabels(pnames, fontsize=7.5)
    ax.set_ylim(0, 10.6)
    ax.set_ylabel("Mean RPC body (kB, req+resp JSON)", fontsize=7.4, color=INK)
    ax.set_title("(b) Remote Constrained RPC Body & Injected Delay", fontsize=8.3, fontweight="bold", color=INK, pad=6)
    ax.grid(True, axis="y", linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    ax2.plot(px, inj_ms, color=ORANGE, lw=1.7, ls="--", marker="^", ms=6.0, zorder=5, label="Injected delay (ms)")
    for xi, d in zip(px, inj_ms):
        if xi < 2:
            ax2.text(xi, d + 0.85, f"{d:.2f} ms", ha="center", va="bottom", fontsize=6.8, color=ORANGE, fontweight="bold")
        else:
            ax2.text(xi - 0.14, d + 1.45, f"{d:.2f} ms", ha="right", va="bottom", fontsize=6.8, color=ORANGE, fontweight="bold")
    ax2.set_ylabel("Mean injected link delay (ms)", fontsize=7.4, color=ORANGE)
    ax2.tick_params(axis="y", labelcolor=ORANGE, labelsize=7.2)
    ax2.set_ylim(0, 22.0)

    fig.tight_layout(w_pad=1.4)
    save_fig(fig, "fig_sys_05_network_sensitivity")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--canon-rev", default=DEFAULT_CANON)
    args = ap.parse_args()

    make_fig_sys_01_matched_serving(args.repo, args.canon_rev)
    make_fig_sys_02_concurrency(args.repo, args.canon_rev)
    make_fig_sys_03_offered_load(args.repo, args.canon_rev)
    make_fig_sys_04_storage(args.repo, args.canon_rev)
    make_fig_sys_05_network(args.repo, args.canon_rev)


if __name__ == "__main__":
    main()
