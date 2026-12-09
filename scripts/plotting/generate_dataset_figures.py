"""Generate Batch 04 vector figures for Chapter 3 (Dataset and Problem Formulation).

Outputs native vector PDFs under figures/dataset/ and editable SVGs under
figures/source/ with embedded selectable glyphs (pdf.fonttype=42, svg.fonttype='none').
All numerical values originate from verified canonical (8561ac6) and chronological
(891dc1c) artifacts.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures" / "dataset"
OUT_SVG = ROOT / "figures" / "source"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_SVG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

NAVY = "#1B365D"
NAVY_FILL = "#EDF2F7"
TEAL = "#0F766E"
TEAL_FILL = "#E6F4F1"
ORANGE = "#B45309"
ORANGE_FILL = "#FEF3C7"
SLATE = "#374151"
MUTED = "#6B7280"
LIGHT = "#F8FAFC"
BORDER = "#CBD5E1"
INK = "#111827"


def box(ax, x, y, w, h, text, fc="white", ec=INK, lw=1.0, ls="-", fontsize=8.4, weight="normal", text_color=INK, pad=0.02, zorder=3):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(p)
    ax.text(
        x + w / 2,
        y + h / 2,
        text,
        ha="center",
        va="center",
        fontsize=fontsize,
        fontweight=weight,
        color=text_color,
        linespacing=1.24,
        zorder=zorder + 1,
    )
    return p


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.05, ls="-", zorder=2):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=4.8,head_width=2.7",
        color=color,
        linewidth=lw,
        linestyle=ls,
        zorder=zorder,
    )
    ax.add_patch(arr)


def save_fig(fig, stem: str, pad_inches: float = 0.05):
    pdf_path = OUT_PDF / f"{stem}.pdf"
    svg_path = OUT_SVG / f"{stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} and {svg_path.relative_to(ROOT)}")


def make_fig_data_01_02():
    """Combined FIG-DATA-01 (Dataset Construction) + FIG-DATA-02 (Causal History Window)."""
    fig, (ax1, ax2) = plt.subplots(
        2,
        1,
        figsize=(8.6, 5.05),
        gridspec_kw={"height_ratios": [1.34, 1.06], "hspace": 0.16},
    )

    # ---- Panel A: Dataset construction and dual evaluation protocols ----
    ax1.set_xlim(0, 15.6)
    ax1.set_ylim(0.0, 4.24)
    ax1.axis("off")
    ax1.text(0.05, 4.06, "(a) KuaiRand-1K Data Construction and Dual Evaluation Protocols", ha="left", va="center", fontsize=9.8, fontweight="bold", color=INK)

    # Raw logs
    box(
        ax1,
        0.08,
        1.10,
        2.82,
        1.80,
        "Raw KuaiRand-1K\n11,756,073 rows\n1,000 users\n4,371,868 items\nApr 7–May 8, 2022",
        fc=LIGHT,
        ec=SLATE,
        lw=1.05,
        fontsize=8.0,
    )

    # Branch 1: Standard interactions
    box(
        ax1,
        3.44,
        2.28,
        3.44,
        1.30,
        "Standard Logs\n11,713,045 interactions\nSupply causal histories\n$[t - 24\\,\\mathrm{h}, t)$, cap 2,048",
        fc=NAVY_FILL,
        ec=NAVY,
        lw=1.05,
        fontsize=7.6,
    )
    # Branch 2: Random exposures
    box(
        ax1,
        3.44,
        0.38,
        3.44,
        1.32,
        "Random Exposure Log\n43,028 rows ($-$1 dup. key)\nTargets & labels\n(long_view, 8.42% pos.)",
        fc=TEAL_FILL,
        ec=TEAL,
        lw=1.05,
        fontsize=7.6,
    )

    arrow(ax1, 2.94, 2.38, 3.41, 2.86, color=NAVY)
    arrow(ax1, 2.94, 1.54, 3.41, 1.04, color=TEAL)

    # Joined eligible examples
    box(
        ax1,
        7.40,
        1.06,
        2.95,
        1.84,
        "43,027 Eligible\nLabeled Examples\n3,621 positives\n43,027 / 43,027\nhistories verified",
        fc="white",
        ec=INK,
        lw=1.15,
        fontsize=8.0,
        weight="bold",
    )
    arrow(ax1, 6.88, 2.86, 7.35, 2.28, color=NAVY)
    arrow(ax1, 6.88, 1.04, 7.35, 1.66, color=TEAL)

    # Dual split protocols
    ax1.text(13.20, 3.72, "Shared sizes: 30,118 / 6,454 / 6,455", ha="center", va="center", fontsize=7.9, style="italic", color=SLATE)
    box(
        ax1,
        10.90,
        2.22,
        4.60,
        1.30,
        "Retrospective Cohort\nOverlapping Apr 22–May 8\n1,868,274 vocab (0% OOV)\nComprehensive & serving eval.",
        fc=LIGHT,
        ec=SLATE,
        lw=1.0,
        ls="--",
        fontsize=7.8,
    )
    box(
        ax1,
        10.90,
        0.36,
        4.60,
        1.32,
        "Chronological Cohort\nStrict Apr 22–May 5 / 5–7 / 7–8\n1,460,193 train vocab + <UNK>\nPrimary temporal quality eval.",
        fc=TEAL_FILL,
        ec=TEAL,
        lw=1.1,
        fontsize=7.8,
    )
    arrow(ax1, 10.39, 2.26, 10.85, 2.80, color=SLATE, ls="--")
    arrow(ax1, 10.39, 1.66, 10.85, 1.04, color=TEAL)
    ax1.text(13.20, 1.95, "(distinct split event membership)", ha="center", va="center", fontsize=7.6, color=MUTED)

    # ---- Panel B: Illustrative causal behavioral history window ----
    ax2.set_xlim(0, 15.6)
    ax2.set_ylim(-0.34, 3.08)
    ax2.axis("off")
    ax2.text(0.05, 2.90, "(b) Causal Behavioral History Window and Recent-$K$ Suffix Selection (Illustrative)", ha="left", va="center", fontsize=9.8, fontweight="bold", color=INK)

    # Clean horizontal timeline axis below the boxes
    ty = 1.28
    arrow(ax2, 0.20, ty, 15.35, ty, color=INK, lw=1.15, zorder=2)
    ax2.text(15.30, ty - 0.10, "Time", ha="right", va="top", fontsize=8.2, fontweight="bold", color=INK)

    x_low = 2.95
    x_cap = 4.95
    x_k = 8.45
    x_t = 11.55

    # Event region boxes sitting cleanly ABOVE the timeline axis
    by = 1.44
    bh = 0.58
    box(ax2, 0.25, by, x_low - 0.36, bh, "Excluded\n($t_i < t - 24\\,\\mathrm{h}$)", fc="#F3F4F6", ec=BORDER, lw=0.85, ls=":", fontsize=7.5, text_color=MUTED)
    box(ax2, x_low + 0.08, by, x_cap - x_low - 0.14, bh, "Dropped\n($>2{,}048$)", fc="#F3F4F6", ec=SLATE, lw=0.85, ls="--", fontsize=7.5, text_color=SLATE)
    box(ax2, x_cap + 0.08, by, x_k - x_cap - 0.14, bh, "Available history prefix", fc=NAVY_FILL, ec=NAVY, lw=1.0, fontsize=8.0, text_color=NAVY)
    box(ax2, x_k + 0.08, by, x_t - x_k - 0.16, bh, "Selected recent-$K$", fc=TEAL_FILL, ec=TEAL, lw=1.25, fontsize=8.1, weight="bold", text_color=TEAL)
    box(ax2, x_t + 0.16, by, 3.45, bh, "Excluded ($t_i \\geq t$)\n[at/after target]", fc=ORANGE_FILL, ec=ORANGE, lw=0.95, ls="--", fontsize=7.6, weight="bold", text_color=ORANGE)

    # Boundary vertical ticks cleanly spanning axis + top labels
    ax2.plot([x_low, x_low], [ty - 0.14, by + bh + 0.12], color=SLATE, lw=1.15, zorder=5)
    ax2.text(x_low, by + bh + 0.18, "$t - 24\\,\\mathrm{h}$ (inclusive)", ha="center", va="bottom", fontsize=7.9, color=SLATE)

    ax2.plot([x_t, x_t], [ty - 0.18, by + bh + 0.14], color=ORANGE, lw=1.5, zorder=5)
    ax2.text(x_t, by + bh + 0.18, "Target $t$ (exclusive) — Event $(u, c, t)$", ha="center", va="bottom", fontsize=8.1, fontweight="bold", color=INK)

    # Brackets cleanly BELOW timeline axis
    y_b1 = 0.88
    ax2.plot([x_cap + 0.08, x_cap + 0.08, x_t - 0.08, x_t - 0.08], [y_b1 + 0.14, y_b1, y_b1, y_b1 + 0.14], color=NAVY, lw=1.0)
    ax2.text((x_cap + x_t) / 2, y_b1 - 0.08, "Available causal history $H_u(t)$: $N = |H_u(t)| \\leq 2{,}048$", ha="center", va="top", fontsize=7.9, color=NAVY)

    y_b2 = 0.24
    ax2.plot([x_k + 0.08, x_k + 0.08, x_t - 0.08, x_t - 0.08], [y_b2 + 0.14, y_b2, y_b2, y_b2 + 0.14], color=TEAL, lw=1.1)
    ax2.text((x_k + x_t) / 2 - 0.35, y_b2 - 0.08, "Effective length $K_{\\mathrm{eff}} = \\min(K, N)$", ha="center", va="top", fontsize=7.9, fontweight="bold", color=TEAL, clip_on=False)

    # Exclusion callout cleanly placed right of brackets, well separated
    ax2.text(13.78, 0.44, "Strict $t_i < t$ excluded\n216,223 exact-$t$ occurrences\nacross 43,027 windows", ha="center", va="center", fontsize=7.4, color=SLATE, linespacing=1.18)

    save_fig(fig, "fig_data_01_02_pipeline_and_window", pad_inches=0.1)


def make_fig_data_03():
    """FIG-DATA-03: Verified dataset characterization (history cohorts & chronological OOV)."""
    fig, (ax1, ax2) = plt.subplots(
        1,
        2,
        figsize=(8.6, 3.08),
        gridspec_kw={"width_ratios": [1.38, 1.08], "wspace": 0.28},
    )

    # ---- Panel A: Test history-length distribution across 6 cohorts ----
    cohorts = ["0–50", "51–100", "101–256", "257–512", "513–1024", "1025–2048"]
    retro_counts = [337, 440, 1309, 1700, 1710, 959]
    chrono_counts = [384, 404, 1400, 1537, 1530, 1200]

    x = np.arange(len(cohorts))
    w = 0.36
    b1 = ax1.bar(x - w / 2 - 0.015, retro_counts, width=w, color=NAVY, edgecolor=INK, linewidth=0.6, label="Retrospective test (mean 562.8)")
    b2 = ax1.bar(x + w / 2 + 0.015, chrono_counts, width=w, color=TEAL_FILL, edgecolor=TEAL, linewidth=0.9, hatch="///", label="Chronological test (mean 598.7)")

    for bars, col, dx in [(b1, NAVY, -0.02), (b2, TEAL, +0.03)]:
        for bar in bars:
            val = int(bar.get_height())
            ax1.text(
                bar.get_x() + bar.get_width() / 2 + dx,
                val + 42,
                f"{val}",
                ha="center",
                va="bottom",
                fontsize=7.0,
                color=col,
                fontweight="bold",
            )

    ax1.set_title("(a) Test History-Length Cohorts ($M_{\\mathrm{test}} = 6{,}455$)", fontsize=9.0, fontweight="bold", color=INK, pad=8)
    ax1.set_xticks(x)
    ax1.set_xticklabels(cohorts, fontsize=8.0, rotation=14, ha="right")
    ax1.set_xlabel("Available history length $N$ (tokens)", fontsize=8.5, color=INK)
    ax1.set_ylabel("Test examples", fontsize=8.5, color=INK)
    ax1.set_ylim(0, 2480)
    ax1.set_xlim(-0.62, len(cohorts) - 0.38)
    ax1.grid(axis="y", linestyle=":", linewidth=0.6, color=BORDER, zorder=0)
    ax1.set_axisbelow(True)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)
    ax1.legend(frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.6, loc="upper left")

    # ---- Panel B: Chronological OOV rates under train-only vocabulary ----
    splits = ["Train", "Validation", "Test"]
    cand_oov = [0.0, 0.87, 1.18]
    hist_oov = [0.0, 48.50, 71.82]
    cand_ann = ["0%", "0.87%\n(56)", "1.18%\n(76)"]
    hist_ann = ["0%", "48.50%\n(1.79M)", "71.82%\n(2.78M)"]

    x2 = np.arange(len(splits))
    w2 = 0.36
    c1 = ax2.bar(x2 - w2 / 2, cand_oov, width=w2, color=SLATE, edgecolor=INK, linewidth=0.6, label="Candidate items")
    c2 = ax2.bar(x2 + w2 / 2, hist_oov, width=w2, color=ORANGE_FILL, edgecolor=ORANGE, linewidth=0.95, hatch="///", label="History tokens")

    for bar, txt in zip(c1, cand_ann):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, txt, ha="center", va="bottom", fontsize=7.3, color=SLATE, linespacing=1.06)
    for bar, txt in zip(c2, hist_ann):
        h = bar.get_height()
        ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.8, txt, ha="center", va="bottom", fontsize=7.3, color=ORANGE, fontweight="bold", linespacing=1.06)

    ax2.set_title("(b) Chronological OOV Rate\n(Train-Only Vocab.)", fontsize=8.9, fontweight="bold", color=INK, pad=6, linespacing=1.18)
    ax2.set_xticks(x2)
    ax2.set_xticklabels(splits, fontsize=8.4)
    ax2.set_xlabel("Chronological split", fontsize=8.4, color=INK)
    ax2.set_ylabel("Out-of-vocabulary rate (%)", fontsize=8.4, color=INK)
    ax2.set_ylim(0, 90)
    ax2.grid(axis="y", linestyle=":", linewidth=0.6, color=BORDER, zorder=0)
    ax2.set_axisbelow(True)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)
    ax2.legend(frameon=True, facecolor="white", edgecolor=BORDER, fontsize=7.6, loc="upper left")

    save_fig(fig, "fig_data_03_characterization", pad_inches=0.1)


if __name__ == "__main__":
    make_fig_data_01_02()
    make_fig_data_03()
