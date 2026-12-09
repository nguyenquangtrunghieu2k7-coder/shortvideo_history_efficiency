"""Generate Batch 03 vector conceptual figures for Chapter 2.

Outputs native vector PDFs under figures/background/ and editable SVGs under
figures/source/. All text is embedded as selectable vector glyphs (pdf.fonttype=42,
svg.fonttype='none'), authored on a clean 7.6 in logical canvas that scales cleanly
to 160 mm (6.30 in) A4 text width with >= 9 pt printed labels and zero overlap.
"""
from __future__ import annotations

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures" / "background"
OUT_SVG = ROOT / "figures" / "source"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_SVG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 10.0,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# Restrained scientific colorblind-safe palette (used only for semantic distinction)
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


def box(
    ax,
    x,
    y,
    w,
    h,
    text,
    fc="white",
    ec=INK,
    lw=1.0,
    ls="-",
    fontsize=9.5,
    weight="normal",
    text_color=INK,
    pad=0.02,
):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size=0.08",
        facecolor=fc,
        edgecolor=ec,
        linewidth=lw,
        linestyle=ls,
        zorder=3,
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
        zorder=4,
    )
    return p


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.1, ls="-", rad=0.0):
    arr = FancyArrowPatch(
        (x1, y1),
        (x2, y2),
        arrowstyle="-|>,head_length=5.0,head_width=2.8",
        color=color,
        linewidth=lw,
        linestyle=ls,
        connectionstyle=f"arc3,rad={rad}",
        zorder=2,
    )
    ax.add_patch(arr)


def save_fig(fig, stem: str, pad_inches: float = 0.06):
    pdf_path = OUT_PDF / f"{stem}.pdf"
    svg_path = OUT_SVG / f"{stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=pad_inches)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=pad_inches)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} and {svg_path.relative_to(ROOT)}")


def make_fig_bg_01():
    """FIG-BG-01: Conceptual candidate-conditioned short-video ranking pipeline."""
    fig, ax = plt.subplots(figsize=(7.6, 1.98))
    ax.set_xlim(0, 12.6)
    ax.set_ylim(0.08, 3.45)
    ax.axis("off")

    # Upstream dashed candidate generation
    box(
        ax,
        0.08,
        0.18,
        2.05,
        0.98,
        "Candidate\nGeneration\n(upstream)",
        fc=LIGHT,
        ec=MUTED,
        lw=0.9,
        ls="--",
        fontsize=8.5,
        text_color=SLATE,
    )

    # Three core inputs
    box(
        ax,
        2.55,
        2.58,
        2.85,
        0.74,
        "User context ($u$)",
        fc=LIGHT,
        ec=SLATE,
        lw=1.0,
        fontsize=9.4,
        weight="bold",
    )
    box(
        ax,
        2.55,
        1.38,
        2.85,
        0.86,
        "Causal history $H_u(t)$\n$[i_1, i_2, \\ldots, i_N]$ before $t$",
        fc=NAVY_FILL,
        ec=NAVY,
        lw=1.1,
        fontsize=9.2,
    )
    box(
        ax,
        2.55,
        0.22,
        2.85,
        0.86,
        "Candidate video ($c$)\nfrom candidate pool",
        fc=TEAL_FILL,
        ec=TEAL,
        lw=1.1,
        fontsize=9.2,
    )

    arrow(ax, 2.17, 0.65, 2.51, 0.65, color=MUTED, ls="--", lw=1.0)

    # Compact policy transformation pill between H_u(t) and Ranking Model
    box(
        ax,
        5.74,
        1.44,
        1.28,
        0.74,
        "Policy $\\pi$\n$\\rightarrow \\tilde{H}$",
        fc="white",
        ec=NAVY,
        lw=1.0,
        ls="--",
        fontsize=8.6,
        weight="bold",
        text_color=NAVY,
    )
    arrow(ax, 5.44, 1.81, 5.70, 1.81, color=NAVY, lw=1.1)

    # Conceptual ranking model
    box(
        ax,
        7.40,
        0.52,
        2.32,
        2.50,
        "Ranking Model\n$f_\\theta(u, c, \\tilde{H})$\n\nItem & user\nembeddings\nCandidate-aware\naggregation\nScoring head",
        fc="white",
        ec=NAVY,
        lw=1.25,
        fontsize=8.7,
    )

    arrow(ax, 5.44, 2.95, 7.36, 2.52, color=SLATE, lw=1.05)
    arrow(ax, 7.06, 1.81, 7.36, 1.81, color=NAVY, lw=1.15)
    arrow(ax, 5.44, 0.65, 7.36, 1.02, color=TEAL, lw=1.1)

    # Logit -> Probability output
    box(
        ax,
        10.12,
        2.05,
        2.38,
        0.95,
        "Ranking score\nlogit $z \\in \\mathbb{R}$",
        fc=LIGHT,
        ec=SLATE,
        lw=1.0,
        fontsize=8.9,
    )
    box(
        ax,
        10.12,
        0.52,
        2.38,
        1.00,
        "Predicted prob.\n$\\hat{y} = \\sigma(z) \\in (0, 1)$",
        fc=TEAL_FILL,
        ec=TEAL,
        lw=1.15,
        fontsize=8.7,
        weight="bold",
    )

    arrow(ax, 9.74, 2.25, 10.08, 2.50, color=SLATE, lw=1.05)
    arrow(ax, 11.31, 2.00, 11.31, 1.56, color=TEAL, lw=1.1)

    save_fig(fig, "fig_bg_01_ranking_pipeline")


def make_fig_bg_02():
    """FIG-BG-02: Illustrative comparison of four history-management mechanisms."""
    fig, ax = plt.subplots(figsize=(7.6, 3.32))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(-0.70, 5.12)
    ax.axis("off")

    # Non-overlapping column headers aligned strictly to each column span
    ax.text(1.25, 4.92, "Mechanism", ha="center", va="center", fontsize=9.3, fontweight="bold", color=INK)
    ax.text(5.78, 4.92, "Available History $H_u(t)$ (old $\\rightarrow$ new)", ha="center", va="center", fontsize=9.2, fontweight="bold", color=INK)
    ax.text(10.72, 4.92, "Retrieved / Model Input", ha="center", va="center", fontsize=9.3, fontweight="bold", color=INK)
    ax.plot([0.06, 12.14], [4.70, 4.70], color=BORDER, lw=0.9)

    tracks = [
        {
            "y": 3.85,
            "label": "1. Full History\n(unbounded)",
            "selected": [1, 2, 3, 4, 5, 6, 7, 8],
            "color": SLATE,
            "fill": "#E5E7EB",
            "summary": "Read: 8 tokens\nModel: 8 tokens",
            "mode": "select",
        },
        {
            "y": 2.75,
            "label": "2. Recent-$K$\nTruncation ($K=3$)",
            "selected": [6, 7, 8],
            "color": TEAL,
            "fill": TEAL_FILL,
            "summary": "Read: 3 recent\nModel: 3 tokens",
            "mode": "select",
        },
        {
            "y": 1.58,
            "label": "3. Summary-Based\nSelective Retrieval",
            "selected": [2, 5, 8],
            "color": NAVY,
            "fill": NAVY_FILL,
            "summary": "Read: 3 + summaries\nModel: 3 tokens",
            "mode": "selective",
        },
        {
            "y": 0.48,
            "label": "4. Representation\nCompression",
            "selected": [3, 4, 5, 6, 7, 8],
            "color": ORANGE,
            "fill": ORANGE_FILL,
            "summary": "Read: 6 tokens\nModel: 3 merged reps",
            "mode": "compress",
        },
    ]

    x0 = 2.88
    dx = 0.74
    bw = 0.60
    bh = 0.50

    for tr in tracks:
        y = tr["y"]
        ax.text(0.06, y + bh / 2, tr["label"], ha="left", va="center", fontsize=8.5, fontweight="bold", color=INK, linespacing=1.20)

        if tr["mode"] == "selective":
            for bidx, bx in enumerate([x0, x0 + 4 * dx]):
                span_w = 4 * dx - (dx - bw)
                p = FancyBboxPatch(
                    (bx, y + bh + 0.11),
                    span_w,
                    0.24,
                    boxstyle="round,pad=0.01,rounding_size=0.04",
                    facecolor="#E2E8F0",
                    edgecolor=NAVY,
                    linewidth=0.75,
                    linestyle="--",
                )
                ax.add_patch(p)
                ax.text(bx + span_w / 2, y + bh + 0.23, f"Block summary {bidx + 1}", ha="center", va="center", fontsize=7.9, color=NAVY)

        for idx in range(1, 9):
            bx = x0 + (idx - 1) * dx
            is_sel = idx in tr["selected"]
            fc = tr["fill"] if is_sel else "white"
            ec = tr["color"] if is_sel else BORDER
            lw = 1.15 if is_sel else 0.75
            tc = INK if is_sel else "#9CA3AF"
            ls = "-" if is_sel else ":"
            p = FancyBboxPatch(
                (bx, y),
                bw,
                bh,
                boxstyle="round,pad=0.01,rounding_size=0.05",
                facecolor=fc,
                edgecolor=ec,
                linewidth=lw,
                linestyle=ls,
                zorder=3,
            )
            ax.add_patch(p)
            ax.text(bx + bw / 2, y + bh / 2, f"$i_{idx}$", ha="center", va="center", fontsize=9.0, color=tc, fontweight="bold" if is_sel else "normal", zorder=4)

        if tr["mode"] == "compress":
            for pair_i, (a, b) in enumerate([(3, 4), (5, 6), (7, 8)]):
                xm = x0 + ((a - 1) + (b - 1)) / 2 * dx + bw / 2
                ym = y - 0.30
                ax.plot([x0 + (a - 1) * dx + bw / 2, xm], [y - 0.02, ym + 0.13], color=ORANGE, lw=0.95)
                ax.plot([x0 + (b - 1) * dx + bw / 2, xm], [y - 0.02, ym + 0.13], color=ORANGE, lw=0.95)
                mp = FancyBboxPatch(
                    (xm - 0.32, ym - 0.12),
                    0.64,
                    0.24,
                    boxstyle="round,pad=0.01,rounding_size=0.05",
                    facecolor=ORANGE,
                    edgecolor=ORANGE,
                    linewidth=0.9,
                    zorder=4,
                )
                ax.add_patch(mp)
                ax.text(xm, ym, f"$\\tilde{{e}}_{pair_i+1}$", ha="center", va="center", fontsize=8.4, color="white", fontweight="bold", zorder=5)

        arrow(ax, x0 + 8 * dx - 0.04, y + bh / 2, 9.26, y + bh / 2, color=tr["color"], lw=1.05)
        box(
            ax,
            9.34,
            y - 0.05,
            2.76,
            bh + 0.10,
            tr["summary"],
            fc=LIGHT,
            ec=tr["color"],
            lw=0.95,
            fontsize=8.8,
            text_color=INK,
        )

    ax.text(
        6.10,
        -0.34,
        "Illustrative schematic (not to scale; evaluated histories reach 2,048 items).\n"
        "Selected raw tokens $i_k$ vs. aggregated representations $\\tilde{e}_m$.",
        ha="center",
        va="center",
        fontsize=8.3,
        style="italic",
        color=MUTED,
        linespacing=1.28,
        clip_on=False,
    )

    save_fig(fig, "fig_bg_02_history_mechanisms", pad_inches=0.1)


def make_fig_bg_03():
    """FIG-BG-03: Logical serving-resource decomposition across request stages."""
    fig, ax = plt.subplots(figsize=(7.6, 2.08))
    ax.set_xlim(0, 12.2)
    ax.set_ylim(0.05, 3.80)
    ax.axis("off")

    stages = [
        (0.08, "1. Policy\nDecision", "Select $K$ via $\\pi$\n(selector CPU;\nsummary read\nif contextual)", NAVY, NAVY_FILL, "-"),
        (2.55, "2. Storage\nRetrieval", "Indexed lookup\n(read tokens,\nlogical bytes,\nsnapshot I/O)", TEAL, TEAL_FILL, "-"),
        (5.02, "3. Optional\nData Transfer", "Local in-process\nor remote RPC\n(RPC bytes,\nnetwork RTT)", MUTED, LIGHT, "--"),
        (7.49, "4. Ranking\nInference", "Score $(u, c, \\tilde{H})$\n(model tokens,\nlinear MACs,\nCPU / lock wait)", NAVY, NAVY_FILL, "-"),
        (9.96, "5. Response\nOutput", "Return $\\hat{y}$\n(throughput,\nmeasured req.\nlatency)", SLATE, LIGHT, "-"),
    ]

    w = 2.14
    h_top = 0.84
    h_bot = 1.48
    y_top = 2.86
    y_bot = 1.18

    for idx, (x, title, detail, ec, fc, ls) in enumerate(stages):
        box(ax, x, y_top, w, h_top, title, fc=fc, ec=ec, lw=1.1, ls=ls, fontsize=9.1, weight="bold", text_color=INK)
        box(ax, x, y_bot, w, h_bot, detail, fc="white", ec=BORDER, lw=0.85, ls=ls, fontsize=8.4, text_color=SLATE)
        if idx < len(stages) - 1:
            arrow(ax, x + w + 0.04, y_top + h_top / 2, stages[idx + 1][0] - 0.04, y_top + h_top / 2, color=SLATE, lw=1.1)

    yb = 0.72
    ax.plot([0.10, 0.10, 12.10, 12.10], [yb + 0.18, yb, yb, yb + 0.18], color=INK, lw=0.95)
    ax.text(
        6.10,
        0.30,
        "Measured End-to-End Request Latency (p50, p95, p99) and System Throughput (requests/s)\n"
        "(Measured system quantity under concurrency; not an unconditional sum of independent stage percentiles)",
        ha="center",
        va="center",
        fontsize=8.5,
        color=INK,
        linespacing=1.28,
    )

    save_fig(fig, "fig_bg_03_serving_decomposition")


if __name__ == "__main__":
    make_fig_bg_01()
    make_fig_bg_02()
    make_fig_bg_03()
