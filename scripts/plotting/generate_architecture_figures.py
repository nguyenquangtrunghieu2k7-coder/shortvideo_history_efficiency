"""Generate Batch 05B vector figures for Chapter 4 (Proposed Framework).

Outputs native vector PDFs under figures/architecture/ and editable SVGs under
figures/source/ with embedded selectable glyphs (pdf.fonttype=42, svg.fonttype='none').
All dimensions, formulas, and calibration numbers are verified directly against
canonical revision 8561ac6 (m4_ranker.py, m4_behavior.py, m3_store.py,
global_policy.py, global_serving.py, calibration.json, compiled_plans.json).
"""
from __future__ import annotations

from pathlib import Path
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures" / "architecture"
OUT_SVG = ROOT / "figures" / "source"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_SVG.mkdir(parents=True, exist_ok=True)

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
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
    fontsize=7.8,
    weight="normal",
    text_color=INK,
    pad=0.03,
    rounding=0.10,
    zorder=3,
):
    p = FancyBboxPatch(
        (x, y),
        w,
        h,
        boxstyle=f"round,pad={pad},rounding_size={rounding}",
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
        linespacing=1.22,
        zorder=zorder + 1,
    )
    return p


def arrow(ax, x1, y1, x2, y2, color=SLATE, lw=1.05, ls="-", zorder=5):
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


def save_fig(fig, stem: str):
    pdf_path = OUT_PDF / f"{stem}.pdf"
    svg_path = OUT_SVG / f"{stem}.svg"
    fig.savefig(pdf_path, bbox_inches="tight", pad_inches=0.05)
    fig.savefig(svg_path, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)
    print(f"Saved {pdf_path.relative_to(ROOT)} and {svg_path.relative_to(ROOT)}")


def make_fig_03_framework_overview():
    """FIG-03: End-to-end Global History Policy framework (offline/update vs. online)."""
    fig, ax = plt.subplots(figsize=(10.4, 4.85))
    ax.set_xlim(0, 18.6)
    ax.set_ylim(0, 8.6)
    ax.axis("off")

    # Region 1: Offline Fitting & Retraining-Free Policy Compilation / Update
    reg_off = FancyBboxPatch(
        (0.14, 4.55),
        18.32,
        3.90,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="#F9FAFB",
        edgecolor=BORDER,
        linewidth=1.0,
        linestyle="--",
        zorder=1,
    )
    ax.add_patch(reg_off)
    ax.text(
        0.40,
        8.16,
        "Phase 1: Offline Fitting & Retraining-Free Policy Compilation / Update",
        ha="left",
        va="center",
        fontsize=9.6,
        fontweight="bold",
        color=NAVY,
        zorder=2,
    )

    # Top row inside Phase 1
    box(
        ax,
        0.40,
        6.45,
        2.95,
        1.32,
        "Causal Training\nHistories\n$[t - 24\\,\\mathrm{h}, t)$,\ncap 2,048",
        fc="white",
        ec=SLATE,
        fontsize=8.0,
    )
    box(
        ax,
        3.90,
        6.45,
        3.45,
        1.32,
        "Fit & Freeze Shared\nBehavioral Ranker $\\theta$\nPPMI-SVD + residuals;\nmulti-mode training",
        fc=NAVY_FILL,
        ec=NAVY,
        lw=1.1,
        fontsize=7.9,
    )
    box(
        ax,
        7.90,
        6.45,
        3.35,
        1.32,
        "Validation Calibration\n4,366 val-fit reqs\n8 budgets $\\mathcal{K}_0$:\n$\\bar{n}(k),\\; \\bar{\\ell}(k),\\; \\bar{m}(k)$",
        fc=NAVY_FILL,
        ec=NAVY,
        lw=1.0,
        fontsize=7.9,
    )
    arrow(ax, 3.40, 7.11, 3.85, 7.11, color=NAVY)
    arrow(ax, 7.40, 7.11, 7.85, 7.11, color=NAVY)

    # Policy-update sub-box on right of Phase 1
    upd = FancyBboxPatch(
        (11.82, 4.74),
        6.40,
        3.14,
        boxstyle="round,pad=0.03,rounding_size=0.12",
        facecolor=TEAL_FILL,
        edgecolor=TEAL,
        linewidth=1.05,
        linestyle=":",
        zorder=2,
    )
    ax.add_patch(upd)
    ax.text(
        15.02,
        7.64,
        "Policy Update Path (No Ranker Retraining)",
        ha="center",
        va="center",
        fontsize=8.0,
        fontweight="bold",
        color=TEAL,
        zorder=3,
    )
    box(
        ax,
        12.04,
        6.18,
        2.76,
        1.14,
        "Operator Policy Doc\n$\\alpha$, hard caps,\noptional avg. $\\bar{B}$, rev.",
        fc="white",
        ec=TEAL,
        fontsize=7.7,
    )
    box(
        ax,
        15.22,
        6.18,
        2.78,
        1.14,
        "GHP Compiler\nExact $O(A^2)$ fixed &\n2-budget enumeration",
        fc="white",
        ec=TEAL,
        lw=1.15,
        weight="bold",
        text_color=TEAL,
        fontsize=7.0,
    )
    box(
        ax,
        12.04,
        4.92,
        5.96,
        0.92,
        "Compiled Policy Plan\n$(k_a, k_b, p_b)$, expected tokens / BCE, revision",
        fc="white",
        ec=NAVY,
        lw=1.1,
        weight="bold",
        fontsize=7.1,
    )
    arrow(ax, 14.84, 6.75, 15.17, 6.75, color=TEAL)
    arrow(ax, 11.30, 6.75, 11.99, 6.75, color=NAVY, ls="--")
    ax.text(11.58, 6.95, "cal.", ha="center", va="bottom", fontsize=7.2, color=NAVY)
    arrow(ax, 16.60, 6.13, 16.60, 5.89, color=TEAL)

    # Immutable signed snapshot box neatly placed left-center (no crossing!)
    box(
        ax,
        3.90,
        4.78,
        7.35,
        1.12,
        "Immutable Signed History Snapshot\n8 SQLite Shards + HMAC-SHA256\nIndexed (key, pos) tokens; summaries unused by GHP",
        fc="white",
        ec=SLATE,
        lw=1.0,
        fontsize=6.85,
    )
    ax.plot([1.88, 1.88, 3.85], [6.40, 5.36, 5.36], color=SLATE, lw=1.05, zorder=4)
    arrow(ax, 3.60, 5.36, 3.85, 5.36, color=SLATE)

    # Region 2: Online Ranking Path
    reg_on = FancyBboxPatch(
        (0.14, 0.16),
        18.32,
        3.62,
        boxstyle="round,pad=0.04,rounding_size=0.16",
        facecolor="white",
        edgecolor=NAVY,
        linewidth=1.15,
        zorder=1,
    )
    ax.add_patch(reg_on)
    ax.text(
        0.40,
        3.48,
        "Phase 2: Online Ranking Path (1 Counted Indexed Lookup, 0 Summary Reads, No Learned Selector)",
        ha="left",
        va="center",
        fontsize=9.5,
        fontweight="bold",
        color=INK,
        zorder=2,
    )

    by = 0.96
    bh = 1.86
    box(ax, 0.40, by, 2.38, bh, "Request\nhistory key,\ncandidate $c$,\nuser $u$", fc=LIGHT, ec=SLATE, fontsize=7.9)
    box(ax, 3.22, by, 2.82, bh, "Active Policy\nCheck file digest;\nrecompile only\non doc change", fc=TEAL_FILL, ec=TEAL, fontsize=7.8)
    box(ax, 6.48, by, 2.95, bh, "Budget Assign.\nSHA-256(\"global-v1:\"\n+ key) vs. $\\lfloor p_b 2^{64}\\rfloor$\n$\\rightarrow$ nominal $K$", fc=TEAL_FILL, ec=TEAL, lw=1.1, fontsize=7.7)
    box(ax, 9.88, by, 2.95, bh, "Indexed Lookup\nRoute to 1 shard;\nfetch positions\n$N{-}K_{\\mathrm{eff}}\\ldots N{-}1$", fc=NAVY_FILL, ec=NAVY, lw=1.1, fontsize=7.8)
    box(ax, 13.28, by, 2.65, bh, "Frozen Shared\nRanker $\\theta$\n2-head attn +\n225-D head", fc=NAVY_FILL, ec=NAVY, lw=1.2, weight="bold", fontsize=7.9)
    box(ax, 16.36, by, 1.86, bh, "Response\n$\\hat{y}=\\sigma(z)$\n+ token /\nMAC stats", fc=LIGHT, ec=INK, lw=1.1, fontsize=7.8)

    arrow(ax, 2.82, by + bh / 2, 3.17, by + bh / 2, color=INK)
    arrow(ax, 6.08, by + bh / 2, 6.43, by + bh / 2, color=TEAL)
    arrow(ax, 9.48, by + bh / 2, 9.83, by + bh / 2, color=NAVY)
    arrow(ax, 12.88, by + bh / 2, 13.23, by + bh / 2, color=NAVY)
    arrow(ax, 15.98, by + bh / 2, 16.31, by + bh / 2, color=INK)

    # Clean non-overlapping cross-phase routes in the gap y = 3.84..4.50
    # 1. Compiled Policy Plan -> Active Policy (y=4.22)
    ax.plot([15.02, 15.02, 4.63, 4.63], [4.88, 4.24, 4.24, 2.88], color=TEAL, lw=1.2, ls="--", zorder=5)
    arrow(ax, 4.63, 3.08, 4.63, 2.87, color=TEAL, lw=1.2, zorder=5)
    ax.text(7.55, 4.29, "validated compiled plan", ha="center", va="bottom", fontsize=7.5, color=TEAL, style="italic")

    # 2. Signed Snapshot -> Indexed Lookup (clean vertical drop at x=10.65)
    ax.plot([10.65, 10.65], [4.80, 2.88], color=SLATE, lw=1.1, zorder=5)
    arrow(ax, 10.65, 3.08, 10.65, 2.87, color=SLATE, lw=1.1, zorder=5)
    ax.text(10.52, 4.02, "read-only shards", ha="right", va="center", fontsize=7.3, color=SLATE, style="italic")

    # 3. Frozen Ranker theta -> Frozen Shared Ranker (route cleanly via gap between boxes at x=11.55, then right along y=4.02!)
    ax.plot([5.62, 5.62, 11.52, 11.52, 14.60, 14.60], [6.40, 6.14, 6.14, 4.00, 4.00, 2.88], color=NAVY, lw=1.15, ls="-.", zorder=5)
    arrow(ax, 14.60, 3.08, 14.60, 2.87, color=NAVY, lw=1.15, zorder=5)
    ax.text(14.74, 4.00, "frozen $\\theta$", ha="left", va="center", fontsize=7.6, color=NAVY, fontweight="bold")

    # Runtime invariants bar
    ax.text(
        9.30,
        0.46,
        "Verified online invariants: read tokens = model tokens = $K_{\\mathrm{eff}} = \\min(N, K)$, logical bytes = $16 K_{\\mathrm{eff}}$, linear MACs = $21{,}696 + 6{,}288\\,\\max(K_{\\mathrm{eff}}, 1)$.",
        ha="center",
        va="center",
        fontsize=7.6,
        color=SLATE,
    )

    save_fig(fig, "fig_arch_01_framework_overview")


def make_fig_02_shared_ranker():
    """FIG-02: Exact Shared Behavioral Ranker architecture (verified vs. m4_ranker.py)."""
    fig, ax = plt.subplots(figsize=(10.6, 5.25))
    ax.set_xlim(0, 18.8)
    ax.set_ylim(0, 9.2)
    ax.axis("off")

    ax.text(
        0.14,
        8.92,
        "Exact Shared Behavioral Ranker Architecture (Candidate- & User-Conditioned Two-Head Attention; $d = 32$)",
        ha="left",
        va="center",
        fontsize=9.8,
        fontweight="bold",
        color=INK,
    )

    # ---- Column 1: Inputs & Shared Representations (x = 0.15 .. 5.55) ----
    box(ax, 0.15, 7.18, 2.45, 1.28, "History IDs\n$[i_1, \\ldots, i_T]$, mask $m_j$\n$T=\\max(L_{\\mathrm{val}}, 1)$", fc=LIGHT, ec=SLATE, fontsize=6.75)
    box(ax, 2.85, 7.18, 2.65, 1.28, "Candidate ID $c$\n(shares item\nembedding table)", fc=LIGHT, ec=TEAL, fontsize=7.1)

    emb_group = FancyBboxPatch(
        (0.15, 3.10),
        5.35,
        3.62,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=NAVY_FILL,
        edgecolor=NAVY,
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(emb_group)
    ax.text(2.82, 6.48, "Shared Additive Item Embedding (32D)", ha="center", va="center", fontsize=7.4, fontweight="bold", color=NAVY)
    box(ax, 0.38, 5.36, 4.90, 0.86, "Frozen Behavioral $\\mathbf{b}_i$ (32D)\nTrain-only PPMI-SVD (0 if inactive / <UNK>)", fc="white", ec=NAVY, fontsize=6.75)
    box(ax, 0.38, 4.24, 4.90, 0.88, "Learned Hashed Residual $\\mathbf{r}_{h(i)}$ (32D)\n32,768 rows; $h(i) = 1 + ((i{-}1)\\ \\mathrm{mod}\\ 32767)$", fc="white", ec=TEAL, fontsize=6.75)
    box(ax, 0.38, 3.26, 4.90, 0.74, "Additive Sum: $\\mathbf{e}_i = \\mathbf{b}_i + \\mathbf{r}_{h(i)}$ (32D)\nHistory $\\mathbf{x}_j$ and Candidate $\\mathbf{v}_c$", fc="white", ec=INK, lw=1.15, weight="bold", fontsize=6.85)
    arrow(ax, 1.38, 7.14, 1.38, 6.76, color=SLATE)
    arrow(ax, 4.18, 7.14, 4.18, 6.76, color=TEAL)
    arrow(ax, 2.82, 5.32, 2.82, 5.16, color=NAVY, lw=0.95)
    arrow(ax, 2.82, 4.20, 2.82, 4.04, color=TEAL, lw=0.95)

    # User input + table
    box(ax, 0.15, 1.24, 1.70, 1.24, "User ID $u$\nIndex:\n$u\\ \\mathrm{mod}\\ 4096$", fc=LIGHT, ec=NAVY, fontsize=7.0)
    box(ax, 2.15, 1.24, 3.35, 1.24, "User Embedding Table\n4,096 $\\times$ 32D (learned)\n$\\rightarrow$ User Vector $\\mathbf{v}_u$ (32D)", fc=NAVY_FILL, ec=NAVY, fontsize=7.1)
    arrow(ax, 1.89, 1.86, 2.11, 1.86, color=NAVY)

    # ---- Column 2: Candidate- & User-Conditioned Two-Head Attention (x = 6.25 .. 12.15) ----
    attn_group = FancyBboxPatch(
        (6.25, 3.10),
        5.90,
        5.36,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=TEAL_FILL,
        edgecolor=TEAL,
        linewidth=1.1,
        zorder=1,
    )
    ax.add_patch(attn_group)
    ax.text(9.20, 8.20, "Two-Head Attention Pooling (Non-Transformer)", ha="center", va="center", fontsize=6.95, fontweight="bold", color=TEAL)

    box(
        ax,
        6.50,
        6.48,
        5.40,
        1.40,
        "Per-Token Feature $\\phi_j$ (129D = $4{\\times}32 + 1$)\n"
        "$[\\mathbf{x}_j,\\; \\mathbf{v}_c,\\; \\mathbf{v}_u,\\; \\mathbf{x}_j \\odot \\mathbf{v}_c,\\; \\rho_j]$\n"
        "Recency $\\rho_j = \\log(1 + L_{\\mathrm{val}} - j)/\\log(2049)$",
        fc="white",
        ec=TEAL,
        fontsize=7.0,
    )
    box(
        ax,
        6.50,
        4.92,
        5.40,
        1.14,
        "Attention Scoring MLP (6,288 MACs / token)\n"
        "Linear(129, 48) $\\rightarrow$ GELU $\\rightarrow$ Linear(48, 2)\n"
        "Clip logits to $[-20, 20]$",
        fc="white",
        ec=INK,
        lw=1.05,
        fontsize=6.95,
    )
    box(
        ax,
        6.50,
        3.32,
        5.40,
        1.18,
        "Masked Two-Head Weighted Sum\n"
        "Head $h\\in\\{1,2\\}$: $w_{j,h} \\propto m_j \\exp(\\ell_{j,h})$ (denom $\\geq 10^{-8}$)\n"
        "Interests $\\mathbf{p}_1, \\mathbf{p}_2 \\in \\mathbb{R}^{32}$ ($\\mathbf{0}$ if $L_{\\mathrm{model}}=0$)",
        fc="white",
        ec=TEAL,
        lw=1.15,
        weight="bold",
        fontsize=6.35,
    )
    arrow(ax, 9.20, 6.44, 9.20, 6.10, color=TEAL)
    arrow(ax, 9.20, 4.88, 9.20, 4.54, color=TEAL)

    # Clean input routing from Col 1 -> Col 2
    ax.plot([5.54, 5.88, 5.88, 6.46], [3.65, 3.65, 7.36, 7.36], color=NAVY, lw=1.1, zorder=4)
    arrow(ax, 6.26, 7.36, 6.46, 7.36, color=NAVY, lw=1.1)
    ax.text(5.88, 7.50, "$\\mathbf{x}_j, \\mathbf{v}_c$", ha="center", va="bottom", fontsize=7.3, color=NAVY, fontweight="bold")

    ax.plot([5.54, 6.04, 6.04, 6.46], [2.10, 2.10, 6.95, 6.95], color=SLATE, lw=0.95, ls="--", zorder=4)
    arrow(ax, 6.26, 6.95, 6.46, 6.95, color=SLATE, lw=0.95)
    ax.text(6.04, 2.66, "$\\mathbf{v}_u$", ha="left", va="center", fontsize=7.2, color=SLATE)

    # ---- Column 3: Interaction Vector & Prediction Head (x = 12.85 .. 18.65) ----
    head_group = FancyBboxPatch(
        (12.85, 1.24),
        5.80,
        7.22,
        boxstyle="round,pad=0.04,rounding_size=0.12",
        facecolor=LIGHT,
        edgecolor=INK,
        linewidth=1.15,
        zorder=1,
    )
    ax.add_patch(head_group)
    ax.text(15.75, 8.20, "Interaction Vector & Prediction Head", ha="center", va="center", fontsize=8.1, fontweight="bold", color=INK)

    box(
        ax,
        13.10,
        5.12,
        5.30,
        2.78,
        "225-D Feature Concatenation ($7{\\times}32 + 1$)\n"
        "1. Candidate $\\mathbf{v}_c$ (32D)     2. User $\\mathbf{v}_u$ (32D)\n"
        "3. Interest $\\mathbf{p}_1$ (32D)     4. Interest $\\mathbf{p}_2$ (32D)\n"
        "5. $\\mathbf{v}_c \\odot \\mathbf{p}_1$ (32D)       6. $\\mathbf{v}_c \\odot \\mathbf{p}_2$ (32D)\n"
        "7. $\\mathbf{p}_1 \\odot \\mathbf{p}_2$ (32D)\n"
        "8. Scalar length: $\\log(1 + L_{\\mathrm{model}})/\\log(2049)$",
        fc="white",
        ec=NAVY,
        lw=1.1,
        fontsize=7.45,
    )
    box(
        ax,
        13.10,
        2.88,
        5.30,
        1.78,
        "Prediction Head (21,696 MACs / request)\n"
        "Linear(225, 96) $\\rightarrow$ LayerNorm(96) $\\rightarrow$ GELU\n"
        "$\\rightarrow$ Dropout(0.25, training only)\n"
        "$\\rightarrow$ Linear(96, 1)",
        fc=ORANGE_FILL,
        ec=ORANGE,
        lw=1.1,
        fontsize=7.5,
    )
    box(
        ax,
        13.75,
        1.52,
        4.00,
        0.90,
        "Scalar Logit $z \\rightarrow \\hat{y} = \\sigma(z) \\in (0, 1)$",
        fc="white",
        ec=INK,
        lw=1.2,
        weight="bold",
        fontsize=7.8,
    )
    arrow(ax, 15.75, 5.08, 15.75, 4.70, color=INK)
    arrow(ax, 15.75, 2.84, 15.75, 2.46, color=INK)

    # Pooled p1, p2 -> 225D concat
    ax.plot([11.94, 12.40, 12.40, 13.06], [3.90, 3.90, 5.95, 5.95], color=TEAL, lw=1.25, zorder=5)
    arrow(ax, 12.86, 5.95, 13.06, 5.95, color=TEAL, lw=1.25)
    ax.text(12.25, 4.35, "$\\mathbf{p}_1, \\mathbf{p}_2$", ha="center", va="bottom", fontsize=7.0, fontweight="bold", color=TEAL)

    # Explicit bypass corridors underneath Attention Pooling for v_c and v_u
    ax.plot([3.50, 3.50, 12.56, 12.56, 13.06], [3.06, 2.42, 2.42, 6.90, 6.90], color=TEAL, lw=1.1, ls="--", zorder=4)
    arrow(ax, 12.86, 6.90, 13.06, 6.90, color=TEAL, lw=1.1)
    ax.text(9.15, 2.50, "Direct candidate bypass $\\mathbf{v}_c$ (32D)", ha="center", va="bottom", fontsize=7.5, color=TEAL, style="italic")

    ax.plot([5.54, 12.70, 12.70, 13.06], [1.62, 1.62, 6.56, 6.56], color=NAVY, lw=1.1, ls="--", zorder=4)
    arrow(ax, 12.86, 6.56, 13.06, 6.56, color=NAVY, lw=1.1)
    ax.text(9.15, 1.70, "Direct user bypass $\\mathbf{v}_u$ (32D)", ha="center", va="bottom", fontsize=7.5, color=NAVY, style="italic")

    # Bottom empty-history accounting note
    ax.text(
        9.40,
        0.52,
        "Empty-history serving ($K_{\\mathrm{eff}}=0$): engine passes 1 masked padding token ($m_1=0$), giving $\\mathbf{p}_1=\\mathbf{p}_2=\\mathbf{0}$, $L_{\\mathrm{model}}=0$, and $27{,}984$ linear MACs.",
        ha="center",
        va="center",
        fontsize=7.65,
        color=SLATE,
    )

    save_fig(fig, "fig_arch_02_shared_ranker")


def make_fig_ghp_compilation():
    """FIG-GHP: Policy compilation geometry on canonical validation calibration (4,366 reqs)."""
    fig, ax = plt.subplots(figsize=(8.0, 3.45))

    hull_pts = [(0, 0.0, 0.283219923), (50, 48.975034, 0.281758243), (100, 95.007787, 0.281169852)]
    dom_pts = [(5, 4.989464, 0.286582673), (10, 9.966331, 0.284406324), (20, 19.863949, 0.282936371)]

    hx = np.array([p[1] for p in hull_pts])
    hy = np.array([p[2] for p in hull_pts])

    n100, b100 = 95.007787, 0.281169852
    n2048, b2048 = 574.074439, 0.280734342
    slope_far = (b2048 - b100) / (n2048 - n100)
    x_edge = 106.0
    y_edge = b100 + slope_far * (x_edge - n100)

    env_x = np.append(hx, x_edge)
    env_y = np.append(hy, y_edge)
    ax.fill_between(env_x, env_y, 0.2874, color=NAVY_FILL, alpha=0.42, zorder=1, label="Feasible mixture region (above envelope)")

    # Lower convex envelope ONLY connecting extreme vertices K=0, 50, 100 -> 2048
    ax.plot(hx, hy, color=NAVY, linewidth=2.0, linestyle="-", zorder=3, label="Lower convex envelope (quality-only, $\\alpha=1$)")
    ax.plot([n100, x_edge], [b100, y_edge], color=NAVY, linewidth=1.6, linestyle="--", zorder=3)

    # Suboptimal mixture chord K=10..50
    ax.plot([9.966331, 48.975034], [0.284406324, 0.281758243], color=MUTED, linewidth=0.95, linestyle=":", zorder=2, label="Non-optimal feasible mixture (e.g., $K\\in\\{10,50\\}$)")

    # Fixed actions strictly above the lower convex envelope (K=5, 10, 20; K=1 off-scale above)
    ax.scatter(
        [p[1] for p in dom_pts],
        [p[2] for p in dom_pts],
        marker="s",
        s=46,
        facecolor="white",
        edgecolor=SLATE,
        linewidth=1.2,
        zorder=4,
        label="Above lower convex envelope ($K\\in\\{1,5,10,20\\}$)",
    )

    # Envelope vertices (K=0, 50, 100)
    ax.scatter(
        hx,
        hy,
        marker="o",
        s=54,
        facecolor=NAVY,
        edgecolor=INK,
        linewidth=0.9,
        zorder=5,
        label="Envelope vertex actions ($K\\in\\{0,50,100,2048\\}$)",
    )

    # Expected average budget B_bar = 30
    ax.axvline(30.0, color=TEAL, linewidth=1.4, linestyle="--", zorder=2)
    ax.text(31.4, 0.28705, "Expected budget\n$\\bar{B}=30$", ha="left", va="top", fontsize=7.6, fontweight="bold", color=TEAL, linespacing=1.12)

    # Selected Budget-30 optimal mixture
    b30_x, b30_y = 30.0, 0.28232456059433386
    ax.scatter(
        [b30_x],
        [b30_y],
        marker="*",
        s=160,
        facecolor=ORANGE,
        edgecolor=INK,
        linewidth=0.8,
        zorder=6,
        label="Compiled Budget-30 ($K\\in\\{0,50\\}$, $p_{50}=0.6126$)",
    )

    # Clean, well-separated annotations
    ax.annotate("$K=0$\n(0.00, 0.28322)", xy=(0.0, 0.283220), xytext=(2.8, 0.28175), fontsize=7.3, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.annotate("$K=1$ off-scale above\n($\\bar{n}=1.00,\\;\\bar{\\ell}=0.29689$)", xy=(1.0, 0.28725), xytext=(6.2, 0.28708), fontsize=6.9, color=MUTED, style="italic", va="top",
                arrowprops=dict(arrowstyle="->", color=MUTED, lw=0.8))
    ax.annotate("$K=5$", xy=(4.99, 0.286583), xytext=(10.2, 0.28590), fontsize=7.3, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75))
    ax.annotate("$K=10$", xy=(9.97, 0.284406), xytext=(14.5, 0.28505), fontsize=7.3, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75))
    ax.annotate("$K=20$\n(above 0–50 mix)", xy=(19.86, 0.282936), xytext=(15.5, 0.28105), fontsize=6.85, color=SLATE,
                arrowprops=dict(arrowstyle="->", color=SLATE, lw=0.75))
    ax.annotate("$K=50$\n(48.98, 0.28176)", xy=(48.98, 0.281758), xytext=(53.5, 0.28240), fontsize=7.3, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.annotate("$K=100$\n(95.01, 0.28117)", xy=(95.01, 0.281170), xytext=(72.0, 0.28185), fontsize=7.3, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))

    # Budget-30 callout
    ax.annotate(
        "Budget-30 optimum\n$\\bar{n}=30.0$, $\\bar{\\ell}=0.282325$\n$p_{50}=30/48.975\\approx0.6126$",
        xy=(b30_x, b30_y),
        xytext=(35.0, 0.28355),
        fontsize=7.35,
        color=ORANGE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.25", facecolor=ORANGE_FILL, edgecolor=ORANGE, lw=0.85),
        arrowprops=dict(arrowstyle="->", color=ORANGE, lw=1.0),
    )

    # Off-panel Full History continuation callout (cleanly above dashed continuation)
    ax.annotate(
        "Continues to $K=2048$ (Full)\n$\\bar{n}=574.07,\\;\\bar{\\ell}=0.28073$",
        xy=(103.5, 0.28117),
        xytext=(105.0, 0.28305),
        ha="right",
        va="bottom",
        fontsize=6.95,
        color=NAVY,
        style="italic",
        arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8, ls="--"),
    )

    ax.set_title(
        "Validation Calibration Geometry (4,366 Val-Fit Requests; Zoomed 0–100 Token Region)",
        fontsize=9.2,
        fontweight="bold",
        color=INK,
        pad=7,
    )
    ax.set_xlabel("Expected effective read tokens $\\bar{n}(k)$ (tokens/request)", fontsize=8.4, color=INK)
    ax.set_ylabel("Validation mean BCE $\\bar{\\ell}(k)$ (nats, lower is better)", fontsize=8.4, color=INK)
    ax.set_xlim(-3.5, 106.5)
    ax.set_ylim(0.28080, 0.28740)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(
        loc="upper right",
        frameon=True,
        facecolor="white",
        edgecolor=BORDER,
        fontsize=6.9,
        handlelength=2.0,
    )

    save_fig(fig, "fig_arch_03_ghp_compilation")


if __name__ == "__main__":
    make_fig_03_framework_overview()
    make_fig_02_shared_ranker()
    make_fig_ghp_compilation()
