"""Generate Batch 07 vector figures for Chapter 6 (Quality–Resource Evaluation).

Reads directly from committed authoritative CSV and JSON artifacts in the
research repository at canonical revision 8561ac6 and chronological revision
891dc1c via git show (csv.DictReader / json.loads — never naive comma splits).
Outputs vector PDFs under figures/evaluation/ and editable SVGs under
figures/source/ with embedded selectable glyphs (pdf.fonttype=42, svg.fonttype='none').
"""
from __future__ import annotations

import argparse
import csv
import io
import json
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT_PDF = ROOT / "figures" / "evaluation"
OUT_SVG = ROOT / "figures" / "source"
OUT_PDF.mkdir(parents=True, exist_ok=True)
OUT_SVG.mkdir(parents=True, exist_ok=True)

DEFAULT_REPO = Path("/Users/nguyenquangtrunghieu/shortvideo_history_efficiency")
DEFAULT_CANON = "8561ac6790066b39171c30f026ad4118644eda8d"
DEFAULT_CHRON = "891dc1cf6caf652a2b52569172499dee8f720922"
SE_DIR = "reports/global_release_v1/scientific_evaluation"

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8.6,
        "mathtext.fontset": "dejavusans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    }
)

# Report visual identity (FIGURE_TABLE_REGISTRY.md)
NAVY = "#1B365D"      # Global History Policy (GHP)
TEAL = "#0F766E"      # Fixed-K / Fixed-50
CHARCOAL = "#374151"  # Full History / frontier accent
ORANGE = "#C25E00"    # Learned Adaptive Selection
PURPLE = "#6D4C9E"    # Lazy Adaptive Selection
OLIVE = "#5C6F3B"     # Random / Semantic / Compression
GRAY = "#9CA3AF"      # Background / reference
BORDER = "#CBD5E1"
INK = "#111827"
LIGHT_BG = "#F8FAFC"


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


def make_fig_qr_01_fixed_k(repo: Path, canon: str, chron: str) -> None:
    """FIG-QR-01: 14-budget Fixed-K sensitivity across separate Retrospective & Chronological cohorts."""
    ks = [0, 1, 5, 10, 16, 20, 32, 50, 64, 100, 128, 256, 512, 2048]
    up = {r["policy"]: r for r in read_csv_git(repo, canon, f"{SE_DIR}/policy_comparison/unified_policies.csv")}
    ch = {r["policy"]: r for r in read_csv_git(repo, chron, "reports/experiments/chronological_validation_v1/policy_results.csv")}

    r_auc = np.array([float(up[f"recent_{k}"]["auc"]) for k in ks])
    r_bce = np.array([float(up[f"recent_{k}"]["logloss"]) for k in ks])
    r_tok = np.array([float(up[f"recent_{k}"]["read_tokens"]) for k in ks])
    r_lo = np.array([float(up[f"recent_{k}"]["delta_auc_lo95"]) for k in ks]) + float(up["recent_2048"]["auc"])
    r_hi = np.array([float(up[f"recent_{k}"]["delta_auc_hi95"]) for k in ks]) + float(up["recent_2048"]["auc"])

    c_auc = np.array([float(ch[f"fixed_{k}"]["auc"]) for k in ks])
    c_bce = np.array([float(ch[f"fixed_{k}"]["logloss"]) for k in ks])
    c_tok = np.array([float(ch[f"fixed_{k}"]["mean_read_tokens"]) for k in ks])
    c_lo = np.array([float(ch[f"fixed_{k}"]["ci95_vs_full_lo"]) for k in ks]) + float(ch["fixed_2048"]["auc"])
    c_hi = np.array([float(ch[f"fixed_{k}"]["ci95_vs_full_hi"]) for k in ks]) + float(ch["fixed_2048"]["auc"])

    fig, axes = plt.subplots(2, 2, figsize=(9.4, 4.95), sharex=True, gridspec_kw={"height_ratios": [1.08, 1.0]})
    k_arr = np.array(ks, dtype=float)
    ticks = [0, 1, 5, 10, 20, 50, 100, 256, 512, 2048]

    def fmt_symlog(ax):
        ax.set_xscale("symlog", linthresh=1.0, linscale=0.55)
        ax.set_xticks(ticks)
        ax.set_xticklabels([str(t) for t in ticks], fontsize=7.2)
        ax.set_xlim(-0.35, 2900)
        ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
        ax.spines["top"].set_visible(False)

    # Top-Left: Retrospective AUC
    ax = axes[0, 0]
    fmt_symlog(ax)
    ax.spines["right"].set_visible(False)
    ax.axhline(r_auc[-1], color=CHARCOAL, lw=1.0, ls=":", zorder=2, label="Full History (0.7079)")
    ax.fill_between(k_arr, r_lo, r_hi, color=TEAL, alpha=0.14, zorder=1, label="Full + 95% paired CI")
    ax.plot(k_arr, r_auc, color=TEAL, lw=1.7, ls="--", marker="s", ms=4.2, zorder=4, label="Fixed-K AUC")
    ax.scatter([50], [r_auc[ks.index(50)]], color=NAVY, s=46, zorder=5)
    ax.annotate("K=1 dip\n(0.6723)", xy=(1, r_auc[1]), xytext=(3.8, 0.6665), fontsize=7.0, color=INK,
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.75))
    ax.annotate("Fixed-50: 0.7071\n(-91.3% tokens)", xy=(50, r_auc[ks.index(50)]), xytext=(110, 0.6845), fontsize=7.0,
                color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.set_title("(a) Retrospective Cohort (8561ac6; 0% History OOV)", fontsize=8.8, fontweight="bold", color=INK, pad=6)
    ax.set_ylabel("Test AUC (higher is better)", fontsize=8.0, color=INK)
    ax.set_ylim(0.655, 0.716)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor=BORDER)

    # Top-Right: Chronological AUC
    ax = axes[0, 1]
    fmt_symlog(ax)
    ax.spines["right"].set_visible(False)
    ax.axhline(c_auc[-1], color=CHARCOAL, lw=1.0, ls=":", zorder=2, label="Full History (0.6520)")
    ax.fill_between(k_arr, c_lo, c_hi, color=ORANGE, alpha=0.15, zorder=1, label="Full + 95% paired CI")
    ax.plot(k_arr, c_auc, color=ORANGE, lw=1.7, ls="-.", marker="^", ms=4.4, zorder=4, label="Fixed-K AUC")
    ax.annotate("No History:\n0.6617 (+0.0097)", xy=(0, c_auc[0]), xytext=(4.0, 0.6685), fontsize=7.0, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.8))
    ax.annotate("K=1 dip\n(0.6366)", xy=(1, c_auc[1]), xytext=(5.5, 0.6290), fontsize=7.0, color=INK,
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.75))
    ax.annotate("Fixed-50: 0.6561\n(+0.0041 vs. Full)", xy=(50, c_auc[ks.index(50)]), xytext=(115, 0.6380), fontsize=7.0,
                color=ORANGE, fontweight="bold", arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.8))
    ax.set_title("(b) Strict Chronological Cohort (891dc1c; 71.8% History OOV)", fontsize=8.8, fontweight="bold", color=INK, pad=6)
    ax.set_ylabel("Test AUC (higher is better)", fontsize=8.0, color=INK)
    ax.set_ylim(0.620, 0.677)
    ax.legend(loc="lower right", fontsize=6.8, frameon=True, facecolor="white", edgecolor=BORDER)

    # Bottom-Left: Retrospective Log Loss + Effective Read Tokens
    ax = axes[1, 0]
    fmt_symlog(ax)
    l1 = ax.plot(k_arr, r_bce, color=NAVY, lw=1.6, marker="o", ms=3.8, zorder=4, label="Log Loss (left, lower better)")
    ax.set_ylabel("Test Log Loss (nats)", fontsize=8.0, color=NAVY)
    ax.tick_params(axis="y", labelcolor=NAVY, labelsize=7.4)
    ax.set_ylim(0.2665, 0.2830)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(k_arr, r_tok, color=TEAL, lw=1.3, ls=":", marker="d", ms=3.4, mfc="white", zorder=3, label="Mean read tokens (right)")
    ax2.set_ylabel("Mean read tokens", fontsize=7.8, color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL, labelsize=7.4)
    ax2.set_ylim(-25, 660)
    ax.set_xlabel("Nominal budget $K$ (symlog scale, linthresh = 1; retains $K=0$)", fontsize=7.8, color=INK)
    ax.set_title("(c) Retrospective Log Loss & Effective Read Tokens", fontsize=8.4, fontweight="bold", color=INK, pad=5)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", fontsize=6.6, frameon=True, facecolor="white", edgecolor=BORDER)

    # Bottom-Right: Chronological Log Loss + Effective Read Tokens
    ax = axes[1, 1]
    fmt_symlog(ax)
    l1 = ax.plot(k_arr, c_bce, color=NAVY, lw=1.6, marker="o", ms=3.8, zorder=4, label="Log Loss (left, lower better)")
    ax.set_ylabel("Test Log Loss (nats)", fontsize=8.0, color=NAVY)
    ax.tick_params(axis="y", labelcolor=NAVY, labelsize=7.4)
    ax.set_ylim(0.2948, 0.3040)
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    l2 = ax2.plot(k_arr, c_tok, color=TEAL, lw=1.3, ls=":", marker="d", ms=3.4, mfc="white", zorder=3, label="Mean read tokens (right)")
    ax2.set_ylabel("Mean read tokens", fontsize=7.8, color=TEAL)
    ax2.tick_params(axis="y", labelcolor=TEAL, labelsize=7.4)
    ax2.set_ylim(-25, 690)
    ax.annotate("Lowest Fixed-K BCE\nat Full (0.2957)", xy=(2048, c_bce[-1]), xytext=(85, 0.3002), fontsize=6.9,
                color=NAVY, fontweight="bold", arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.set_xlabel("Nominal budget $K$ (symlog scale, linthresh = 1; retains $K=0$)", fontsize=7.8, color=INK)
    ax.set_title("(d) Chronological Log Loss & Effective Read Tokens", fontsize=8.4, fontweight="bold", color=INK, pad=5)
    lines = l1 + l2
    ax.legend(lines, [l.get_label() for l in lines], loc="upper center", bbox_to_anchor=(0.48, 0.99), fontsize=6.6, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout(w_pad=1.6, h_pad=1.2)
    save_fig(fig, "fig_qr_01_fixed_k_sensitivity")


def _classify_family(policy: str, fam: str) -> str:
    if policy == "recent_2048":
        return "Full"
    if fam.startswith("Global"):
        return "GHP"
    if fam in ("Fixed recent-K", "No history"):
        return "Fixed"
    if fam == "Historical adaptive":
        return "Lazy"
    if "extra_trees" in policy or fam.startswith("M5") or fam.startswith("M6"):
        return "Learned"
    if fam == "Context-free matched mixture":
        return "MatchedCF"
    return "Other"


def make_fig_qr_02_frontiers(repo: Path, canon: str) -> None:
    """FIG-QR-02: Algorithmic quality–resource frontiers across all 125 compatible retrospective configs."""
    up = read_csv_git(repo, canon, f"{SE_DIR}/policy_comparison/unified_policies.csv")
    ext = read_csv_git(repo, canon, f"{SE_DIR}/frontier/algorithmic_extended_pareto.csv")

    styles = {
        "GHP": dict(color=NAVY, marker="o", s=34, ec=INK, lw=0.6, zorder=5, label="Published GHP"),
        "Fixed": dict(color=TEAL, marker="s", s=30, ec=INK, lw=0.5, zorder=4, label="Fixed-K / No History"),
        "Full": dict(color=CHARCOAL, marker="D", s=44, ec=INK, lw=0.7, zorder=6, label="Full History"),
        "Learned": dict(color=ORANGE, marker="^", s=26, alpha=0.78, ec="none", zorder=3, label="Learned Adaptive (M5/M6)"),
        "Lazy": dict(color=PURPLE, marker="v", s=42, ec=INK, lw=0.6, zorder=5, label="Lazy Adaptive"),
        "MatchedCF": dict(color="#4B5563", marker="P", s=28, alpha=0.82, ec="none", zorder=3, label="Matched Context-Free"),
        "Other": dict(color=OLIVE, marker="o", s=28, fc="white", ec=OLIVE, lw=0.95, zorder=3, label="Random / Semantic / Compr."),
    }

    # Precompute fixed-only frontier for each pair directly from fixed + recent_0 + recent_2048
    fixed_rows = [r for r in up if r["family"] in ("Fixed recent-K", "No history", "Full history")]

    def compute_fixed_frontier(res_col: str, qual_col: str, minimize_q: bool):
        pts = sorted((float(r[res_col]), float(r[qual_col])) for r in fixed_rows)
        out = []
        best = float("inf") if minimize_q else float("-inf")
        for x, y in pts:
            if (minimize_q and y < best - 1e-12) or (not minimize_q and y > best + 1e-12):
                out.append((x, y))
                best = y
        return np.array([p[0] for p in out]), np.array([p[1] for p in out])

    panels = [
        ("read_tokens", "auc", False, "(a) AUC vs. Mean Read Tokens", "Mean read tokens (symlog)", "Test AUC (higher better)", (0.692, 0.7115), 1.0, [0, 5, 20, 50, 100, 500]),
        ("logical_bytes", "auc", False, "(b) AUC vs. Mean Logical Payload", "Mean logical bytes (symlog)", "Test AUC (higher better)", (0.692, 0.7115), 50.0, [0, 100, 500, 1500, 9000]),
        ("logical_bytes", "logloss", True, "(c) Log Loss vs. Mean Logical Payload", "Mean logical bytes (symlog)", "Test Log Loss (lower better)", (0.2666, 0.2730), 50.0, [0, 100, 500, 1500, 9000]),
    ]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.55))
    by_id = {r["policy"]: r for r in up}

    for ax, (rc, qc, min_q, title, xlabel, ylabel, ylim, linth, xticks) in zip(axes, panels):
        # Plot all 125 compatible configs grouped by family (skip K=1 outlier below ylim for readability, annotate if needed)
        grouped: dict[str, tuple[list[float], list[float]]] = {k: ([], []) for k in styles}
        for r in up:
            cat = _classify_family(r["policy"], r["family"])
            x, y = float(r[rc]), float(r[qc])
            if ylim[0] <= y <= ylim[1]:
                grouped[cat][0].append(x)
                grouped[cat][1].append(y)
        for cat, st in styles.items():
            xs, ys = grouped[cat]
            if xs:
                ax.scatter(xs, ys, **st)

        # Fixed-only frontier
        fx, fy = compute_fixed_frontier(rc, qc, min_q)
        ax.plot(fx, fy, color=TEAL, lw=1.3, ls="--", zorder=3, label="Fixed-only frontier")

        # Extended all-family empirical frontier from algorithmic_extended_pareto.csv
        nd = [
            (float(r["resource"]), float(r["quality"]))
            for r in ext
            if r["resource_metric"] == rc and r["quality_metric"] == qc and r["non_dominated"] == "True"
        ]
        nd_uniq = sorted(set(nd))
        ex = np.array([p[0] for p in nd_uniq])
        ey = np.array([p[1] for p in nd_uniq])
        ax.plot(ex, ey, color=INK, lw=1.45, ls="-", zorder=4, label="Extended all-family frontier")

        ax.set_xscale("symlog", linthresh=linth, linscale=0.55)
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t) for t in xticks], fontsize=7.0)
        ax.set_ylim(*ylim)
        ax.set_title(title, fontsize=8.6, fontweight="bold", color=INK, pad=6)
        ax.set_xlabel(xlabel, fontsize=7.7, color=INK)
        ax.set_ylabel(ylabel, fontsize=7.7, color=INK)
        ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Clean targeted annotations per panel
    # Panel (a)
    ax = axes[0]
    ax.annotate("Semantic-100", xy=(float(by_id["semantic_100"]["read_tokens"]), float(by_id["semantic_100"]["auc"])),
                xytext=(120, 0.7102), fontsize=6.6, color=OLIVE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=OLIVE, lw=0.7))
    ax.annotate("Random-50", xy=(48.84, float(by_id["m4_random50"]["auc"])),
                xytext=(5.2, 0.7096), fontsize=6.6, color=OLIVE,
                arrowprops=dict(arrowstyle="->", color=OLIVE, lw=0.7))
    ax.annotate("GHP B30", xy=(29.93, float(by_id["global_budget_30"]["auc"])),
                xytext=(50, 0.6990), fontsize=6.7, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.annotate("Lazy", xy=(15.90, float(by_id["m4_adaptive"]["auc"])),
                xytext=(1.8, 0.7062), fontsize=6.6, color=PURPLE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.7))
    ax.annotate("Full", xy=(562.83, float(by_id["recent_2048"]["auc"])),
                xytext=(240, 0.7042), fontsize=6.7, color=CHARCOAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.7))

    # Panel (b)
    ax = axes[1]
    ax.annotate("GHP B30\n(479 B)", xy=(478.8, float(by_id["global_budget_30"]["auc"])),
                xytext=(240, 0.6962), fontsize=6.6, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.annotate("Learned q0.9\ncap50 (1,295 B)", xy=(1294.8, float(by_id["m6_m5_extra_trees__q0.9_cap50"]["auc"])),
                xytext=(1650, 0.6962), fontsize=6.5, color=ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.75))
    ax.annotate("Fixed-50\n(781 B)", xy=(781.4, float(by_id["recent_50"]["auc"])),
                xytext=(18, 0.7086), fontsize=6.6, color=TEAL, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=TEAL, lw=0.7))
    ax.annotate("Semantic-100 (2,381 B)", xy=(2380.7, float(by_id["semantic_100"]["auc"])),
                xytext=(120, 0.7104), fontsize=6.5, color=OLIVE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=OLIVE, lw=0.7))

    # Panel (c)
    ax = axes[2]
    ax.scatter([1294.8], [float(by_id["m6_m5_extra_trees__q0.9_cap50"]["logloss"])],
               marker="^", s=44, facecolor=ORANGE, edgecolor=INK, lw=0.7, zorder=6)
    ax.annotate("GHP B20 &\nB30 on frontier", xy=(478.8, float(by_id["global_budget_30"]["logloss"])),
                xytext=(12, 0.2683), fontsize=6.6, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.annotate("Semantic-50", xy=(1648.1, float(by_id["m4_semantic50"]["logloss"])),
                xytext=(2600, 0.2693), fontsize=6.6, color=OLIVE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=OLIVE, lw=0.7))
    ax.annotate("Learned q0.9\ncap50", xy=(1294.8, float(by_id["m6_m5_extra_trees__q0.9_cap50"]["logloss"])),
                xytext=(2300, 0.2712), fontsize=6.5, color=ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.75))

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.5, -0.10),
        fontsize=7.0,
        frameon=True,
        facecolor="white",
        edgecolor=BORDER,
        columnspacing=1.0,
        handletextpad=0.4,
    )
    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig_qr_02_algorithmic_frontiers")


def make_fig_qr_03_preferences_budgets(repo: Path, canon: str, chron: str) -> None:
    """FIG-QR-03: Preference weight alpha -> nominal K and target average budget -> realized test tokens."""
    up = {r["policy"]: r for r in read_csv_git(repo, canon, f"{SE_DIR}/policy_comparison/unified_policies.csv")}
    ch = {r["policy"]: r for r in read_csv_git(repo, chron, "reports/experiments/chronological_validation_v1/policy_results.csv")}
    cp_canon = json.loads(git_read(repo, canon, "reports/global_release_v1/compiled_plans.json"))
    cp_chron = json.loads(git_read(repo, chron, "reports/experiments/chronological_validation_v1/compiled_plans.json"))

    canon_alphas = [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99, 1.0]
    canon_qkeys = ["q0", "q0.25", "q0.5", "q0.75", "q0.9", "q0.95", "q0.99", "q1"]
    plans_c = cp_canon.get("plans", cp_canon)
    canon_ks = [int(plans_c[k]["k_a"]) for k in canon_qkeys]

    chron_alphas = [0.0, 0.5, 0.9, 0.95, 0.99, 1.0]
    chron_qkeys = ["global_q0", "global_q0.5", "global_q0.9", "global_q0.95", "global_q0.99", "global_q1"]
    chron_ks = [int(cp_chron[k]["k_a"]) for k in chron_qkeys]

    canon_targets = [5, 10, 20, 30, 50, 100]
    canon_real = [float(up[f"global_budget_{b}"]["read_tokens"]) for b in canon_targets]

    chron_targets = [10, 20, 30, 50, 100]
    chron_real = [float(ch[f"global_budget_{b}"]["mean_read_tokens"]) for b in chron_targets]

    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.25))

    # Panel (a): Quality weight alpha -> selected nominal K (discrete evaluated points only)
    ax = axes[0]
    ax.scatter(canon_alphas, canon_ks, color=NAVY, marker="o", s=46, ec=INK, lw=0.6, zorder=4, label="Retrospective (8561ac6; 8 tested $\\alpha$)")
    ax.scatter(chron_alphas, chron_ks, color="white", marker="^", s=54, ec=ORANGE, lw=1.4, zorder=5, label="Chronological (891dc1c; 6 tested $\\alpha$)")
    ax.set_yscale("symlog", linthresh=5.0, linscale=0.6)
    ax.set_yticks([0, 50, 100, 2048])
    ax.set_yticklabels(["0", "50", "100", "2048"], fontsize=7.6)
    ax.set_xlim(-0.05, 1.06)
    ax.set_ylim(-2.5, 4200)
    ax.annotate("Both cohorts:\n$K=50$ at $\\alpha=0.90$,\n$K=100$ at $\\alpha=0.95$", xy=(0.90, 50), xytext=(0.14, 105),
                fontsize=6.9, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.annotate("At $\\alpha=0.99$:\nRetro $K=100$,\nChrono $K=2048$", xy=(0.99, 2048), xytext=(0.14, 900),
                fontsize=6.9, color=ORANGE, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=ORANGE, lw=0.75))
    ax.set_title("(a) Evaluated Quality Weights vs. Compiled Nominal $K$", fontsize=8.6, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Quality preference weight $\\alpha$ (evaluated discrete points)", fontsize=7.8, color=INK)
    ax.set_ylabel("Compiled nominal budget $K$ (symlog)", fontsize=7.8, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="center left", bbox_to_anchor=(0.01, 0.25), fontsize=6.7, frameon=True, facecolor="white", edgecolor=BORDER)

    # Panel (b): Expected target tokens vs. Realized mean test read tokens
    ax = axes[1]
    diag = np.linspace(0, 108, 100)
    ax.plot(diag, diag, color=CHARCOAL, lw=1.1, ls="--", zorder=2, label="Exact realization ($y = x$)")
    ax.scatter(canon_targets, canon_real, color=NAVY, marker="o", s=46, ec=INK, lw=0.6, zorder=4, label="Retrospective (targets 5–100)")
    ax.scatter(chron_targets, chron_real, color="white", marker="^", s=50, ec=ORANGE, lw=1.35, zorder=5, label="Chronological (targets 10–100)")
    ax.annotate("B30: 29.93 (Retro)\n30.08 (Chrono)", xy=(30, 30.0), xytext=(44, 15), fontsize=6.9, color=NAVY, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.75))
    ax.annotate("B50: 49.84 / 50.11", xy=(50, 50.0), xytext=(56, 36), fontsize=6.8, color=CHARCOAL,
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.7))
    ax.annotate("B100: 97.91 / 99.21", xy=(100, 98.5), xytext=(64, 58), fontsize=6.8, color=CHARCOAL,
                arrowprops=dict(arrowstyle="->", color=CHARCOAL, lw=0.7))
    ax.set_xlim(0, 108)
    ax.set_ylim(0, 108)
    ax.set_title("(b) Expected Budget Target vs. Realized Test Tokens", fontsize=8.6, fontweight="bold", color=INK, pad=6)
    ax.set_xlabel("Validation-calibrated target $\\bar{B}$ (tokens/request)", fontsize=7.8, color=INK)
    ax.set_ylabel("Realized test mean read tokens", fontsize=7.8, color=INK)
    ax.grid(True, linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", fontsize=6.8, frameon=True, facecolor="white", edgecolor=BORDER)

    fig.tight_layout(w_pad=1.6)
    save_fig(fig, "fig_qr_03_preference_budget")


def make_fig_qr_04_cross_dataset_forest(repo: Path, canon: str) -> None:
    """FIG-QR-04: Forest plot of paired Learned (q0.9) minus GHP (q0.9) AUC differences across external datasets."""
    fg = json.loads(git_read(repo, canon, f"{SE_DIR}/scalability/framework_generalization.json"))
    labels = []
    deltas = []
    los = []
    his = []
    notes = []
    for d in fg["datasets"]:
        name = d["dataset"]
        short = (
            "KuaiRec 2.0\n(repeat-watch)"
            if "KuaiRec" in name
            else ("VK-LSVD\n(watch >= 10 s)" if "VK-LSVD" in name else "WeChat D2Co\n(watch ratio >= 0.8)")
        )
        comp = d["comparisons"]["extra_trees_q90_vs_global"]
        da = float(comp["delta_auc"])
        lo, hi = float(comp["user_cluster_ci95"][0]), float(comp["user_cluster_ci95"][1])
        b_et = float(d["quality"]["extra_trees_q0.9"]["mean_bytes"])
        b_ghp = float(d["quality"]["global_q0.9"]["mean_bytes"])
        labels.append(short)
        deltas.append(da)
        los.append(da - lo)
        his.append(hi - da)
        notes.append(f"{da:+.4f} [{lo:+.4f}, {hi:+.4f}]  ({b_et/b_ghp:.2f}x bytes)")

    y = np.arange(len(labels))[::-1]
    fig, ax = plt.subplots(figsize=(8.2, 2.35))
    ax.axvline(0.0, color=CHARCOAL, lw=1.1, ls="--", zorder=2)

    for yi, da, el, eh, note in zip(y, deltas, los, his, notes):
        col = ORANGE if da > 0 and (da - el) > 0 else (NAVY if da < 0 else CHARCOAL)
        mk = "^" if da > 0 else "o"
        ax.errorbar(
            da,
            yi,
            xerr=[[el], [eh]],
            fmt=mk,
            color=col,
            ecolor=col,
            elinewidth=1.5,
            capsize=3.5,
            ms=6.5,
            zorder=4,
        )
        ax.text(0.0235, yi, note, ha="left", va="center", fontsize=7.4, color=INK)

    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=7.8, color=INK)
    ax.set_xlim(-0.011, 0.052)
    ax.set_xticks([-0.01, 0.0, 0.01, 0.02])
    ax.set_xticklabels(["-0.010", "0.000", "+0.010", "+0.020"], fontsize=7.4)
    ax.set_ylim(-0.55, 2.55)
    ax.set_xlabel("Paired $\\Delta$AUC (Learned Adaptive q0.9 minus GHP q0.9; 95% user-cluster CI)", fontsize=7.9, color=INK)
    ax.set_title("Cross-Dataset Paired Comparison (Dataset-Specific Refits; Positive Favors Learned Adaptive)", fontsize=8.5, fontweight="bold", color=INK, pad=6)
    ax.text(-0.0098, 2.38, "<- Favors GHP", ha="left", va="top", fontsize=6.9, color=NAVY, style="italic")
    ax.text(0.0012, 2.38, "Favors Learned ->", ha="left", va="top", fontsize=6.9, color=ORANGE, style="italic")
    ax.grid(True, axis="x", linestyle=":", linewidth=0.55, color=BORDER, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.tight_layout()
    save_fig(fig, "fig_qr_04_cross_dataset_forest")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--repo", type=Path, default=DEFAULT_REPO)
    ap.add_argument("--canon-rev", default=DEFAULT_CANON)
    ap.add_argument("--chrono-rev", default=DEFAULT_CHRON)
    args = ap.parse_args()

    make_fig_qr_01_fixed_k(args.repo, args.canon_rev, args.chrono_rev)
    make_fig_qr_02_frontiers(args.repo, args.canon_rev)
    make_fig_qr_03_preferences_budgets(args.repo, args.canon_rev, args.chrono_rev)
    make_fig_qr_04_cross_dataset_forest(args.repo, args.canon_rev)


if __name__ == "__main__":
    main()
