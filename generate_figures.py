"""
Publication-ready static figures for the paper, built from the already-saved
conformal prediction outputs (intervals_test_*.csv, predictions_test*.csv).
No retraining -- purely a reporting step over existing results.

Run: python3 generate_figures.py
Outputs (figures/ directory, 300 dpi PNG):
  fig_risk_coverage.png   - the main result: misclassification rate vs. %
                            of most-uncertain items filtered, color-only vs
                            multi-modal, one panel per backend
  fig_coverage_validation.png - per-target empirical coverage vs. 95% target,
                            multi-modal, both backends
  fig_error_correlation.png - LightGBM error vs. TabPFN error for the
                            "hard cluster" targets (classic/normal/demure/
                            calm/simple) -- the evidence that both backends
                            fail on the same items (genuine ambiguity, not
                            a model-capacity gap)
"""
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).parent
FIG_DIR = BASE_DIR / "figures"
FIG_DIR.mkdir(exist_ok=True)

TARGETS = [
    "classic", "simple", "elegant", "demure", "calm", "dark",
    "hard", "premium", "life", "normal", "mannish",
]
HARD_CLUSTER = ["classic", "normal", "demure", "calm", "simple"]
MISCLASS_TOLERANCE = 2.0
FILTER_STEPS = np.array([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9])

# validated categorical palette (dataviz skill reference), light-mode steps
C_TRUE = "#0b0b0b"
C_MM = "#2a78d6"     # blue -- multi-modal
C_COLOR = "#eb6834"  # orange -- color-only
C_LGB = "#2a78d6"
C_TAB = "#eb6834"
GRID = "#e1e0d9"
INK2 = "#52514e"
INK_MUTED = "#898781"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.size": 10.5,
    "axes.edgecolor": "#c3c2b7",
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.7,
    "axes.axisbelow": True,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
    "savefig.facecolor": "white",
})


def category_of(f):
    return re.sub(r" \(\d+\)$", "", f)


def compute_risk_coverage(intervals_df, point_df, feat_label):
    widths = np.mean([intervals_df[f"{feat_label}_{t}_hi"] - intervals_df[f"{feat_label}_{t}_lo"]
                       for t in TARGETS], axis=0)
    misclass = np.zeros(len(widths), dtype=bool)
    for t in TARGETS:
        err = np.abs(point_df[f"{feat_label}_{t}_true"] - point_df[f"{feat_label}_{t}_pred"]).to_numpy()
        misclass |= err > MISCLASS_TOLERANCE
    order = np.argsort(-widths)
    n = len(widths)
    rates = []
    for frac in FILTER_STEPS:
        kept = order[int(n * frac):]
        rates.append(misclass[kept].mean())
    return np.array(rates)


def fig1_risk_coverage():
    fig, axes = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
    for ax, backend, intervals_path, point_path in [
        (axes[0], "LightGBM", "intervals_test_lightgbm.csv", "predictions_test.csv"),
        (axes[1], "TabPFN", "intervals_test_tabpfn.csv", "predictions_test_tabpfn.csv"),
    ]:
        intervals_df = pd.read_csv(BASE_DIR / intervals_path)
        point_df = pd.read_csv(BASE_DIR / point_path)

        color_rates = compute_risk_coverage(intervals_df, point_df, "color")
        mm_rates = compute_risk_coverage(intervals_df, point_df, "mm")

        ax.plot(FILTER_STEPS * 100, color_rates * 100, "-o", color=C_COLOR,
                linewidth=2, markersize=5, label="Color-only")
        ax.plot(FILTER_STEPS * 100, mm_rates * 100, "-o", color=C_MM,
                linewidth=2, markersize=5, label="Multi-modal")

        ax.set_title(backend, fontsize=11, fontweight="600", loc="left")
        ax.set_xlabel("% of most-uncertain items filtered out")
        ax.spines[["top", "right"]].set_visible(False)
        ax.set_ylim(0, 100)

    axes[0].set_ylabel("Misclassification rate (%)")
    axes[0].legend(frameon=False, loc="lower left", fontsize=9.5)
    fig.suptitle("Risk-coverage trade-off: uncertainty-based filtering reduces error,\n"
                 "but only when paired with multi-modal features", fontsize=12, y=1.04)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_risk_coverage.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_risk_coverage.png")


def fig2_coverage_validation():
    fig, ax = plt.subplots(figsize=(7.5, 5))
    y_pos = np.arange(len(TARGETS))

    for offset, backend, intervals_path, point_path, color, marker in [
        (0.12, "LightGBM", "intervals_test_lightgbm.csv", "predictions_test.csv", C_LGB, "o"),
        (-0.12, "TabPFN", "intervals_test_tabpfn.csv", "predictions_test_tabpfn.csv", C_TAB, "D"),
    ]:
        intervals_df = pd.read_csv(BASE_DIR / intervals_path)
        coverages = []
        for t in TARGETS:
            lo, hi, true = intervals_df[f"mm_{t}_lo"], intervals_df[f"mm_{t}_hi"], intervals_df[f"mm_{t}_true"]
            cov = ((true >= lo) & (true <= hi)).mean()
            coverages.append(cov * 100)
        ax.scatter(coverages, y_pos + offset, color=color, marker=marker, s=55,
                   label=backend, zorder=3, edgecolor="white", linewidth=0.6)

    ax.axvline(95, color=INK_MUTED, linewidth=1.2, linestyle="--", zorder=1)
    ax.text(95, len(TARGETS) - 0.3, " 95% target", color=INK_MUTED, fontsize=9, va="bottom")

    ax.set_yticks(y_pos)
    ax.set_yticklabels(TARGETS)
    ax.invert_yaxis()
    ax.set_xlabel("Empirical coverage on held-out test set (%)")
    ax.set_title("Coverage validation, multi-modal model", fontsize=12, fontweight="600", loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower right", fontsize=9.5)
    ax.set_xlim(85, 102)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_coverage_validation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_coverage_validation.png")


def fig3_error_correlation():
    lgb = pd.read_csv(BASE_DIR / "predictions_test.csv")
    tab = pd.read_csv(BASE_DIR / "predictions_test_tabpfn.csv")

    fig, axes = plt.subplots(1, len(HARD_CLUSTER), figsize=(15, 3.2), sharex=True, sharey=True)
    for ax, t in zip(axes, HARD_CLUSTER):
        lgb_err = lgb[f"mm_{t}_true"] - lgb[f"mm_{t}_pred"]
        tab_err = tab[f"mm_{t}_true"] - tab[f"mm_{t}_pred"]
        r = np.corrcoef(lgb_err, tab_err)[0, 1]

        ax.scatter(lgb_err, tab_err, s=12, alpha=0.45, color=C_MM, edgecolor="none")
        # +/-5.5 covers ~99% of points (error std is only ~1.8-2.0); a fixed
        # +/-8 range left the real diagonal trend compressed into a small
        # central blob -- this range is chosen from the actual data spread
        lims = [-5.5, 5.5]
        ax.plot(lims, lims, color=INK_MUTED, linewidth=1, linestyle="--", zorder=1)
        ax.set_xlim(lims); ax.set_ylim(lims)
        ax.axhline(0, color=GRID, linewidth=0.8, zorder=0)
        ax.axvline(0, color=GRID, linewidth=0.8, zorder=0)
        ax.set_title(f"{t}\nr={r:.2f}", fontsize=10.5)
        ax.set_xlabel("LightGBM error")
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("TabPFN error")
    fig.suptitle("Both backends fail on the same items in the hardest target cluster\n"
                 "(high error correlation → genuine label ambiguity, not a model gap)",
                 fontsize=12, y=1.08)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "fig_error_correlation.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print("saved fig_error_correlation.png")


if __name__ == "__main__":
    fig1_risk_coverage()
    fig2_coverage_validation()
    fig3_error_correlation()
    print(f"\nAll figures saved to {FIG_DIR}/")
