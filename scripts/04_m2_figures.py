"""Figures for M2, drawn from the committed result tables only.

    python scripts/04_m2_figures.py

Reading the CSVs rather than recomputing is deliberate: if a figure cannot be drawn from the
numbers that were saved, the numbers that were saved are not the ones being claimed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "m2"
FIGURES = RESULTS / "figures"

MODEL_COLOURS = {"prevalence": "#9a9a9a", "logreg_locf": "#b35806", "hist_gb": "#1f4e79"}
MODEL_ORDER = ("prevalence", "logreg_locf", "hist_gb")


def fig_lift_by_model() -> None:
    """AUPRC as a multiple of the prevalence floor, which is what makes A and B comparable."""
    frame = pd.read_csv(RESULTS / "metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, feature_set in zip(axes, ("all", "shared")):
        block = frame[frame["feature_set"] == feature_set]
        width = 0.36
        for i, hospital in enumerate(sorted(block["hospital"].unique())):
            rows = block[block["hospital"] == hospital].set_index("model").loc[list(MODEL_ORDER)]
            x = np.arange(len(MODEL_ORDER)) + (i - 0.5) * width
            ax.bar(x, rows["auprc_lift"], width=width,
                   color=["#1f4e79" if i == 0 else "#7fa8c9"] * len(MODEL_ORDER),
                   label=f"hospital {hospital}")
            for xi, value in zip(x, rows["auprc_lift"]):
                ax.text(xi, value + 0.08, f"{value:.1f}", ha="center", fontsize=8)
        ax.axhline(1.0, color="#333333", lw=1, ls="--")
        ax.set_xticks(np.arange(len(MODEL_ORDER)))
        ax.set_xticklabels(MODEL_ORDER)
        ax.set_title(f"{feature_set} variables")
    axes[0].set_ylabel("AUPRC / prevalence floor")
    axes[0].legend(loc="upper left")
    fig.suptitle("Hour-level ranking, within hospital, held-out patients")
    fig.tight_layout()
    fig.savefig(FIGURES / "auprc_lift.png", dpi=130)
    plt.close(fig)


def fig_feature_set_difference() -> None:
    """The cost of dropping the unevenly recorded variables, with its bootstrap interval."""
    frame = pd.read_csv(RESULTS / "feature_set_differences.csv")
    frame = frame[frame["model"] != "prevalence"]
    fig, ax = plt.subplots(figsize=(7.2, 4.0))
    labels, means, los, his = [], [], [], []
    for _, row in frame.iterrows():
        labels.append(f"{row['model']}\nhospital {row['hospital']}")
        means.append(row["mean"])
        los.append(row["mean"] - row["lo"])
        his.append(row["hi"] - row["mean"])
    y = np.arange(len(labels))
    ax.errorbar(means, y, xerr=[los, his], fmt="o", color="#1f4e79", capsize=4)
    ax.axvline(0.0, color="#b35806", lw=1.2)
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("AUPRC, all variables minus comparably recorded variables")
    ax.set_title("What restricting to the shared variables costs\n(patient-clustered 95% interval)")
    fig.tight_layout()
    fig.savefig(FIGURES / "feature_set_difference.png", dpi=130)
    plt.close(fig)


def fig_selection_curves() -> None:
    """The validation curves the hyperparameters were chosen on."""
    frame = pd.read_csv(RESULTS / "selection.csv")
    gb = frame[frame["model"] == "hist_gb"]
    lr = frame[frame["model"] == "logreg_locf"]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2))
    for (hospital, feature_set), block in gb.groupby(["hospital", "feature_set"]):
        block = block.sort_values("value")
        axes[0].plot(block["value"], block["val_score"], label=f"{hospital}, {feature_set}")
        best = block.loc[block["val_score"].idxmax()]
        axes[0].scatter([best["value"]], [best["val_score"]], s=28, zorder=3)
    axes[0].set_xlabel("boosting iterations")
    axes[0].set_ylabel("validation AUPRC")
    axes[0].set_title("hist_gb: iterations chosen on held-out patients")
    axes[0].legend(fontsize=8)

    for (hospital, feature_set), block in lr.groupby(["hospital", "feature_set"]):
        block = block.sort_values("value")
        axes[1].plot(block["value"], block["val_score"], marker="o", label=f"{hospital}, {feature_set}")
    axes[1].set_xscale("log")
    axes[1].set_xlabel("regularisation strength alpha (log)")
    axes[1].set_ylabel("validation AUPRC")
    axes[1].set_title("logreg_locf: regularisation path")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "selection_curves.png", dpi=130)
    plt.close(fig)


def fig_variable_availability() -> None:
    """Every variable's recording rate in one system against the other, with the rule drawn on."""
    frame = pd.read_csv(RESULTS / "variable_availability.csv")
    floor = 1e-4
    fig, ax = plt.subplots(figsize=(6.6, 6.2))
    a = frame["hour_fraction_A"].clip(lower=floor)
    b = frame["hour_fraction_B"].clip(lower=floor)
    absent = (frame["hour_fraction_A"] == 0) | (frame["hour_fraction_B"] == 0)
    ax.scatter(a[~absent], b[~absent], s=30, color="#1f4e79", label="recorded in both")
    ax.scatter(a[absent], b[absent], s=46, color="#b35806", marker="X",
               label="absent from one system")
    lims = (floor, 1.2)
    ax.plot(lims, lims, color="#888888", lw=1, ls="--")
    for _, row in frame.iterrows():
        if row["ratio"] > 3 or row["min_hour_fraction"] < 0.01:
            ax.annotate(row["variable"],
                        (max(row["hour_fraction_A"], floor), max(row["hour_fraction_B"], floor)),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lims)
    ax.set_ylim(*lims)
    ax.set_xlabel("fraction of stay-hours observed, hospital A (log)")
    ax.set_ylabel("fraction of stay-hours observed, hospital B (log)")
    ax.set_title("Which variables the two systems record comparably\n(points on an axis are absent from that system)")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIGURES / "variable_availability.png", dpi=130)
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_lift_by_model()
    fig_feature_set_difference()
    fig_selection_curves()
    fig_variable_availability()
    print(f"wrote 4 figures to {FIGURES.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
