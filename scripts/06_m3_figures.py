"""Figures for M3, drawn from the committed result tables only.

    python scripts/06_m3_figures.py

Same rule as M1 and M2: if a figure cannot be drawn from the numbers that were saved, the
numbers that were saved are not the ones being claimed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "m3"
FIGURES = RESULTS / "figures"

COLOURS = {
    "gru_d": "#1f4e79",
    "gru": "#7fa8c9",
    "hist_gb": "#b35806",
    "logreg_locf": "#e08214",
}


def fig_learning_curves() -> None:
    frame = pd.read_csv(RESULTS / "training_log.csv")
    hospitals = sorted(frame["hospital"].unique())
    fig, axes = plt.subplots(1, len(hospitals), figsize=(5.5 * len(hospitals), 4.2), squeeze=False)
    for ax, hospital in zip(axes[0], hospitals):
        block = frame[frame["hospital"] == hospital]
        for model, part in block.groupby("model"):
            ax.plot(part["epoch"], part["val_auprc"], marker="o", ms=4,
                    color=COLOURS.get(model, "#555555"), label=model)
        ax.set_title(f"hospital {hospital}")
        ax.set_xlabel("epoch")
        ax.set_ylabel("validation AUPRC")
        ax.legend()
    fig.suptitle("Validation AUPRC by epoch; the kept model is the best epoch, not the last")
    fig.tight_layout()
    fig.savefig(FIGURES / "learning_curves.png", dpi=130)
    plt.close(fig)


def fig_lift_by_model() -> None:
    frame = pd.read_csv(RESULTS / "metrics.csv")
    hospitals = sorted(frame["hospital"].unique())
    models = [m for m in ("logreg_locf", "hist_gb", "gru", "gru_d") if m in set(frame["model"])]
    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    width = 0.8 / len(models)
    for i, model in enumerate(models):
        values = [
            float(frame[(frame.hospital == h) & (frame.model == model)]["auprc_lift"].iloc[0])
            for h in hospitals
        ]
        ax.bar([x + i * width for x in range(len(hospitals))], values, width=width,
               color=COLOURS.get(model, "#555555"), label=model)
    ax.axhline(1.0, color="black", lw=1, ls="--")
    ax.set_xticks([x + 0.4 - width / 2 for x in range(len(hospitals))])
    ax.set_xticklabels([f"hospital {h}" for h in hospitals])
    ax.set_ylabel("AUPRC lift over the hourly positive rate")
    ax.set_title("Lift, not raw AUPRC: the two systems have different prevalence")
    ax.legend(ncol=2)
    fig.tight_layout()
    fig.savefig(FIGURES / "lift_by_model.png", dpi=130)
    plt.close(fig)


def fig_paired_differences() -> None:
    frame = pd.read_csv(RESULTS / "model_differences.csv")
    frame = frame.sort_values(["hospital", "a", "b"]).reset_index(drop=True)
    labels = [f"{r.a} - {r.b}  ({r.hospital})" for r in frame.itertuples()]
    y = range(len(frame))
    fig, ax = plt.subplots(figsize=(7.5, 0.5 * len(frame) + 2.0))
    ax.hlines(list(y), frame["lo"], frame["hi"], color="#1f4e79", lw=2)
    ax.plot(frame["point"], list(y), "o", color="#1f4e79")
    ax.axvline(0.0, color="black", lw=1, ls="--")
    ax.set_yticks(list(y))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()
    ax.set_xlabel("difference in test AUPRC (paired, patient-clustered bootstrap)")
    ax.set_title("Each contrast on identical test rows")
    fig.tight_layout()
    fig.savefig(FIGURES / "paired_differences.png", dpi=130)
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_learning_curves()
    fig_lift_by_model()
    fig_paired_differences()
    print(f"wrote 3 figures to {FIGURES.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
