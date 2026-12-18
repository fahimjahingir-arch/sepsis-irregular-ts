"""Figures for M1, drawn from the committed result tables only.

    python scripts/02_m1_figures.py

Reading the CSVs rather than recomputing is deliberate: if a figure cannot be drawn from the
numbers that were saved, the numbers that were saved are not the ones being claimed.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RESULTS = REPO / "results" / "m1"
FIGURES = RESULTS / "figures"


def fig_observation_rates() -> None:
    frame = pd.read_csv(RESULTS / "observation_rates.csv").sort_values("hour_fraction")
    colours = {"vital": "#1f4e79", "lab": "#b35806"}
    fig, ax = plt.subplots(figsize=(7, 9))
    ax.barh(
        frame["variable"],
        frame["hour_fraction"],
        color=[colours[g] for g in frame["group"]],
    )
    ax.set_xscale("log")
    ax.set_xlabel("fraction of stay-hours with a value (log scale)")
    ax.set_title("What is actually measured, and how often")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in colours.values()]
    ax.legend(handles, list(colours), loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGURES / "observation_rates.png", dpi=130)
    plt.close(fig)


def fig_interval_vs_rate() -> None:
    frame = pd.read_csv(RESULTS / "observation_rates.csv")
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for group, colour in (("vital", "#1f4e79"), ("lab", "#b35806")):
        block = frame[frame["group"] == group]
        ax.scatter(block["hour_fraction"], block["median_interval_h"], c=colour, label=group, s=34)
    for _, row in frame.iterrows():
        if row["median_interval_h"] >= 20 or row["hour_fraction"] > 0.5:
            ax.annotate(row["variable"], (row["hour_fraction"], row["median_interval_h"]),
                        fontsize=7, xytext=(4, 3), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("fraction of stay-hours observed (log)")
    ax.set_ylabel("median hours between observations within a stay (log)")
    ax.set_title("Observation rate against sampling interval")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "interval_vs_rate.png", dpi=130)
    plt.close(fig)


def fig_hospital_difference() -> None:
    frame = pd.read_csv(RESULTS / "observation_rates_by_hospital.csv")
    frame = frame.sort_values("abs_difference", ascending=False).head(20)
    fig, ax = plt.subplots(figsize=(7, 7))
    y = range(len(frame))
    ax.barh(list(y), frame["hour_fraction_A"], height=0.4, label="hospital A", color="#1f4e79")
    ax.barh([v + 0.42 for v in y], frame["hour_fraction_B"], height=0.4, label="hospital B", color="#7fa8c9")
    ax.set_yticks([v + 0.21 for v in y])
    ax.set_yticklabels(frame["variable"])
    ax.invert_yaxis()
    ax.set_xlabel("fraction of stay-hours observed")
    ax.set_title("The 20 variables whose recording differs most between systems")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIGURES / "hospital_difference.png", dpi=130)
    plt.close(fig)


def fig_onset_and_truncation() -> None:
    stays = pd.read_csv(RESULTS / "stays.csv")
    truncation = pd.read_csv(RESULTS / "truncation_after_onset.csv")
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))

    positive = stays[stays["any_sepsis"] == 1]
    axes[0].hist(positive["onset_hour"].dropna(), bins=range(1, 102, 2), color="#1f4e79")
    axes[0].set_xlabel("first hour with SepsisLabel = 1 (ICULOS)")
    axes[0].set_ylabel("septic stays")
    axes[0].set_title("Where the label window starts")

    top = truncation.nlargest(40, "n_stays").sort_values("hours_after_onset")
    axes[1].bar(top["hours_after_onset"], top["n_stays"], color="#b35806")
    axes[1].set_xlabel("recorded hours after the label turns on")
    axes[1].set_ylabel("septic stays")
    axes[1].set_title("How long a septic stay keeps being recorded")

    fig.tight_layout()
    fig.savefig(FIGURES / "onset_and_truncation.png", dpi=130)
    plt.close(fig)


def main() -> int:
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig_observation_rates()
    fig_interval_vs_rate()
    fig_hospital_difference()
    fig_onset_and_truncation()
    print(f"wrote 4 figures to {FIGURES.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
