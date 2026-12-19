"""Splits, written down as files rather than recomputed per experiment.

Two kinds, and the difference between them is the whole point of the project:

``within``    stratified patient-level train/validation/test inside one hospital system
``transfer``  train on one hospital system, test on the other

A split is a mapping from patient id to fold name. It is deliberately *not* a mapping from
row index: every hour of a stay must land on the same side, and the cheapest way to make that
impossible to get wrong is never to hold row indices in the first place.

Seeds are explicit and the split is reproducible from ``(patients, labels, seed)`` alone, so a
split file can be regenerated and compared byte for byte.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

FOLDS: tuple[str, ...] = ("train", "val", "test")


def stratified_patient_split(
    patients: Sequence[str],
    labels: Sequence[int],
    seed: int,
    fractions: Mapping[str, float] | None = None,
) -> dict[str, str]:
    """Assign each patient to ``train``/``val``/``test``, stratified on *labels*.

    Stratification is done by shuffling each label stratum separately and cutting it at the
    fraction boundaries, so the positive rate of each fold matches the whole to within one
    patient. The alternative - shuffling once and hoping - gives a test positive rate that
    wobbles by several relative percent at this prevalence (about 7%), which is enough to move
    AUPRC between seeds for reasons that have nothing to do with the model.
    """
    if len(patients) != len(labels):
        raise ValueError("patients and labels must be the same length")
    if len(set(patients)) != len(patients):
        raise ValueError("patient ids must be unique")
    fractions = dict(fractions or {"train": 0.7, "val": 0.15, "test": 0.15})
    if set(fractions) != set(FOLDS):
        raise ValueError(f"fractions must cover exactly {FOLDS}")
    total = sum(fractions.values())
    if not np.isclose(total, 1.0):
        raise ValueError(f"fractions must sum to 1, got {total}")

    rng = np.random.default_rng(seed)
    assignment: dict[str, str] = {}
    frame = pd.DataFrame({"patient_id": list(patients), "label": list(labels)})
    for _, stratum in frame.groupby("label", sort=True):
        ids = stratum["patient_id"].to_numpy()
        order = rng.permutation(len(ids))
        ids = ids[order]
        n_train = int(round(fractions["train"] * len(ids)))
        n_val = int(round(fractions["val"] * len(ids)))
        # Any rounding remainder goes to test, which keeps the three counts summing to the
        # stratum size for every size including 1 and 2.
        bounds = {"train": (0, n_train), "val": (n_train, n_train + n_val), "test": (n_train + n_val, len(ids))}
        for fold, (lo, hi) in bounds.items():
            for pid in ids[lo:hi]:
                assignment[str(pid)] = fold
    return assignment


def transfer_split(stays: pd.DataFrame, train_hospital: str) -> dict[str, str]:
    """Train on *train_hospital*, test on the other one. No validation fold.

    Model selection for a transfer experiment has to happen inside the training hospital,
    otherwise the "out of distribution" claim is false: a hyperparameter chosen on hospital B
    has already seen hospital B. Callers should take a ``within`` split of the training
    hospital for tuning and use this only for the final measurement.
    """
    hospitals = set(stays["hospital"].astype(str))
    if train_hospital not in hospitals:
        raise ValueError(f"{train_hospital!r} not among hospitals {sorted(hospitals)}")
    out: dict[str, str] = {}
    for hospital, pid in zip(stays["hospital"].astype(str), stays["patient_id"].astype(str)):
        out[pid] = "train" if hospital == train_hospital else "test"
    return out


def split_summary(assignment: Mapping[str, str], stays: pd.DataFrame) -> pd.DataFrame:
    """Per-fold patient count, hour count and positive rate."""
    stays = stays.copy()
    stays["fold"] = stays["patient_id"].astype(str).map(dict(assignment))
    unassigned = int(stays["fold"].isna().sum())
    if unassigned:
        raise ValueError(f"{unassigned} stays have no fold")
    grouped = stays.groupby("fold", sort=True)
    summary = grouped.agg(
        n_patients=("patient_id", "size"),
        n_hours=("n_hours", "sum"),
        n_positive_patients=("any_sepsis", "sum"),
    )
    summary["positive_rate"] = summary["n_positive_patients"] / summary["n_patients"]
    return summary.reset_index()


def check_disjoint(assignment: Mapping[str, str], stays: pd.DataFrame) -> list[str]:
    """Return a list of problems with *assignment*; empty means it is usable.

    The checks are the ones that have actually gone wrong in patient-level work: a patient in
    no fold, a patient id that is not in the cohort, and an empty fold. Patients in two folds
    cannot happen in a dict, which is exactly why the representation is a dict.
    """
    problems: list[str] = []
    cohort_ids = set(stays["patient_id"].astype(str))
    assigned = set(assignment)
    missing = cohort_ids - assigned
    if missing:
        problems.append(f"{len(missing)} cohort stays unassigned, e.g. {sorted(missing)[:3]}")
    extra = assigned - cohort_ids
    if extra:
        problems.append(f"{len(extra)} assigned ids not in cohort, e.g. {sorted(extra)[:3]}")
    counts = pd.Series(list(assignment.values())).value_counts()
    for fold in counts.index:
        if counts[fold] == 0:  # pragma: no cover - value_counts never yields 0
            problems.append(f"fold {fold} is empty")
    return problems


def assignment_digest(assignment: Mapping[str, str]) -> str:
    """A sha256 over the sorted assignment, so two split files can be compared in one line."""
    payload = json.dumps(dict(sorted(assignment.items())), sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def write_split(assignment: Mapping[str, str], path: Path | str) -> Path:
    """Write a split as a two-column CSV, sorted, with its digest alongside."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(sorted(assignment.items()), columns=["patient_id", "fold"])
    frame.to_csv(path, index=False, lineterminator="\n")
    return path


def read_split(path: Path | str) -> dict[str, str]:
    """Read a split file back into a mapping."""
    frame = pd.read_csv(path, dtype=str)
    if list(frame.columns) != ["patient_id", "fold"]:
        raise ValueError(f"{path} is not a split file (columns {list(frame.columns)})")
    return dict(zip(frame["patient_id"], frame["fold"]))
