"""Synthetic records that exercise the contract without needing the 40,000-file download.

The fixtures are hand-built rather than sampled from the real data: a test that depends on a
2 GB download is a test that does not run in CI, and the properties being checked here (label
latching, hour indexing, causality) are structural.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_ts import schema


def make_record(
    n_hours: int = 24,
    onset_hour: int | None = None,
    *,
    vitals_every: int = 1,
    labs_every: int = 12,
    age: float = 60.0,
    gender: float = 1.0,
    hosp_adm_time: float = -3.5,
    unit1: float | None = 1.0,
    first_hour: int = 1,
    seed: int = 0,
) -> pd.DataFrame:
    """A well-formed record. *onset_hour* is the first hour the label is 1 (``None`` = never).

    *onset_hour* and *first_hour* are both ICULOS values, not row positions, so that a record
    starting late can be built - a sizeable minority of the real records do.
    """
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        {c: np.full(n_hours, np.nan, dtype="float64") for c in schema.COLUMNS}
    )
    frame["ICULOS"] = np.arange(first_hour, first_hour + n_hours, dtype="float64")

    for i, column in enumerate(schema.VITALS):
        hours = np.arange(n_hours)
        observed = hours % max(vitals_every, 1) == 0
        frame.loc[observed, column] = 60.0 + i * 5 + rng.normal(0, 2, observed.sum())
    for i, column in enumerate(schema.LABS):
        hours = np.arange(n_hours)
        observed = hours % max(labs_every, 1) == 0
        frame.loc[observed, column] = 1.0 + i + rng.normal(0, 0.1, observed.sum())

    frame["Age"] = age
    frame["Gender"] = gender
    frame["HospAdmTime"] = hosp_adm_time
    if unit1 is not None:
        frame["Unit1"] = unit1
        frame["Unit2"] = 1.0 - unit1

    label = np.zeros(n_hours, dtype="float64")
    if onset_hour is not None:
        label[max(onset_hour - first_hour, 0) :] = 1.0
    frame[schema.LABEL] = label
    return frame[list(schema.COLUMNS)]


def make_cohort(
    specs: list[tuple[str, str, dict]] | None = None,
) -> pd.DataFrame:
    """Long cohort frame from ``(hospital, patient_id, make_record kwargs)`` triples."""
    if specs is None:
        specs = [
            ("A", "p000001", {"n_hours": 30, "onset_hour": 20, "seed": 1}),
            ("A", "p000002", {"n_hours": 18, "onset_hour": None, "seed": 2}),
            ("A", "p000003", {"n_hours": 40, "onset_hour": 1, "seed": 3}),
            ("B", "p100001", {"n_hours": 25, "onset_hour": 15, "seed": 4, "unit1": None}),
            ("B", "p100002", {"n_hours": 12, "onset_hour": None, "seed": 5, "unit1": None}),
        ]
    frames = []
    for hospital, pid, kwargs in specs:
        frame = make_record(**kwargs)
        frame.insert(0, "patient_id", pid)
        frame.insert(0, "hospital", hospital)
        frames.append(frame)
    cohort = pd.concat(frames, ignore_index=True)
    cohort["hospital"] = cohort["hospital"].astype("category")
    cohort["patient_id"] = cohort["patient_id"].astype("string")
    return cohort


@pytest.fixture
def record() -> pd.DataFrame:
    return make_record(n_hours=24, onset_hour=16, seed=7)


@pytest.fixture
def cohort() -> pd.DataFrame:
    return make_cohort()


@pytest.fixture
def raw_dir(tmp_path):
    """A miniature on-disk download: two hospital directories of real ``.psv`` files."""
    specs = {
        "A": [("p000001", {"n_hours": 20, "onset_hour": 12, "seed": 1}),
              ("p000002", {"n_hours": 14, "onset_hour": None, "seed": 2})],
        "B": [("p100001", {"n_hours": 18, "onset_hour": None, "seed": 3, "unit1": None})],
    }
    for hospital, entries in specs.items():
        directory = tmp_path / f"training_set{hospital}"
        directory.mkdir()
        for pid, kwargs in entries:
            make_record(**kwargs).to_csv(
                directory / f"{pid}.psv", sep="|", index=False, na_rep="NaN", lineterminator="\n"
            )
    return tmp_path
