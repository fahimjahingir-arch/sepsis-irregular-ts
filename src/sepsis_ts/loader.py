"""Read the raw ``.psv`` records and assemble the cohort table.

One file is one ICU stay. The loader's job is to turn ~40,000 of them into a single long
table (one row per stay-hour) while recording, rather than silently repairing, anything that
does not match the contract in :mod:`sepsis_ts.schema`.

Why issues are returned instead of raised: a malformed record is itself a result. If 3 of
40,336 stays have a non-consecutive hour index, the right move is to report the count, decide
what to do about it in the open, and keep the rest - not to crash the run or to quietly fix it.
Only a broken *header* raises, because a reordered or renamed column makes every other check
meaningless.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Iterable, Iterator, Sequence

import numpy as np
import pandas as pd

from . import schema


@dataclasses.dataclass(frozen=True)
class RecordIssue:
    """One thing wrong with one record."""

    patient_id: str
    kind: str
    detail: str


#: The issue kinds :func:`validate_record` can report, so callers can assert on a closed set.
#:
#: Not all of them mean the record is broken. ``iculos_not_from_one`` fires on a large minority
#: of the real records and is a property of the release rather than a defect: the hour index is
#: the ICU length-of-stay hour, and some records simply begin later than hour 1. It is reported
#: because anything measured relative to the start or the end of a stay has to know about it -
#: an earlier version of the truncation audit subtracted an hour index from a row count and was
#: wrong by exactly ``first_hour - 1``.
ISSUE_KINDS: tuple[str, ...] = (
    "empty",
    "iculos_not_consecutive",
    "iculos_not_from_one",
    "label_not_monotone",
    "label_not_binary",
    "stay_constant_varies",
    "all_features_missing",
)


def record_paths(raw_dir: Path | str, hospital: str) -> list[Path]:
    """Sorted paths of every record for *hospital* (``"A"`` or ``"B"``)."""
    if hospital not in schema.HOSPITALS:
        raise ValueError(f"hospital must be one of {schema.HOSPITALS}, got {hospital!r}")
    directory = Path(raw_dir) / f"training_set{hospital}"
    return sorted(directory.glob("p*.psv"))


def read_record(path: Path | str) -> pd.DataFrame:
    """Read one ``.psv`` into a frame with the exact schema columns, in order.

    Raises ``ValueError`` if the header is not the documented 41 columns in the documented
    order. Values stay as read: ``NaN`` means not observed in that hour and is never filled
    here, because "not observed" is a feature of this dataset rather than a defect.
    """
    path = Path(path)
    frame = pd.read_csv(path, sep="|", dtype="float64", na_values=["NaN"])
    got = tuple(frame.columns)
    if got != schema.COLUMNS:
        raise ValueError(
            f"{path.name}: unexpected header\n  expected {schema.COLUMNS}\n  got      {got}"
        )
    return frame


def patient_id(path: Path | str) -> str:
    """``p000001.psv`` -> ``p000001``."""
    return Path(path).stem


def validate_record(frame: pd.DataFrame, pid: str) -> list[RecordIssue]:
    """Check one record against the contract and return every issue found."""
    issues: list[RecordIssue] = []

    if len(frame) == 0:
        return [RecordIssue(pid, "empty", "no rows")]

    iculos = frame["ICULOS"].to_numpy()
    if not np.isclose(iculos[0], 1.0):
        issues.append(
            RecordIssue(pid, "iculos_not_from_one", f"first ICULOS is {iculos[0]:g}")
        )
    steps = np.diff(iculos)
    if steps.size and not np.all(np.isclose(steps, 1.0)):
        bad = int(np.sum(~np.isclose(steps, 1.0)))
        issues.append(
            RecordIssue(pid, "iculos_not_consecutive", f"{bad} non-unit step(s)")
        )

    label = frame[schema.LABEL].to_numpy()
    if not np.all(np.isin(label, (0.0, 1.0))):
        issues.append(
            RecordIssue(pid, "label_not_binary", f"values {sorted(set(label.tolist()))}")
        )
    elif np.any(np.diff(label) < 0):
        # A stay that turns positive and then negative again would break the "onset hour"
        # idea the whole task rests on, so it is checked rather than assumed.
        issues.append(
            RecordIssue(pid, "label_not_monotone", f"{int(np.sum(np.diff(label) < 0))} 1->0 step(s)")
        )

    for column in schema.STAY_CONSTANT:
        values = frame[column].dropna().unique()
        if len(values) > 1:
            issues.append(
                RecordIssue(pid, "stay_constant_varies", f"{column} takes {len(values)} values")
            )

    features = list(schema.VITALS) + list(schema.LABS)
    if frame[features].notna().to_numpy().sum() == 0:
        issues.append(RecordIssue(pid, "all_features_missing", "no vital or lab observed"))

    return issues


def iter_records(
    raw_dir: Path | str,
    hospitals: Sequence[str] = schema.HOSPITALS,
    limit: int | None = None,
) -> Iterator[tuple[str, str, pd.DataFrame]]:
    """Yield ``(hospital, patient_id, frame)`` for every record, in a stable order."""
    for hospital in hospitals:
        paths = record_paths(raw_dir, hospital)
        if limit is not None:
            paths = paths[:limit]
        for path in paths:
            yield hospital, patient_id(path), read_record(path)


def build_cohort(
    raw_dir: Path | str,
    hospitals: Sequence[str] = schema.HOSPITALS,
    limit: int | None = None,
) -> tuple[pd.DataFrame, list[RecordIssue]]:
    """Assemble the long cohort table and the list of every issue found while reading it.

    Returns a frame with ``hospital`` and ``patient_id`` prepended to the schema columns and
    one row per stay-hour, plus the issues. Memory: the full cohort is about 1.55 M rows and
    fits comfortably as float64 plus two small categoricals.
    """
    frames: list[pd.DataFrame] = []
    issues: list[RecordIssue] = []
    for hospital, pid, frame in iter_records(raw_dir, hospitals, limit):
        issues.extend(validate_record(frame, pid))
        frame = frame.copy()
        frame.insert(0, "patient_id", pid)
        frame.insert(0, "hospital", hospital)
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"no records found under {raw_dir}")
    cohort = pd.concat(frames, ignore_index=True)
    cohort["hospital"] = cohort["hospital"].astype("category")
    cohort["patient_id"] = cohort["patient_id"].astype("string")
    return cohort, issues


def stay_summary(cohort: pd.DataFrame) -> pd.DataFrame:
    """One row per stay: length, label, onset hour, demographics.

    ``onset_hour`` is the first ICULOS at which ``SepsisLabel`` is 1 - the first hour of the
    *label* window, which is six hours before Sepsis-3 onset for septic stays (see
    :mod:`sepsis_ts.schema`). It is ``NaN`` for never-positive stays.

    ``first_hour`` and ``last_hour`` are kept separately from ``n_hours`` because they are not
    redundant: a large minority of records do not begin at ICULOS 1, so ``n_hours`` is the row
    count and ``last_hour`` is the hour index, and anything measured in hours relative to the
    end of the stay has to use the latter.
    """
    grouped = cohort.groupby(["hospital", "patient_id"], observed=True, sort=True)
    rows = grouped.agg(
        n_hours=("ICULOS", "size"),
        first_hour=("ICULOS", "min"),
        last_hour=("ICULOS", "max"),
        any_sepsis=(schema.LABEL, "max"),
        age=("Age", "first"),
        gender=("Gender", "first"),
        hosp_adm_time=("HospAdmTime", "first"),
    )

    positive = cohort[cohort[schema.LABEL] == 1.0]
    onset = (
        positive.groupby(["hospital", "patient_id"], observed=True)["ICULOS"].min().rename("onset_hour")
    )
    out = rows.join(onset).reset_index()
    out["any_sepsis"] = out["any_sepsis"].fillna(0.0).astype(int)
    return out


def write_cohort(cohort: pd.DataFrame, path: Path | str) -> Path:
    """Cache the cohort as parquet (outside the repository; it is regenerable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    cohort.to_parquet(path, index=False)
    return path


def read_cohort(path: Path | str) -> pd.DataFrame:
    """Read a cached cohort back, checking the schema columns survived the round trip."""
    cohort = pd.read_parquet(path)
    missing = [c for c in schema.COLUMNS if c not in cohort.columns]
    if missing:
        raise ValueError(f"cached cohort at {path} is missing columns: {missing}")
    return cohort


def issues_frame(issues: Iterable[RecordIssue]) -> pd.DataFrame:
    """Issues as a frame, with the columns present even when there are none."""
    records = [dataclasses.asdict(issue) for issue in issues]
    return pd.DataFrame(records, columns=["patient_id", "kind", "detail"])
