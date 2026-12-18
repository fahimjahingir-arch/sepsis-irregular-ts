"""Checks that have to pass before any model is allowed near this data.

Three separate worries, kept separate because they fail in different ways:

1. **Is the label what the documentation says it is?** Monotone, binary, and latched on for
   the rest of the stay. Checked, not assumed.
2. **What does the label's six-hour shift do to the stays?** The shift means a septic stay's
   positive hours start before Sepsis-3 onset, so stays whose onset is early have little or no
   pre-onset history. That is a property of the cohort, and it bounds how much "early warning"
   is even available to measure.
3. **Does a feature function look into the future?** This is the one that silently inflates
   results. :func:`causality_violations` answers it by construction rather than by reading the
   code: recompute the features on the stay truncated at hour *t* and check that the row for
   hour *t* did not change. A function that uses a centred window, a per-stay normalisation or
   a backward fill fails immediately; a forward-looking bug that review would miss fails too.
"""

from __future__ import annotations

import dataclasses
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from . import schema

FeatureFn = Callable[[pd.DataFrame], pd.DataFrame]


@dataclasses.dataclass(frozen=True)
class CausalityViolation:
    """One (hour, column) where truncating the stay changed an already-emitted value."""

    hour: int
    column: str
    full_value: float
    truncated_value: float

    @property
    def difference(self) -> float:
        if np.isnan(self.full_value) and np.isnan(self.truncated_value):
            return 0.0
        if np.isnan(self.full_value) or np.isnan(self.truncated_value):
            return np.inf
        return float(self.full_value - self.truncated_value)


def label_audit(cohort: pd.DataFrame) -> dict[str, int | float]:
    """Aggregate label checks over the whole cohort.

    ``n_latch_breaks`` counts stays where the label goes 1 -> 0, which the challenge's own
    definition forbids. ``n_nonbinary`` counts stays with a value outside {0, 1}.
    """
    label = cohort[schema.LABEL]
    grouped = cohort.groupby(["hospital", "patient_id"], observed=True, sort=False)[schema.LABEL]
    latch_breaks = grouped.apply(lambda s: bool(np.any(np.diff(s.to_numpy()) < 0)))
    nonbinary = grouped.apply(lambda s: bool(not np.all(np.isin(s.to_numpy(), (0.0, 1.0)))))
    return {
        "n_stays": int(grouped.ngroups),
        "n_hours": int(len(cohort)),
        "n_positive_hours": int((label == 1.0).sum()),
        "hour_positive_rate": float((label == 1.0).mean()),
        "n_latch_breaks": int(latch_breaks.sum()),
        "n_nonbinary": int(nonbinary.sum()),
        "n_missing_label": int(label.isna().sum()),
    }


def onset_table(stays: pd.DataFrame) -> pd.DataFrame:
    """Per hospital: positive-stay count, prevalence, and where the label window starts.

    ``n_onset_at_hour_1`` is the number of septic stays whose label is already 1 in the first
    recorded hour. For those stays there is no pre-warning history at all, so they can only be
    scored, never predicted from. Reporting the figure stops a later "our model detects sepsis
    at admission" result from being read as prediction.
    """
    rows = []
    for hospital, block in stays.groupby("hospital", observed=True, sort=True):
        positive = block[block["any_sepsis"] == 1]
        rows.append(
            {
                "hospital": str(hospital),
                "n_stays": int(len(block)),
                "n_positive_stays": int(len(positive)),
                "stay_prevalence": float(len(positive) / len(block)) if len(block) else np.nan,
                "median_stay_hours": float(block["n_hours"].median()),
                "median_onset_hour": float(positive["onset_hour"].median()) if len(positive) else np.nan,
                "n_onset_at_hour_1": int((positive["onset_hour"] == 1).sum()),
                # Records whose hour index does not begin at 1. Reported next to the onset
                # figures because every "hours before onset" statement depends on it.
                "n_starts_late": int((block["first_hour"] > 1).sum()),
                "max_first_hour": float(block["first_hour"].max()),
            }
        )
    return pd.DataFrame(rows)


def truncation_audit(stays: pd.DataFrame) -> pd.DataFrame:
    """How many hours of a septic stay are recorded after the label turns on.

    The challenge documentation says septic stays are truncated some fixed number of hours
    after onset. If that is true, ``hours_after_onset`` piles up on one value; if it is not,
    the distribution is broad. Either answer matters: a hard truncation means stay length is
    itself a label, and a model given ``ICULOS`` or anything derived from the end of the stay
    would score beautifully for the wrong reason.
    """
    positive = stays[stays["any_sepsis"] == 1].copy()
    if positive.empty:
        return pd.DataFrame(columns=["hours_after_onset", "n_stays", "fraction"])
    # ``last_hour``, not ``n_hours``: a record that starts at ICULOS 3 has one fewer row than
    # its last hour index, and subtracting an hour index from a row count is off by exactly
    # that amount. Measured, not assumed - a large minority of records do start late.
    positive["hours_after_onset"] = positive["last_hour"] - positive["onset_hour"]
    counts = positive["hours_after_onset"].value_counts().sort_index()
    frame = counts.rename("n_stays").reset_index()
    frame.columns = ["hours_after_onset", "n_stays"]
    frame["fraction"] = frame["n_stays"] / len(positive)
    return frame


def hospital_signature(cohort: pd.DataFrame, columns: Sequence[str] | None = None) -> pd.DataFrame:
    """Columns whose *presence* alone separates the hospital systems.

    A column observed in every stay of one system and in none of the other is a hospital label
    wearing a clinical name. For the transfer experiment that is fatal in the subtle direction:
    the model cannot cheat on the test system (the column is absent there), but any weight it
    learned on that column is dead on arrival, so the measured drop mixes genuine distribution
    shift with a feature that simply stopped existing.
    """
    columns = list(columns or (schema.VITALS + schema.LABS + ("Unit1", "Unit2")))
    stay_key = ["hospital", "patient_id"]
    rows = []
    for column in columns:
        per_hospital = {}
        for hospital, block in cohort.groupby("hospital", observed=True, sort=True):
            n_stays = block.groupby(stay_key, observed=True).ngroups
            with_any = block.loc[block[column].notna()].groupby(stay_key, observed=True).ngroups
            per_hospital[str(hospital)] = with_any / n_stays if n_stays else np.nan
        row = {"variable": column}
        row.update({f"stay_fraction_{h}": v for h, v in per_hospital.items()})
        values = list(per_hospital.values())
        row["separates"] = bool(
            len(values) == 2
            and ((values[0] == 0.0) != (values[1] == 0.0))
        )
        rows.append(row)
    return pd.DataFrame(rows)


def causality_violations(
    feature_fn: FeatureFn,
    frame: pd.DataFrame,
    hours: Iterable[int] | None = None,
    atol: float = 0.0,
) -> list[CausalityViolation]:
    """Return every place where *feature_fn* used information from after the hour it labelled.

    *feature_fn* takes a stay frame (schema columns, hours ascending) and returns a frame with
    one row per input row. The test: for each hour *t*, run it again on ``frame[:t]`` and
    compare the last row with row *t* of the full-stay output. Any difference means the
    full-stay value depended on hours after *t*, which at prediction time do not exist.

    Checking every hour of every stay is quadratic, so callers normally pass a sample of
    hours. The sample is the caller's choice and is recorded in the result files, because
    "we checked 8 hours of 20 stays" and "we checked everything" are different claims.
    """
    full = feature_fn(frame)
    if len(full) != len(frame):
        raise ValueError(
            f"feature_fn returned {len(full)} rows for {len(frame)} input rows; it must be row-aligned"
        )
    if hours is None:
        hours = range(1, len(frame) + 1)
    violations: list[CausalityViolation] = []
    for t in hours:
        if t < 1 or t > len(frame):
            raise ValueError(f"hour {t} outside stay of length {len(frame)}")
        truncated = feature_fn(frame.iloc[:t])
        if len(truncated) != t:
            raise ValueError(f"feature_fn returned {len(truncated)} rows for {t} input rows")
        full_row = full.iloc[t - 1]
        trunc_row = truncated.iloc[t - 1]
        for column in full.columns:
            a = float(full_row[column])
            b = float(trunc_row[column])
            if np.isnan(a) and np.isnan(b):
                continue
            if np.isnan(a) or np.isnan(b) or abs(a - b) > atol:
                violations.append(CausalityViolation(int(t), str(column), a, b))
    return violations


def violations_frame(violations: Iterable[CausalityViolation]) -> pd.DataFrame:
    """Violations as a frame, columns present even when empty."""
    return pd.DataFrame(
        [dataclasses.asdict(v) for v in violations],
        columns=["hour", "column", "full_value", "truncated_value"],
    )
