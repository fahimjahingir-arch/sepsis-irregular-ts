"""From the cohort table to an hour-level design matrix, and the choice of which variables go in it.

Two jobs, kept in one module because the second one changes the first.

**The design matrix.** One row per stay-hour, built stay by stay with
:func:`sepsis_ts.features.causal_features`, so every column is last-observation-carried-forward
plus staleness plus a trailing summary and nothing looks forward. The row order is
``(hospital, patient_id, ICULOS)`` and the metadata frame carries those three keys next to the
label, because a design matrix whose rows cannot be traced back to a patient cannot be split
by patient. The hour is called ``hour`` there and ``iculos`` in the design: the same number,
but one is a key and the other is a feature, and one frame cannot hold the name twice.

**Which variables.** Hospital A records no ``EtCO2`` at all; hospital B records almost no blood
gases. M1 left this open, and the open question was not "is it a problem" but "how big is it".
So the variable set is not a judgement call written into a constant: :func:`variable_availability`
measures the per-hospital observation rate of every variable, :func:`select_variables` applies a
stated rule to it, and both feature sets - everything, and the comparably recorded subset - are
run through the same models so the cost of restricting is a number rather than an opinion.

Memory: the full cohort is 1.55 M stay-hours and the wide feature set is ~120 columns, so the
design is built and cached one hospital at a time as ``float32``. Row-for-row alignment between
``X`` and ``meta`` is asserted, never assumed.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Sequence

import numpy as np
import pandas as pd

from . import features, schema

#: Every variable that is a measurement. The demographics are handled separately because they
#: are stay-constant, and ``ICULOS`` is the hour index rather than something measured.
MEASURED: tuple[str, ...] = schema.VITALS + schema.LABS

#: Stay-constant columns that are genuinely patient attributes. ``Unit1``/``Unit2`` are left out
#: of this tuple and judged by the availability rule like any measurement, because they are
#: recorded by one system and not the other.
PATIENT_CONSTANT: tuple[str, ...] = ("Age", "Gender", "HospAdmTime")

_KEY = ["hospital", "patient_id"]

META_COLUMNS: tuple[str, ...] = ("hospital", "patient_id", "hour", "label")


@dataclasses.dataclass(frozen=True)
class FeatureSet:
    """A named choice of variables, carrying the rule that produced it.

    The rule travels with the set so that a results file says *why* a variable is absent.
    ``dropped`` is explicit rather than derived, because "all minus shared" is only the same
    thing as "dropped" while both sets come from the same candidate list, and that is exactly
    the kind of invariant that quietly stops holding.
    """

    name: str
    variables: tuple[str, ...]
    stay_constant: tuple[str, ...]
    dropped: tuple[str, ...]
    rule: str

    @property
    def vitals(self) -> tuple[str, ...]:
        return tuple(v for v in self.variables if v in schema.VITALS)

    @property
    def labs(self) -> tuple[str, ...]:
        return tuple(v for v in self.variables if v in schema.LABS)


def variable_availability(
    cohort: pd.DataFrame, columns: Sequence[str] = MEASURED + ("Unit1", "Unit2")
) -> pd.DataFrame:
    """Per variable: the fraction of stay-hours carrying a value, per hospital, and their ratio.

    The ratio is ``max/min`` over the hospitals with the convention that a zero denominator
    gives ``inf``. That is deliberate: ``EtCO2`` at 0.0% in A against 1.8% in B is not "a large
    ratio", it is a variable that does not exist in one of the two systems, and collapsing that
    distinction into a big finite number invites a threshold that silently keeps it.
    """
    hospitals = sorted(str(h) for h in cohort["hospital"].astype(str).unique())
    rows = []
    for column in columns:
        row: dict[str, object] = {"variable": column}
        rates = []
        for hospital in hospitals:
            block = cohort.loc[cohort["hospital"].astype(str) == hospital, column]
            rate = float(block.notna().mean()) if len(block) else np.nan
            row[f"hour_fraction_{hospital}"] = rate
            rates.append(rate)
        lo, hi = min(rates), max(rates)
        row["min_hour_fraction"] = lo
        row["max_hour_fraction"] = hi
        row["ratio"] = float("inf") if lo == 0 else hi / lo
        rows.append(row)
    return pd.DataFrame(rows)


def select_variables(
    availability: pd.DataFrame, min_hour_fraction: float, max_ratio: float
) -> tuple[list[str], list[str]]:
    """Split the candidates into (comparably recorded, dropped) under a stated rule.

    A variable is kept when it is observed in at least *min_hour_fraction* of stay-hours in
    **every** hospital and the between-hospital ratio of those rates is at most *max_ratio*.
    Both halves matter and they catch different things: the floor removes variables that are
    rare everywhere and therefore carry little in a transfer comparison either way, and the
    ratio removes the ones whose rate is a charting convention.
    """
    if not 0.0 <= min_hour_fraction <= 1.0:
        raise ValueError(f"min_hour_fraction must be a fraction, got {min_hour_fraction}")
    if max_ratio < 1.0:
        raise ValueError(f"max_ratio must be >= 1, got {max_ratio}")
    keep = (availability["min_hour_fraction"] >= min_hour_fraction) & (
        availability["ratio"] <= max_ratio
    )
    kept = availability.loc[keep, "variable"].tolist()
    dropped = availability.loc[~keep, "variable"].tolist()
    return kept, dropped


def feature_sets(
    availability: pd.DataFrame, min_hour_fraction: float, max_ratio: float
) -> dict[str, FeatureSet]:
    """The two sets M2 compares: every variable, and the comparably recorded subset."""
    candidates = availability["variable"].tolist()
    kept, dropped = select_variables(availability, min_hour_fraction, max_ratio)
    unit_columns = ("Unit1", "Unit2")

    def measured(names: Sequence[str]) -> tuple[str, ...]:
        return tuple(n for n in names if n in MEASURED)

    def units(names: Sequence[str]) -> tuple[str, ...]:
        return tuple(n for n in unit_columns if n in names)

    return {
        "all": FeatureSet(
            name="all",
            variables=measured(candidates),
            stay_constant=PATIENT_CONSTANT + units(candidates),
            dropped=(),
            rule="every variable either system records",
        ),
        "shared": FeatureSet(
            name="shared",
            variables=measured(kept),
            stay_constant=PATIENT_CONSTANT + units(kept),
            dropped=tuple(dropped),
            rule=(
                f"observed in >= {min_hour_fraction:g} of stay-hours in both systems "
                f"and between-system rate ratio <= {max_ratio:g}"
            ),
        ),
    }


def design_matrix(
    cohort: pd.DataFrame, feature_set: FeatureSet, window: int = 8
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build ``(X, meta)`` for every stay-hour in *cohort*.

    ``X`` is ``float32`` with no index meaning; ``meta`` holds ``hospital``, ``patient_id``,
    ``hour`` and ``label`` for the same rows in the same order. ``NaN`` in ``X`` means "never
    observed in this stay up to this hour" and is left in place: the tree model consumes it
    directly and the linear model turns it into an explicit indicator, which is a modelling
    decision rather than something to paper over here.
    """
    frame = cohort.sort_values(_KEY + ["ICULOS"], kind="stable")
    blocks: list[pd.DataFrame] = []
    metas: list[pd.DataFrame] = []
    for (hospital, pid), stay in frame.groupby(_KEY, observed=True, sort=False):
        stay = stay.reset_index(drop=True)
        block = features.causal_features(
            stay,
            vitals=feature_set.vitals,
            labs=feature_set.labs,
            window=window,
            stay_constant=feature_set.stay_constant,
        )
        blocks.append(block)
        metas.append(
            pd.DataFrame(
                {
                    "hospital": str(hospital),
                    "patient_id": str(pid),
                    "hour": stay["ICULOS"].to_numpy(dtype="int32"),
                    "label": stay[schema.LABEL].to_numpy(dtype="int8"),
                }
            )
        )
    if not blocks:
        raise ValueError("cohort has no stays")
    X = pd.concat(blocks, ignore_index=True).astype("float32")
    meta = pd.concat(metas, ignore_index=True)
    if len(X) != len(meta):
        raise AssertionError(f"design/meta length mismatch: {len(X)} vs {len(meta)}")
    return X, meta


def add_missingness_indicators(X: pd.DataFrame) -> pd.DataFrame:
    """Append a 0/1 ``*_isna`` column for every column that has at least one ``NaN``.

    Only for columns that actually have one, so a constant all-zero indicator never enters the
    model: a column of zeros costs a coefficient and tells a linear model nothing, and when it
    appears in one fold and not another it also makes two runs' feature counts differ for a
    reason that has nothing to do with the data.
    """
    missing = X.columns[X.isna().any(axis=0)]
    if not len(missing):
        return X.copy()
    indicators = X[missing].isna().astype("float32")
    indicators.columns = [f"{c}_isna" for c in missing]
    return pd.concat([X, indicators], axis=1)


def apply_split(
    meta: pd.DataFrame, assignment: dict[str, str]
) -> np.ndarray:
    """Fold name per row, from a patient-level assignment. Raises if a patient is unassigned."""
    folds = meta["patient_id"].map(assignment)
    unassigned = folds.isna()
    if unassigned.any():
        examples = sorted(meta.loc[unassigned, "patient_id"].unique())[:3]
        raise ValueError(
            f"{int(unassigned.sum())} rows from {len(examples)}+ unassigned patients, e.g. {examples}"
        )
    return folds.to_numpy(dtype=object)


def write_design(X: pd.DataFrame, meta: pd.DataFrame, path: Path | str) -> Path:
    """Cache ``(X, meta)`` as one parquet outside the repository; it is regenerable."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.concat([meta.reset_index(drop=True), X.reset_index(drop=True)], axis=1).to_parquet(
        path, index=False
    )
    return path


def read_design(path: Path | str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read a cached design back as ``(X, meta)``."""
    frame = pd.read_parquet(path)
    missing = [c for c in META_COLUMNS if c not in frame.columns]
    if missing:
        raise ValueError(f"cached design at {path} is missing columns: {missing}")
    meta = frame[list(META_COLUMNS)].copy()
    X = frame.drop(columns=list(META_COLUMNS))
    return X, meta
