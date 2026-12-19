"""Per-stay tensors for the sequence models: value, mask and time-since-last-observation.

M2's design matrix flattens a stay into independent rows and hands the model a trailing
window. A sequence model wants the opposite shape - one variable-length array per stay - and
it wants the irregularity made explicit rather than summarised away. Each stay becomes three
aligned channels per variable:

``value``  the last observed value carried forward, standardised; the empirical training mean
           where nothing has been observed yet
``mask``   1 where this hour carries a fresh observation, 0 where the value is carried or absent
``delta``  hours since that variable was last observed, 0 at an observation, and counting up
           from the start of the stay before the first one

plus one per-hour channel that is not per-variable:

``step``   ``log1p(ICULOS)``, the hour index itself. It is here because the tabular design in
           :mod:`sepsis_ts.dataset` carries ``iculos`` as a feature, and a comparison in which
           one side knows how long the patient has been in the unit and the other does not is
           a comparison of inputs rather than of architectures. ``log1p`` because the index
           runs past 300 and the other channels are standardised. Hour index is
           position-from-the-*start*: M1's truncation leak is about position from the end, and
           nothing here can see the end of the stay.

This is the GRU-D input triple (Che et al. 2018, doi:10.1038/s41598-018-24271-9). The reason
to build it here rather than inside the model is that every one of the three channels is a
place to leak the future, and building them in one documented function means the causality
audit has one thing to check rather than three.

**Standardisation uses training stays only.** The statistics are computed from a list of
patient ids and carried in :class:`Normaliser`, which is fitted once and then applied to every
fold. Fitting on the whole hospital is the kind of leak that moves a third decimal place and
never shows up as an error.
"""

from __future__ import annotations

import dataclasses
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd

from . import schema

_KEY = ["hospital", "patient_id"]

#: Channel order inside the packed array. Kept as a constant because the model indexes it.
CHANNELS: tuple[str, ...] = ("value", "mask", "delta")

#: Per-hour channels that are not per-variable.
STEP_CHANNELS: tuple[str, ...] = ("log1p_iculos",)


@dataclasses.dataclass(frozen=True)
class Stay:
    """One stay as arrays. ``value``/``mask``/``delta`` are ``(n_hours, n_variables)``."""

    hospital: str
    patient_id: str
    hour: np.ndarray
    label: np.ndarray
    value: np.ndarray
    mask: np.ndarray
    delta: np.ndarray
    step: np.ndarray
    constant: np.ndarray

    def __len__(self) -> int:
        return len(self.hour)

    def check(self) -> None:
        """Shapes agree and nothing is NaN. Called by the builder, cheap enough to keep on."""
        n = len(self.hour)
        for name in ("label", "value", "mask", "delta", "step"):
            array = getattr(self, name)
            if len(array) != n:
                raise AssertionError(f"{self.patient_id}: {name} has {len(array)} rows, hour has {n}")
        for name in ("value", "mask", "delta", "step", "constant"):
            if not np.isfinite(getattr(self, name)).all():
                raise AssertionError(f"{self.patient_id}: {name} contains a non-finite entry")


@dataclasses.dataclass(frozen=True)
class Normaliser:
    """Per-variable centre and scale, plus the fallback value for "never observed yet".

    ``fill`` is the standardised empirical mean, which is 0 by construction once the centre is
    that same mean - it is stored anyway so that a different centre (a median, say) does not
    silently change what an unobserved variable looks like to the model.
    """

    variables: tuple[str, ...]
    centre: np.ndarray
    scale: np.ndarray
    fill: np.ndarray
    constants: tuple[str, ...]
    constant_centre: np.ndarray
    constant_scale: np.ndarray
    n_stays: int

    def apply(self, values: np.ndarray) -> np.ndarray:
        return (values - self.centre) / self.scale

    def apply_constant(self, values: np.ndarray) -> np.ndarray:
        return (values - self.constant_centre) / self.constant_scale


def _safe_scale(values: np.ndarray) -> np.ndarray:
    """Standard deviations with zeros and non-finite entries replaced by 1.

    A variable that is constant across the training stays carries no information, and dividing
    by its zero spread would turn every one of its rows into inf or nan - which then propagates
    through the whole network and shows up as a loss of nan several minutes into training.
    """
    scale = np.asarray(values, dtype="float64").copy()
    scale[~np.isfinite(scale)] = 1.0
    scale[scale == 0] = 1.0
    return scale


def fit_normaliser(
    cohort: pd.DataFrame,
    variables: Sequence[str],
    constants: Sequence[str],
    train_patients: Iterable[str],
) -> Normaliser:
    """Mean and standard deviation of each variable over the *observed* values of *train_patients*.

    Over observed values, not over the carried-forward series: carrying a value forward for
    twenty hours would weight it twenty times and pull the centre towards whatever is measured
    most often rather than towards the variable's own distribution.
    """
    train = set(map(str, train_patients))
    if not train:
        raise ValueError("no training patients given")
    block = cohort[cohort["patient_id"].astype(str).isin(train)]
    if block.empty:
        raise ValueError("none of the training patients appear in the cohort")
    centre = block[list(variables)].mean(skipna=True).to_numpy(dtype="float64")
    scale = _safe_scale(block[list(variables)].std(skipna=True).to_numpy(dtype="float64"))
    centre = np.where(np.isfinite(centre), centre, 0.0)

    stay_first = block.groupby(_KEY, observed=True)[list(constants)].first()
    c_centre = stay_first.mean(skipna=True).to_numpy(dtype="float64")
    c_centre = np.where(np.isfinite(c_centre), c_centre, 0.0)
    c_scale = _safe_scale(stay_first.std(skipna=True).to_numpy(dtype="float64"))

    return Normaliser(
        variables=tuple(variables),
        centre=centre,
        scale=scale,
        fill=np.zeros(len(variables), dtype="float64"),
        constants=tuple(constants),
        constant_centre=c_centre,
        constant_scale=c_scale,
        n_stays=int(block.groupby(_KEY, observed=True).ngroups),
    )


def stay_channels(
    frame: pd.DataFrame, variables: Sequence[str], normaliser: Normaliser
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(value, mask, delta)`` for one stay, hours ascending.

    Three rules, each of which is a place the future could get in and does not:

    * ``value`` is forward filled only. Before a variable's first observation it is the
      training mean, never the stay's own later values.
    * ``delta`` counts up from the first hour of the stay while a variable has never been
      seen, which is the convention in the GRU-D paper and keeps the channel finite.
    * nothing is computed from the stay as a whole.
    """
    raw = frame[list(variables)].to_numpy(dtype="float64")
    observed = np.isfinite(raw)
    n_hours, n_vars = raw.shape

    value = np.empty((n_hours, n_vars), dtype="float64")
    delta = np.empty((n_hours, n_vars), dtype="float64")
    last = np.full(n_vars, np.nan, dtype="float64")
    since = np.zeros(n_vars, dtype="float64")
    hours = frame["ICULOS"].to_numpy(dtype="float64")

    for t in range(n_hours):
        step = 0.0 if t == 0 else hours[t] - hours[t - 1]
        since = since + step
        fresh = observed[t]
        last = np.where(fresh, raw[t], last)
        since = np.where(fresh, 0.0, since)
        value[t] = last
        delta[t] = since

    standardised = normaliser.apply(value)
    never = ~np.isfinite(value)
    standardised[never] = np.take(normaliser.fill, np.nonzero(never)[1])
    return standardised, observed.astype("float64"), delta


def build_stays(
    cohort: pd.DataFrame,
    variables: Sequence[str],
    constants: Sequence[str],
    normaliser: Normaliser,
) -> list[Stay]:
    """Every stay in *cohort* as a :class:`Stay`, in ``(hospital, patient_id, ICULOS)`` order."""
    if tuple(variables) != normaliser.variables:
        raise ValueError("normaliser was fitted on a different variable list")
    frame = cohort.sort_values(_KEY + ["ICULOS"], kind="stable")
    out: list[Stay] = []
    for (hospital, pid), stay in frame.groupby(_KEY, observed=True, sort=False):
        stay = stay.reset_index(drop=True)
        value, mask, delta = stay_channels(stay, variables, normaliser)
        constant = stay[list(constants)].iloc[0].to_numpy(dtype="float64")
        constant = normaliser.apply_constant(np.where(np.isfinite(constant), constant, np.nan))
        # A missing stay-constant becomes 0, i.e. the training mean after standardisation, and
        # the companion indicator says it was missing. Unit1/Unit2 are absent for whole
        # hospitals, so this is a real case rather than a defensive branch.
        indicator = np.isfinite(constant).astype("float64")
        constant = np.where(np.isfinite(constant), constant, 0.0)
        hour = stay["ICULOS"].to_numpy(dtype="int32")
        built = Stay(
            hospital=str(hospital),
            patient_id=str(pid),
            hour=hour,
            label=stay[schema.LABEL].to_numpy(dtype="int8"),
            value=value,
            mask=mask,
            delta=delta,
            step=np.log1p(hour.astype("float64")).reshape(-1, 1),
            constant=np.concatenate([constant, indicator]),
        )
        built.check()
        out.append(built)
    if not out:
        raise ValueError("cohort has no stays")
    return out


def split_stays(stays: Sequence[Stay], assignment: Mapping[str, str]) -> dict[str, list[Stay]]:
    """Group stays by fold. Raises if any stay is unassigned, rather than dropping it."""
    out: dict[str, list[Stay]] = {}
    missing = [s.patient_id for s in stays if s.patient_id not in assignment]
    if missing:
        raise ValueError(f"{len(missing)} stays have no fold, e.g. {missing[:3]}")
    for stay in stays:
        out.setdefault(assignment[stay.patient_id], []).append(stay)
    return out


def stack_hours(stays: Sequence[Stay]) -> pd.DataFrame:
    """Flatten stays back to the hour-level key frame the evaluation code expects.

    The row order is the stay order, hours ascending, which is what the cluster bootstrap in
    :mod:`sepsis_ts.evaluate` requires - it refuses to run on a frame where one patient's rows
    are not contiguous.
    """
    return pd.DataFrame(
        {
            "hospital": np.repeat([s.hospital for s in stays], [len(s) for s in stays]),
            "patient_id": np.repeat([s.patient_id for s in stays], [len(s) for s in stays]),
            "hour": np.concatenate([s.hour for s in stays]),
            "label": np.concatenate([s.label for s in stays]),
        }
    )


def channel_frame(stay: Stay, variables: Sequence[str]) -> pd.DataFrame:
    """One stay's channels as a flat frame, for the causality audit.

    :func:`sepsis_ts.audit.causality_violations` takes a function from a stay frame to a
    row-aligned feature frame. Wrapping the three channels into one frame lets the sequence
    input go through exactly the same check as M1's tabular builders, instead of being trusted
    because the model is unidirectional.
    """
    data = {}
    for i, name in enumerate(variables):
        data[f"{name}_value"] = stay.value[:, i]
        data[f"{name}_mask"] = stay.mask[:, i]
        data[f"{name}_delta"] = stay.delta[:, i]
    data["step"] = stay.step[:, 0]
    return pd.DataFrame(data)
