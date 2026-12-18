"""Baseline feature builders, including two that are wrong on purpose.

M2's models need a feature table; M1's job is to make the *causal* one the default and to keep
a known-bad one in the repository so that :func:`sepsis_ts.audit.causality_violations` is
tested against something it must reject. A leakage check that has only ever been run on code
that passes is not evidence that it works.

Every builder here takes one stay frame (schema columns, hours ascending) and returns a
row-aligned frame. None of them imputes a value it does not have: where a variable has never
been observed in the stay so far, the forward fill leaves ``NaN`` and the companion
``*_hours_since`` column says how long it has been missing, which is information a model can
use and an imputed zero destroys.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from . import schema

#: Vitals carry most of the signal and are observed often enough for a trailing window to
#: mean something. The rare labs are included as last-value plus staleness only.
DEFAULT_VITALS: tuple[str, ...] = schema.VITALS
DEFAULT_LABS: tuple[str, ...] = ("BUN", "Creatinine", "Lactate", "WBC", "Platelets", "Glucose")


def _hours_since_observed(values: pd.Series, iculos: pd.Series) -> np.ndarray:
    """Hours since this variable was last observed, ``NaN`` before the first observation."""
    observed_hour = iculos.where(values.notna()).ffill()
    return (iculos - observed_hour).to_numpy(dtype="float64")


def causal_features(
    frame: pd.DataFrame,
    vitals: Sequence[str] = DEFAULT_VITALS,
    labs: Sequence[str] = DEFAULT_LABS,
    window: int = 8,
) -> pd.DataFrame:
    """Last observed value, staleness, and a trailing window summary. Uses no future hour.

    Every operation is either row-local or strictly backward looking: ``ffill``, a trailing
    ``rolling(window, min_periods=1)``, and an expanding count. That is the property
    :func:`sepsis_ts.audit.causality_violations` verifies empirically.
    """
    out = pd.DataFrame(index=frame.index)
    iculos = frame["ICULOS"]
    out["iculos"] = iculos.to_numpy(dtype="float64")

    for column in list(vitals) + list(labs):
        series = frame[column]
        filled = series.ffill()
        out[f"{column}_last"] = filled.to_numpy(dtype="float64")
        out[f"{column}_hours_since"] = _hours_since_observed(series, iculos)
        out[f"{column}_n_obs"] = series.notna().cumsum().to_numpy(dtype="float64")

    for column in vitals:
        filled = frame[column].ffill()
        out[f"{column}_mean_{window}h"] = (
            filled.rolling(window=window, min_periods=1).mean().to_numpy(dtype="float64")
        )
        out[f"{column}_delta_{window}h"] = (
            (filled - filled.shift(window)).to_numpy(dtype="float64")
        )

    for column in schema.STAY_CONSTANT:
        # Stay-constant by contract and checked by the loader, so taking the first value is
        # not a forward look even though it is the same value at every hour.
        value = frame[column].dropna()
        out[column.lower()] = float(value.iloc[0]) if len(value) else np.nan

    return out


def leaky_stay_zscore_features(
    frame: pd.DataFrame, vitals: Sequence[str] = DEFAULT_VITALS
) -> pd.DataFrame:
    """**Deliberately non-causal.** Z-scores each vital against the whole stay's own mean.

    This is the most common leak in per-patient physiological modelling and it does not look
    like one: normalising a patient against their own baseline is a defensible clinical idea.
    The problem is arithmetic, not clinical - the mean at hour 3 of a 40-hour stay includes
    hours 4 to 40. Kept here so the causality audit is tested against a failure as well as a
    pass.
    """
    out = pd.DataFrame(index=frame.index)
    out["iculos"] = frame["ICULOS"].to_numpy(dtype="float64")
    for column in vitals:
        series = frame[column].ffill()
        mean = series.mean()
        std = series.std()
        if not np.isfinite(std) or std == 0:
            std = np.nan
        out[f"{column}_stay_z"] = ((series - mean) / std).to_numpy(dtype="float64")
    return out


def leaky_backfill_features(
    frame: pd.DataFrame, vitals: Sequence[str] = DEFAULT_VITALS
) -> pd.DataFrame:
    """**Deliberately non-causal.** Fills a gap from the next observation.

    Backward fill is the quietest of the three leaks: it changes only the hours before a
    variable's first observation, so on a variable measured in hour 1 it is a no-op and the bug
    hides until a rarely measured lab is added.
    """
    out = pd.DataFrame(index=frame.index)
    out["iculos"] = frame["ICULOS"].to_numpy(dtype="float64")
    for column in vitals:
        out[f"{column}_bfilled"] = frame[column].bfill().to_numpy(dtype="float64")
    return out


#: Registry used by the audit script, so the report states which builders were checked.
BUILDERS = {
    "causal": causal_features,
    "leaky_stay_zscore": leaky_stay_zscore_features,
    "leaky_backfill": leaky_backfill_features,
}

#: Which builders are expected to pass the causality audit. A builder that moves between these
#: sets without the expectation being edited makes the test fail, which is the point.
EXPECTED_CAUSAL = {"causal"}
