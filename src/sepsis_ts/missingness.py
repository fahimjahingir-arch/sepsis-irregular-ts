"""How often each variable is actually observed, and how far apart the observations are.

"Irregular time series" is a slightly misleading name for this dataset. The *rows* are
perfectly regular - one per hour of ICU stay, indexed by ``ICULOS``. What is irregular is
which variables carry a value in any given hour: heart rate most hours, fibrinogen a handful
of times per stay if ever.

So the quantity that matters is the per-variable inter-observation interval *within a stay*,
not the row spacing. Everything here is computed per stay and then pooled, because pooling
first would mix "measured every hour for 3 stays" with "measured once for 300".
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
import pandas as pd

from . import schema

#: The columns whose observation pattern is interesting: vitals and labs only. The
#: demographics are stay-constant or the hour index, so an "interval" is meaningless for them.
MEASURED: tuple[str, ...] = schema.VITALS + schema.LABS

_KEY = ["hospital", "patient_id"]


def observed_fraction(cohort: pd.DataFrame, columns: Sequence[str] = MEASURED) -> pd.DataFrame:
    """Per variable: the fraction of stay-hours carrying a value, and of stays with any.

    Two different numbers that are easy to conflate. A variable observed in 2% of hours might
    be observed once in every stay (a routine admission panel) or many times in 2% of stays
    (an escalation marker). ``stays_with_any`` separates them.
    """
    n_hours = len(cohort)
    n_stays = cohort.groupby(_KEY, observed=True).ngroups
    rows = []
    for column in columns:
        observed = cohort[column].notna()
        stays_any = cohort.loc[observed].groupby(_KEY, observed=True).ngroups
        rows.append(
            {
                "variable": column,
                "group": schema.variable_group(column),
                "n_observations": int(observed.sum()),
                "hour_fraction": float(observed.sum() / n_hours) if n_hours else np.nan,
                "stays_with_any": int(stays_any),
                "stay_fraction": float(stays_any / n_stays) if n_stays else np.nan,
            }
        )
    return pd.DataFrame(rows)


def interval_stats(cohort: pd.DataFrame, columns: Sequence[str] = MEASURED) -> pd.DataFrame:
    """Per variable: the distribution of hours between consecutive observations in a stay.

    Only stays with at least two observations of that variable contribute an interval, which
    is stated in ``n_stays_with_interval`` rather than left implicit - for the rarest labs most
    stays contribute nothing, and a median computed over the few that do is a statement about
    those stays only.
    """
    frame = cohort.sort_values(_KEY + ["ICULOS"], kind="stable")
    rows = []
    for column in columns:
        observed = frame.loc[frame[column].notna(), _KEY + ["ICULOS"]]
        if observed.empty:
            rows.append(
                {
                    "variable": column,
                    "group": schema.variable_group(column),
                    "n_intervals": 0,
                    "n_stays_with_interval": 0,
                    "median_interval_h": np.nan,
                    "p90_interval_h": np.nan,
                    "max_interval_h": np.nan,
                }
            )
            continue
        gaps = observed.groupby(_KEY, observed=True)["ICULOS"].diff()
        gaps = gaps.dropna()
        stays_with = observed.groupby(_KEY, observed=True)["ICULOS"].size()
        rows.append(
            {
                "variable": column,
                "group": schema.variable_group(column),
                "n_intervals": int(len(gaps)),
                "n_stays_with_interval": int((stays_with >= 2).sum()),
                "median_interval_h": float(gaps.median()) if len(gaps) else np.nan,
                "p90_interval_h": float(gaps.quantile(0.90)) if len(gaps) else np.nan,
                "max_interval_h": float(gaps.max()) if len(gaps) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def by_hospital(
    cohort: pd.DataFrame, columns: Sequence[str] = MEASURED
) -> pd.DataFrame:
    """``observed_fraction`` per hospital, pivoted so the two systems sit side by side.

    This is the table that decides whether a transfer experiment measures generalisation or
    measures a recording convention. A variable present in one system and absent in the other
    is not a covariate shift a model can be fair about; it is a different dataset.
    """
    parts = []
    for hospital, block in cohort.groupby("hospital", observed=True, sort=True):
        part = observed_fraction(block, columns)
        part["hospital"] = str(hospital)
        parts.append(part)
    stacked = pd.concat(parts, ignore_index=True)
    wide = stacked.pivot(index="variable", columns="hospital", values="hour_fraction")
    wide.columns = [f"hour_fraction_{c}" for c in wide.columns]
    wide = wide.reset_index()
    wide["group"] = [schema.variable_group(v) for v in wide["variable"]]
    cols = [c for c in wide.columns if c.startswith("hour_fraction_")]
    if len(cols) == 2:
        wide["abs_difference"] = (wide[cols[0]] - wide[cols[1]]).abs()
    return wide.sort_values("variable").reset_index(drop=True)
