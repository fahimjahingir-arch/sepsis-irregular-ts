import numpy as np
import pandas as pd

from conftest import make_cohort
from sepsis_ts import missingness, schema


def test_observed_fraction_counts_hours_and_stays(cohort):
    frame = missingness.observed_fraction(cohort)
    assert set(frame["variable"]) == set(missingness.MEASURED)
    hr = frame[frame["variable"] == "HR"].iloc[0]
    # The fixture observes vitals every hour, so HR is present in every stay-hour.
    assert hr["hour_fraction"] == 1.0
    assert hr["stays_with_any"] == 5
    assert hr["stay_fraction"] == 1.0


def test_hour_fraction_and_stay_fraction_can_disagree():
    """A variable measured once per stay is rare by hour and universal by stay."""
    cohort = make_cohort(
        [
            ("A", "p1", {"n_hours": 50, "labs_every": 50, "seed": 1}),
            ("A", "p2", {"n_hours": 50, "labs_every": 50, "seed": 2}),
        ]
    )
    frame = missingness.observed_fraction(cohort, columns=("Lactate",))
    row = frame.iloc[0]
    assert row["stay_fraction"] == 1.0
    assert row["hour_fraction"] == 1 / 50


def test_interval_stats_recovers_a_known_spacing():
    cohort = make_cohort([("A", "p1", {"n_hours": 48, "labs_every": 12, "seed": 1})])
    frame = missingness.interval_stats(cohort, columns=("Lactate",))
    row = frame.iloc[0]
    assert row["median_interval_h"] == 12.0
    assert row["n_intervals"] == 3  # hours 1, 13, 25, 37 -> three gaps
    assert row["n_stays_with_interval"] == 1


def test_interval_stats_does_not_cross_stay_boundaries():
    """Two stays measured once each must contribute no interval at all."""
    cohort = make_cohort(
        [
            ("A", "p1", {"n_hours": 10, "labs_every": 100, "seed": 1}),
            ("A", "p2", {"n_hours": 10, "labs_every": 100, "seed": 2}),
        ]
    )
    frame = missingness.interval_stats(cohort, columns=("Lactate",))
    row = frame.iloc[0]
    assert row["n_intervals"] == 0
    assert row["n_stays_with_interval"] == 0
    assert np.isnan(row["median_interval_h"])


def test_interval_stats_handles_never_observed():
    cohort = make_cohort([("A", "p1", {"n_hours": 10, "seed": 1})])
    cohort["Lactate"] = np.nan
    frame = missingness.interval_stats(cohort, columns=("Lactate",))
    assert frame.iloc[0]["n_intervals"] == 0


def test_by_hospital_puts_the_systems_side_by_side(cohort):
    frame = missingness.by_hospital(cohort, columns=("HR", "Lactate"))
    assert "hour_fraction_A" in frame.columns
    assert "hour_fraction_B" in frame.columns
    assert "abs_difference" in frame.columns
    assert len(frame) == 2


def test_measured_excludes_demographics():
    assert "Age" not in missingness.MEASURED
    assert "ICULOS" not in missingness.MEASURED
    assert set(missingness.MEASURED) == set(schema.VITALS) | set(schema.LABS)
