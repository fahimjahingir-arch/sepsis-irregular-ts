import numpy as np
import pandas as pd

from conftest import make_record
from sepsis_ts import audit, features


def test_causal_features_are_row_aligned():
    frame = make_record(n_hours=24, onset_hour=12, seed=1)
    out = features.causal_features(frame)
    assert len(out) == len(frame)
    assert out.index.equals(frame.index)
    assert "HR_last" in out.columns
    assert "HR_hours_since" in out.columns
    assert "HR_mean_8h" in out.columns


def test_hours_since_counts_staleness_not_zero_fills():
    frame = make_record(n_hours=10, onset_hour=None, seed=1)
    frame["HR"] = np.nan
    frame.loc[2, "HR"] = 80.0  # ICULOS 3
    out = features.causal_features(frame, vitals=("HR",), labs=())
    assert np.isnan(out["HR_last"].iloc[0])
    assert np.isnan(out["HR_hours_since"].iloc[0])
    assert out["HR_hours_since"].iloc[2] == 0.0
    assert out["HR_hours_since"].iloc[5] == 3.0
    assert out["HR_last"].iloc[5] == 80.0


def test_n_obs_is_cumulative():
    frame = make_record(n_hours=12, onset_hour=None, vitals_every=4, seed=1)
    out = features.causal_features(frame, vitals=("HR",), labs=())
    assert out["HR_n_obs"].iloc[0] == 1
    assert out["HR_n_obs"].is_monotonic_increasing
    assert out["HR_n_obs"].iloc[-1] == frame["HR"].notna().sum()


def test_stay_constants_are_repeated_not_recomputed():
    frame = make_record(n_hours=15, onset_hour=None, age=71.0, seed=1)
    out = features.causal_features(frame)
    assert out["age"].nunique() == 1
    assert out["age"].iloc[0] == 71.0


def test_stay_constants_missing_become_nan():
    frame = make_record(n_hours=8, onset_hour=None, unit1=None, seed=1)
    out = features.causal_features(frame)
    assert np.isnan(out["unit1"].iloc[0])


def test_rolling_window_is_trailing():
    frame = make_record(n_hours=6, onset_hour=None, seed=1)
    frame["HR"] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0]
    out = features.causal_features(frame, vitals=("HR",), labs=(), window=3)
    assert out["HR_mean_3h"].iloc[0] == 10.0
    assert out["HR_mean_3h"].iloc[2] == 20.0  # mean of 10, 20, 30
    assert out["HR_mean_3h"].iloc[5] == 50.0  # mean of 40, 50, 60
    assert out["HR_delta_3h"].iloc[5] == 30.0


def test_builder_registry_matches_expectations():
    """Every registered builder must land on the side of EXPECTED_CAUSAL that it claims.

    The record is built so that each leak *can* show: the first four hours of every vital are
    blanked, because backward fill is a no-op on a variable observed in hour 1 and a fixture
    without that gap reports a leaky builder as clean (see
    ``test_backfill_looks_innocent_when_hour_one_is_observed``).
    """
    assert set(features.BUILDERS) >= features.EXPECTED_CAUSAL
    frame = make_record(n_hours=25, onset_hour=14, labs_every=6, seed=2)
    frame.loc[:3, list(features.DEFAULT_VITALS)] = np.nan
    for name, builder in features.BUILDERS.items():
        violations = audit.causality_violations(builder, frame, hours=[1, 5, 12, 25])
        passes = not violations
        assert passes is (name in features.EXPECTED_CAUSAL), (
            f"{name} is {'causal' if passes else 'non-causal'} but EXPECTED_CAUSAL says otherwise"
        )


def test_leaky_zscore_handles_a_constant_vital():
    frame = make_record(n_hours=10, onset_hour=None, seed=1)
    frame["HR"] = 70.0
    out = features.leaky_stay_zscore_features(frame, vitals=("HR",))
    assert out["HR_stay_z"].isna().all()
