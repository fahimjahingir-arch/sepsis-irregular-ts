"""The design matrix, the availability rule and the two feature sets."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sepsis_ts import dataset, schema

from conftest import make_cohort


def _availability(rows: list[dict]) -> pd.DataFrame:
    frame = pd.DataFrame(rows)
    frame["min_hour_fraction"] = frame[["hour_fraction_A", "hour_fraction_B"]].min(axis=1)
    frame["max_hour_fraction"] = frame[["hour_fraction_A", "hour_fraction_B"]].max(axis=1)
    frame["ratio"] = np.where(
        frame["min_hour_fraction"] == 0,
        np.inf,
        frame["max_hour_fraction"] / frame["min_hour_fraction"].replace(0, np.nan),
    )
    return frame


def test_availability_reports_a_rate_per_hospital(cohort):
    table = dataset.variable_availability(cohort)
    assert set(table["variable"]) == set(dataset.MEASURED + ("Unit1", "Unit2"))
    assert {"hour_fraction_A", "hour_fraction_B", "ratio"} <= set(table.columns)
    # The fixture records Unit1/Unit2 for hospital A only, which is the real asymmetry in
    # miniature: the ratio has to be infinite, not merely large.
    unit = table.set_index("variable").loc["Unit1"]
    assert unit["hour_fraction_A"] == 1.0
    assert unit["hour_fraction_B"] == 0.0
    assert np.isinf(unit["ratio"])


def test_a_variable_absent_from_one_system_gets_an_infinite_ratio_not_a_big_one():
    table = _availability(
        [
            {"variable": "EtCO2", "hour_fraction_A": 0.0, "hour_fraction_B": 0.18},
            {"variable": "HR", "hour_fraction_A": 0.90, "hour_fraction_B": 0.92},
        ]
    )
    kept, dropped = dataset.select_variables(table, min_hour_fraction=0.01, max_ratio=1e9)
    # Even with an absurdly permissive ratio, the floor removes it: the rate in A is zero.
    assert kept == ["HR"]
    assert dropped == ["EtCO2"]


def test_select_variables_applies_both_halves_of_the_rule():
    table = _availability(
        [
            {"variable": "common", "hour_fraction_A": 0.50, "hour_fraction_B": 0.55},
            {"variable": "rare_everywhere", "hour_fraction_A": 0.002, "hour_fraction_B": 0.003},
            {"variable": "convention", "hour_fraction_A": 0.10, "hour_fraction_B": 0.02},
        ]
    )
    kept, dropped = dataset.select_variables(table, min_hour_fraction=0.01, max_ratio=3.0)
    assert kept == ["common"]
    assert dropped == ["rare_everywhere", "convention"]


@pytest.mark.parametrize(
    "kwargs", [{"min_hour_fraction": 1.5, "max_ratio": 2.0}, {"min_hour_fraction": 0.1, "max_ratio": 0.5}]
)
def test_select_variables_rejects_impossible_rules(kwargs):
    table = _availability([{"variable": "x", "hour_fraction_A": 0.5, "hour_fraction_B": 0.5}])
    with pytest.raises(ValueError):
        dataset.select_variables(table, **kwargs)


def test_feature_sets_keep_the_dropped_list_and_the_rule(cohort):
    table = dataset.variable_availability(cohort)
    sets = dataset.feature_sets(table, min_hour_fraction=0.01, max_ratio=3.0)
    assert set(sets) == {"all", "shared"}
    assert len(sets["shared"].variables) <= len(sets["all"].variables)
    assert sets["all"].dropped == ()
    assert "0.01" in sets["shared"].rule
    # Unit1/Unit2 are judged by the rule like a measurement, so an asymmetric fixture must not
    # carry them into the shared set's stay-constant columns.
    assert set(sets["shared"].stay_constant) <= set(dataset.PATIENT_CONSTANT)
    assert "Unit1" in sets["all"].stay_constant


def test_design_matrix_is_row_aligned_with_its_metadata(cohort):
    sets = dataset.feature_sets(dataset.variable_availability(cohort), 0.01, 3.0)
    X, meta = dataset.design_matrix(cohort, sets["all"], window=4)
    assert len(X) == len(meta) == len(cohort)
    assert list(meta.columns) == list(dataset.META_COLUMNS)
    assert X.dtypes.unique().tolist() == [np.dtype("float32")]
    # Metadata must match the cohort row for row once both are in key order.
    expected = cohort.sort_values(["hospital", "patient_id", "ICULOS"], kind="stable")
    assert meta["patient_id"].tolist() == expected["patient_id"].astype(str).tolist()
    assert meta["hour"].tolist() == expected["ICULOS"].astype(int).tolist()
    assert meta["label"].tolist() == expected[schema.LABEL].astype(int).tolist()


def test_design_matrix_holds_only_the_feature_set_s_variables(cohort):
    sets = dataset.feature_sets(dataset.variable_availability(cohort), 0.01, 3.0)
    X_all, _ = dataset.design_matrix(cohort, sets["all"], window=4)
    X_shared, _ = dataset.design_matrix(cohort, sets["shared"], window=4)
    assert set(X_shared.columns) < set(X_all.columns)
    for variable in sets["shared"].dropped:
        assert not [c for c in X_shared.columns if c.startswith(f"{variable}_")]
        assert variable.lower() not in X_shared.columns


def test_design_matrix_leaves_unobserved_values_missing(cohort):
    """A never-observed variable must stay NaN, not become a zero that means "normal"."""
    specs = [("A", "p000001", {"n_hours": 10, "onset_hour": None, "seed": 1})]
    frame = make_cohort(specs)
    frame["Fibrinogen"] = np.nan
    fs = dataset.FeatureSet("t", ("HR", "Fibrinogen"), ("Age",), (), "test")
    X, _ = dataset.design_matrix(frame, fs, window=4)
    assert X["Fibrinogen_last"].isna().all()
    assert X["Fibrinogen_hours_since"].isna().all()
    assert (X["Fibrinogen_n_obs"] == 0).all()
    assert X["HR_last"].notna().any()


def test_indicators_are_added_only_for_columns_that_have_a_missing_value():
    X = pd.DataFrame(
        {"a": [1.0, np.nan, 3.0], "b": [1.0, 2.0, 3.0]}, dtype="float32"
    )
    out = dataset.add_missingness_indicators(X)
    assert list(out.columns) == ["a", "b", "a_isna"]
    assert out["a_isna"].tolist() == [0.0, 1.0, 0.0]


def test_indicators_on_a_complete_matrix_change_nothing():
    X = pd.DataFrame({"a": [1.0, 2.0]}, dtype="float32")
    out = dataset.add_missingness_indicators(X)
    pd.testing.assert_frame_equal(out, X)


def test_apply_split_names_the_patients_it_cannot_place(cohort):
    sets = dataset.feature_sets(dataset.variable_availability(cohort), 0.01, 3.0)
    _, meta = dataset.design_matrix(cohort, sets["all"], window=4)
    full = {pid: "train" for pid in meta["patient_id"].unique()}
    assert set(dataset.apply_split(meta, full)) == {"train"}
    partial = dict(list(full.items())[:-1])
    with pytest.raises(ValueError, match="unassigned"):
        dataset.apply_split(meta, partial)


def test_design_round_trips_through_parquet(cohort, tmp_path):
    sets = dataset.feature_sets(dataset.variable_availability(cohort), 0.01, 3.0)
    X, meta = dataset.design_matrix(cohort, sets["all"], window=4)
    path = dataset.write_design(X, meta, tmp_path / "d.parquet")
    X2, meta2 = dataset.read_design(path)
    pd.testing.assert_frame_equal(X, X2)
    pd.testing.assert_frame_equal(meta, meta2, check_dtype=False)


def test_reading_a_design_without_metadata_fails_loudly(tmp_path):
    path = tmp_path / "bad.parquet"
    pd.DataFrame({"HR_last": [1.0]}).to_parquet(path, index=False)
    with pytest.raises(ValueError, match="missing columns"):
        dataset.read_design(path)
