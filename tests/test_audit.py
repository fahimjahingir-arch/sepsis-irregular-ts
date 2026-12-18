import numpy as np
import pandas as pd
import pytest

from conftest import make_cohort, make_record
from sepsis_ts import audit, features, loader, schema


def test_label_audit_on_clean_cohort(cohort):
    report = audit.label_audit(cohort)
    assert report["n_stays"] == 5
    assert report["n_latch_breaks"] == 0
    assert report["n_nonbinary"] == 0
    assert report["n_missing_label"] == 0
    assert report["n_hours"] == len(cohort)
    assert 0 < report["hour_positive_rate"] < 1


def test_label_audit_catches_a_latch_break(cohort):
    broken = cohort.copy()
    mask = (broken["patient_id"] == "p000001") & (broken["ICULOS"] == 25)
    broken.loc[mask, schema.LABEL] = 0.0
    report = audit.label_audit(broken)
    assert report["n_latch_breaks"] == 1


def test_onset_table(cohort):
    stays = loader.stay_summary(cohort)
    frame = audit.onset_table(stays)
    assert list(frame["hospital"]) == ["A", "B"]
    a = frame[frame["hospital"] == "A"].iloc[0]
    assert a["n_stays"] == 3
    assert a["n_positive_stays"] == 2
    assert a["n_onset_at_hour_1"] == 1
    assert a["n_starts_late"] == 0


def test_onset_table_handles_a_hospital_with_no_positives():
    cohort = make_cohort([("A", "p1", {"n_hours": 10, "onset_hour": None, "seed": 1})])
    stays = loader.stay_summary(cohort)
    frame = audit.onset_table(stays)
    assert frame.iloc[0]["n_positive_stays"] == 0
    assert np.isnan(frame.iloc[0]["median_onset_hour"])


def test_truncation_audit_detects_a_fixed_offset():
    """If every septic stay ends a fixed number of hours after onset, say so."""
    specs = [
        ("A", f"p{i}", {"n_hours": 20 + i, "onset_hour": 20 + i - 5, "seed": i})
        for i in range(6)
    ]
    stays = loader.stay_summary(make_cohort(specs))
    frame = audit.truncation_audit(stays)
    assert len(frame) == 1
    assert frame.iloc[0]["hours_after_onset"] == 5
    assert frame.iloc[0]["fraction"] == 1.0


def test_truncation_audit_uses_the_hour_index_not_the_row_count():
    """A record starting at ICULOS 4 must not be reported as three hours shorter after onset.

    This is the bug the first version had: ``n_hours`` is a row count and ``onset_hour`` is an
    hour index, and subtracting one from the other is off by ``first_hour - 1``. Two stays that
    differ only in where their hour index starts must land in the same bin.
    """
    specs = [
        ("A", "p1", {"n_hours": 20, "onset_hour": 15, "first_hour": 1, "seed": 1}),
        ("A", "p2", {"n_hours": 20, "onset_hour": 18, "first_hour": 4, "seed": 2}),
    ]
    stays = loader.stay_summary(make_cohort(specs))
    assert list(stays["first_hour"]) == [1.0, 4.0]
    assert list(stays["last_hour"]) == [20.0, 23.0]
    frame = audit.truncation_audit(stays)
    assert len(frame) == 1
    assert frame.iloc[0]["hours_after_onset"] == 5
    assert frame.iloc[0]["n_stays"] == 2


def test_onset_table_counts_late_starting_records():
    specs = [
        ("A", "p1", {"n_hours": 10, "onset_hour": None, "first_hour": 1, "seed": 1}),
        ("A", "p2", {"n_hours": 10, "onset_hour": None, "first_hour": 7, "seed": 2}),
    ]
    frame = audit.onset_table(loader.stay_summary(make_cohort(specs)))
    assert frame.iloc[0]["n_starts_late"] == 1
    assert frame.iloc[0]["max_first_hour"] == 7.0


def test_truncation_audit_with_no_positives():
    stays = loader.stay_summary(make_cohort([("A", "p1", {"n_hours": 8, "seed": 1})]))
    frame = audit.truncation_audit(stays)
    assert len(frame) == 0
    assert list(frame.columns) == ["hours_after_onset", "n_stays", "fraction"]


def test_hospital_signature_flags_a_system_only_column(cohort):
    frame = audit.hospital_signature(cohort, columns=("HR", "Unit1"))
    unit1 = frame[frame["variable"] == "Unit1"].iloc[0]
    # The fixture gives hospital B no unit columns at all, which is the real dataset's
    # behaviour and the thing that would quietly distort a transfer experiment.
    assert bool(unit1["separates"]) is True
    assert unit1["stay_fraction_A"] == 1.0
    assert unit1["stay_fraction_B"] == 0.0
    hr = frame[frame["variable"] == "HR"].iloc[0]
    assert bool(hr["separates"]) is False


# --- the causality audit -------------------------------------------------------------


def test_causal_builder_passes_the_audit():
    frame = make_record(n_hours=30, onset_hour=18, labs_every=7, seed=3)
    violations = audit.causality_violations(features.causal_features, frame)
    assert violations == []


def test_stay_zscore_builder_is_caught():
    frame = make_record(n_hours=30, onset_hour=18, seed=3)
    violations = audit.causality_violations(features.leaky_stay_zscore_features, frame)
    assert violations, "a whole-stay normalisation must be reported as non-causal"
    # The first hour is already wrong, which is the signature of a whole-stay statistic.
    assert min(v.hour for v in violations) == 1
    assert any("_stay_z" in v.column for v in violations)


def test_backfill_builder_is_caught_on_a_late_first_observation():
    """Backward fill only shows itself where a variable's first value arrives late."""
    frame = make_record(n_hours=20, onset_hour=None, seed=4)
    frame["HR"] = np.nan
    frame.loc[9, "HR"] = 88.0
    violations = audit.causality_violations(features.leaky_backfill_features, frame)
    assert any(v.column == "HR_bfilled" for v in violations)
    assert all(v.hour <= 10 for v in violations if v.column == "HR_bfilled")


def test_backfill_looks_innocent_when_hour_one_is_observed():
    """The same leak is invisible on a variable measured from the first hour.

    This is why the audit samples columns as well as hours: a builder that passes on vitals
    can still be leaking on the labs.
    """
    frame = make_record(n_hours=20, onset_hour=None, vitals_every=1, seed=4)
    violations = audit.causality_violations(
        lambda f: features.leaky_backfill_features(f, vitals=("HR",)), frame
    )
    assert violations == []


def test_causality_violation_difference():
    v = audit.CausalityViolation(hour=3, column="x", full_value=1.0, truncated_value=0.5)
    assert v.difference == pytest.approx(0.5)
    assert audit.CausalityViolation(3, "x", np.nan, np.nan).difference == 0.0
    assert np.isinf(audit.CausalityViolation(3, "x", 1.0, np.nan).difference)


def test_causality_violations_rejects_misaligned_builder():
    frame = make_record(n_hours=10)
    with pytest.raises(ValueError, match="row-aligned"):
        audit.causality_violations(lambda f: pd.DataFrame({"a": [1.0]}), frame)


def test_causality_violations_rejects_out_of_range_hours():
    frame = make_record(n_hours=10)
    with pytest.raises(ValueError, match="outside stay"):
        audit.causality_violations(features.causal_features, frame, hours=[11])
    with pytest.raises(ValueError, match="outside stay"):
        audit.causality_violations(features.causal_features, frame, hours=[0])


def test_causality_violations_accepts_an_hour_sample():
    frame = make_record(n_hours=40, onset_hour=25, seed=5)
    assert audit.causality_violations(features.causal_features, frame, hours=[1, 10, 40]) == []


def test_violations_frame_has_columns_when_empty():
    frame = audit.violations_frame([])
    assert list(frame.columns) == ["hour", "column", "full_value", "truncated_value"]
