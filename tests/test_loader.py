import numpy as np
import pandas as pd
import pytest

from conftest import make_record
from sepsis_ts import loader, schema


def test_read_record_round_trip(raw_dir):
    path = raw_dir / "training_setA" / "p000001.psv"
    frame = loader.read_record(path)
    assert tuple(frame.columns) == schema.COLUMNS
    assert len(frame) == 20
    assert loader.patient_id(path) == "p000001"


def test_read_record_rejects_reordered_header(tmp_path):
    frame = make_record(n_hours=5)
    swapped = frame[[*schema.COLUMNS[1:], schema.COLUMNS[0]]]
    path = tmp_path / "p999999.psv"
    swapped.to_csv(path, sep="|", index=False, na_rep="NaN", lineterminator="\n")
    with pytest.raises(ValueError, match="unexpected header"):
        loader.read_record(path)


def test_record_paths_sorted_and_validated(raw_dir):
    paths = loader.record_paths(raw_dir, "A")
    assert [p.stem for p in paths] == ["p000001", "p000002"]
    with pytest.raises(ValueError):
        loader.record_paths(raw_dir, "C")


def test_clean_record_has_no_issues():
    frame = make_record(n_hours=24, onset_hour=10)
    assert loader.validate_record(frame, "p1") == []


def test_detects_label_latch_break():
    frame = make_record(n_hours=10, onset_hour=4)
    frame.loc[7, schema.LABEL] = 0.0
    kinds = {i.kind for i in loader.validate_record(frame, "p1")}
    assert "label_not_monotone" in kinds


def test_detects_non_consecutive_hours():
    frame = make_record(n_hours=10, onset_hour=None)
    frame.loc[5, "ICULOS"] = 99.0
    kinds = {i.kind for i in loader.validate_record(frame, "p1")}
    assert "iculos_not_consecutive" in kinds


def test_detects_hour_index_not_starting_at_one():
    frame = make_record(n_hours=6, onset_hour=None)
    frame["ICULOS"] = frame["ICULOS"] + 4
    kinds = {i.kind for i in loader.validate_record(frame, "p1")}
    assert "iculos_not_from_one" in kinds


def test_detects_varying_stay_constant():
    frame = make_record(n_hours=8, onset_hour=None)
    frame.loc[3, "Age"] = 99.0
    issues = loader.validate_record(frame, "p1")
    assert any(i.kind == "stay_constant_varies" and "Age" in i.detail for i in issues)


def test_detects_all_features_missing():
    frame = make_record(n_hours=6, onset_hour=None)
    frame[list(schema.VITALS) + list(schema.LABS)] = np.nan
    kinds = {i.kind for i in loader.validate_record(frame, "p1")}
    assert "all_features_missing" in kinds


def test_detects_non_binary_label():
    frame = make_record(n_hours=6, onset_hour=None)
    frame.loc[2, schema.LABEL] = 2.0
    kinds = {i.kind for i in loader.validate_record(frame, "p1")}
    assert "label_not_binary" in kinds


def test_empty_record_short_circuits():
    frame = make_record(n_hours=1).iloc[0:0]
    issues = loader.validate_record(frame, "p1")
    assert [i.kind for i in issues] == ["empty"]


def test_issue_kinds_is_closed_set():
    """Every kind the validator can emit must be declared, so callers can group on it."""
    frames = [
        make_record(n_hours=10, onset_hour=4),
        make_record(n_hours=10, onset_hour=None),
    ]
    frames[0].loc[7, schema.LABEL] = 0.0
    frames[1].loc[5, "ICULOS"] = 99.0
    kinds = set()
    for i, frame in enumerate(frames):
        kinds |= {issue.kind for issue in loader.validate_record(frame, f"p{i}")}
    assert kinds <= set(loader.ISSUE_KINDS)


def test_build_cohort(raw_dir):
    cohort, issues = loader.build_cohort(raw_dir)
    assert issues == []
    assert list(cohort.columns)[:2] == ["hospital", "patient_id"]
    assert len(cohort) == 20 + 14 + 18
    assert set(cohort["hospital"].astype(str)) == {"A", "B"}
    assert cohort.groupby(["hospital", "patient_id"], observed=True).ngroups == 3


def test_build_cohort_limit_and_missing_dir(raw_dir, tmp_path):
    cohort, _ = loader.build_cohort(raw_dir, hospitals=("A",), limit=1)
    assert set(cohort["patient_id"]) == {"p000001"}
    with pytest.raises(FileNotFoundError):
        loader.build_cohort(tmp_path / "nowhere", hospitals=("A",))


def test_stay_summary(cohort):
    stays = loader.stay_summary(cohort)
    assert len(stays) == 5
    row = stays[stays["patient_id"] == "p000001"].iloc[0]
    assert row["n_hours"] == 30
    assert row["first_hour"] == 1
    assert row["last_hour"] == 30
    assert row["any_sepsis"] == 1
    assert row["onset_hour"] == 20
    never = stays[stays["patient_id"] == "p000002"].iloc[0]
    assert never["any_sepsis"] == 0
    assert pd.isna(never["onset_hour"])


def test_stay_summary_onset_at_first_hour(cohort):
    stays = loader.stay_summary(cohort)
    row = stays[stays["patient_id"] == "p000003"].iloc[0]
    assert row["onset_hour"] == 1


def test_cohort_parquet_round_trip(cohort, tmp_path):
    path = loader.write_cohort(cohort, tmp_path / "cohort.parquet")
    back = loader.read_cohort(path)
    assert len(back) == len(cohort)
    assert list(back.columns) == list(cohort.columns)
    pd.testing.assert_series_equal(
        back["HR"].reset_index(drop=True), cohort["HR"].reset_index(drop=True)
    )


def test_read_cohort_rejects_wrong_table(tmp_path):
    path = tmp_path / "not_a_cohort.parquet"
    pd.DataFrame({"a": [1]}).to_parquet(path)
    with pytest.raises(ValueError, match="missing columns"):
        loader.read_cohort(path)


def test_issues_frame_has_columns_when_empty():
    frame = loader.issues_frame([])
    assert list(frame.columns) == ["patient_id", "kind", "detail"]
    assert len(frame) == 0
