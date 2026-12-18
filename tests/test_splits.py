import numpy as np
import pandas as pd
import pytest

from sepsis_ts import loader, splits


def _patients(n=200, positive_rate=0.1, seed=0):
    rng = np.random.default_rng(seed)
    ids = [f"p{i:06d}" for i in range(n)]
    labels = (rng.random(n) < positive_rate).astype(int).tolist()
    return ids, labels


def test_split_is_a_partition():
    ids, labels = _patients()
    assignment = splits.stratified_patient_split(ids, labels, seed=0)
    assert set(assignment) == set(ids)
    assert set(assignment.values()) == set(splits.FOLDS)


def test_split_is_deterministic_in_the_seed():
    ids, labels = _patients()
    a = splits.stratified_patient_split(ids, labels, seed=3)
    b = splits.stratified_patient_split(ids, labels, seed=3)
    c = splits.stratified_patient_split(ids, labels, seed=4)
    assert a == b
    assert splits.assignment_digest(a) == splits.assignment_digest(b)
    assert a != c


def test_stratification_keeps_positive_rate_close():
    ids, labels = _patients(n=1000, positive_rate=0.07, seed=1)
    assignment = splits.stratified_patient_split(ids, labels, seed=1)
    frame = pd.DataFrame({"patient_id": ids, "label": labels})
    frame["fold"] = frame["patient_id"].map(assignment)
    overall = frame["label"].mean()
    for _, block in frame.groupby("fold"):
        # Within one patient of the overall rate: the strata are cut at the same fractions.
        assert abs(block["label"].mean() - overall) < 1.5 / len(block)


def test_fractions_are_respected():
    ids, labels = _patients(n=1000, positive_rate=0.07, seed=2)
    assignment = splits.stratified_patient_split(
        ids, labels, seed=2, fractions={"train": 0.5, "val": 0.25, "test": 0.25}
    )
    counts = pd.Series(list(assignment.values())).value_counts()
    assert abs(counts["train"] / 1000 - 0.5) < 0.01
    assert abs(counts["val"] / 1000 - 0.25) < 0.01


def test_rejects_bad_arguments():
    ids, labels = _patients(n=10)
    with pytest.raises(ValueError, match="same length"):
        splits.stratified_patient_split(ids, labels[:-1], seed=0)
    with pytest.raises(ValueError, match="unique"):
        splits.stratified_patient_split(ids[:-1] + [ids[0]], labels, seed=0)
    with pytest.raises(ValueError, match="sum to 1"):
        splits.stratified_patient_split(
            ids, labels, seed=0, fractions={"train": 0.5, "val": 0.2, "test": 0.2}
        )
    with pytest.raises(ValueError, match="exactly"):
        splits.stratified_patient_split(ids, labels, seed=0, fractions={"train": 1.0})


def test_tiny_strata_still_sum_to_the_stratum_size():
    """A stratum of one or two patients must not lose or duplicate anyone to rounding."""
    for n_positive in (1, 2, 3):
        ids = [f"p{i}" for i in range(20)]
        labels = [1] * n_positive + [0] * (20 - n_positive)
        assignment = splits.stratified_patient_split(ids, labels, seed=0)
        assert len(assignment) == 20


def test_transfer_split(cohort):
    stays = loader.stay_summary(cohort)
    assignment = splits.transfer_split(stays, train_hospital="A")
    a_ids = set(stays.loc[stays["hospital"].astype(str) == "A", "patient_id"].astype(str))
    assert {assignment[p] for p in a_ids} == {"train"}
    b_ids = set(stays["patient_id"].astype(str)) - a_ids
    assert {assignment[p] for p in b_ids} == {"test"}
    assert "val" not in set(assignment.values())
    with pytest.raises(ValueError):
        splits.transfer_split(stays, train_hospital="Z")


def test_split_summary_and_checks(cohort):
    stays = loader.stay_summary(cohort)
    assignment = splits.transfer_split(stays, train_hospital="A")
    summary = splits.split_summary(assignment, stays)
    assert set(summary["fold"]) == {"train", "test"}
    assert summary["n_patients"].sum() == len(stays)
    assert summary["n_hours"].sum() == len(cohort)
    assert splits.check_disjoint(assignment, stays) == []


def test_check_disjoint_reports_unassigned_and_unknown(cohort):
    stays = loader.stay_summary(cohort)
    assignment = splits.transfer_split(stays, train_hospital="A")
    dropped = dict(assignment)
    dropped.pop("p000001")
    problems = splits.check_disjoint(dropped, stays)
    assert any("unassigned" in p for p in problems)
    extra = dict(assignment)
    extra["p999999"] = "train"
    problems = splits.check_disjoint(extra, stays)
    assert any("not in cohort" in p for p in problems)


def test_split_summary_rejects_incomplete_assignment(cohort):
    stays = loader.stay_summary(cohort)
    assignment = splits.transfer_split(stays, train_hospital="A")
    assignment.pop("p000002")
    with pytest.raises(ValueError, match="no fold"):
        splits.split_summary(assignment, stays)


def test_split_file_round_trip(tmp_path):
    ids, labels = _patients(n=50)
    assignment = splits.stratified_patient_split(ids, labels, seed=0)
    path = splits.write_split(assignment, tmp_path / "split.csv")
    assert splits.read_split(path) == assignment
    # Sorted on disk, so two runs of the same seed produce identical bytes.
    text = path.read_text()
    body = [line.split(",")[0] for line in text.strip().split("\n")[1:]]
    assert body == sorted(body)


def test_read_split_rejects_other_csvs(tmp_path):
    path = tmp_path / "other.csv"
    pd.DataFrame({"a": [1], "b": [2]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="not a split file"):
        splits.read_split(path)
