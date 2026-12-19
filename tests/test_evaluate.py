"""Metrics, and the bootstrap that treats a patient rather than an hour as the sampling unit."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.metrics import average_precision_score

from sepsis_ts import evaluate


def _toy(n_patients: int = 40, hours: int = 10, seed: int = 0):
    """Patients whose hours are contiguous, with a signal a model can partly see."""
    rng = np.random.default_rng(seed)
    pid, y, score = [], [], []
    for i in range(n_patients):
        positive = int(i % 5 == 0)
        for _ in range(hours):
            pid.append(f"p{i:03d}")
            y.append(positive)
            score.append(rng.normal(0.6 if positive else 0.4, 0.15))
    return np.asarray(y), np.clip(np.asarray(score), 0, 1), pid


def test_auprc_lift_is_auprc_over_the_prevalence_floor():
    y, proba, pid = _toy()
    out = evaluate.hour_metrics(y, proba, pid)
    assert out["n_rows"] == 400
    assert out["n_patients"] == 40
    assert out["prevalence"] == pytest.approx(0.2)
    assert out["auprc_lift"] == pytest.approx(out["auprc"] / out["prevalence"])
    assert out["auprc"] > out["prevalence"]


def test_a_random_score_lands_near_a_lift_of_one():
    rng = np.random.default_rng(3)
    y = (rng.random(20000) < 0.02).astype(int)
    out = evaluate.hour_metrics(y, rng.random(20000))
    assert out["auprc_lift"] == pytest.approx(1.0, abs=0.25)
    assert out["auroc"] == pytest.approx(0.5, abs=0.03)


def test_metrics_reject_mismatched_shapes():
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate.hour_metrics(np.zeros(5), np.zeros(4))


def test_a_single_class_fold_gives_nan_rankings_rather_than_an_exception():
    out = evaluate.hour_metrics(np.zeros(10, dtype=int), np.full(10, 0.1))
    assert np.isnan(out["auroc"]) and np.isnan(out["auprc"])
    assert out["brier"] == pytest.approx(0.01)


def test_patient_starts_slices_contiguous_blocks():
    starts, lengths = evaluate.patient_starts(["a", "a", "b", "c", "c", "c"])
    assert starts.tolist() == [0, 2, 3]
    assert lengths.tolist() == [2, 1, 3]


def test_patient_starts_refuses_interleaved_rows():
    with pytest.raises(ValueError, match="not contiguous"):
        evaluate.patient_starts(["a", "b", "a"])


def test_empty_input_is_an_empty_slicing_not_a_crash():
    starts, lengths = evaluate.patient_starts([])
    assert len(starts) == 0 and len(lengths) == 0


def test_clustered_interval_is_wider_than_one_that_ignores_the_clustering():
    """The point of the whole module: hours within a stay are not independent draws.

    Resampling rows pretends each of a stay's hours is its own patient, which narrows the
    interval by roughly the square root of the stay length. Here the hours of a patient are
    perfectly correlated, so the effect is as large as it can be and the comparison is not
    sensitive to the seed.
    """
    y, proba, pid = _toy(n_patients=40, hours=12, seed=1)
    clustered = evaluate.cluster_bootstrap(y, proba, pid, n_boot=200, seed=0)

    rng = np.random.default_rng(0)
    row_widths = []
    for _ in range(200):
        rows = rng.integers(0, len(y), size=len(y))
        if y[rows].min() == y[rows].max():
            continue
        row_widths.append(average_precision_score(y[rows], proba[rows]))
    naive = np.percentile(row_widths, 97.5) - np.percentile(row_widths, 2.5)
    assert (clustered["hi"] - clustered["lo"]) > 1.5 * naive


def test_a_paired_difference_is_centred_on_zero_for_identical_predictions():
    y, proba, pid = _toy()
    out = evaluate.cluster_bootstrap_difference(y, proba, proba, pid, n_boot=50, seed=0)
    assert out["mean"] == 0.0
    assert out["lo"] == out["hi"] == 0.0
    assert out["fraction_positive"] == 0.0


def test_a_paired_difference_detects_a_better_score():
    y, proba, pid = _toy()
    worse = np.full_like(proba, 0.5)
    out = evaluate.cluster_bootstrap_difference(y, proba, worse, pid, n_boot=100, seed=0)
    assert out["mean"] > 0
    assert out["lo"] > 0
    assert out["fraction_positive"] == 1.0


def test_resamples_with_no_positive_hour_are_counted_not_scored():
    y = np.array([0] * 18 + [1, 1])
    pid = [f"p{i}" for i in range(10) for _ in range(2)]
    out = evaluate.cluster_bootstrap(y, np.linspace(0, 1, 20), pid, n_boot=60, seed=0)
    assert out["n_skipped"] > 0
    assert out["n_skipped"] < out["n_boot"]
    assert np.isfinite(out["mean"])


def test_metrics_frame_puts_the_grouping_columns_first():
    frame = evaluate.metrics_frame(
        [{"auprc": 0.1, "model": "m", "hospital": "A", "feature_set": "all", "fold": "test"}]
    )
    assert list(frame.columns)[:4] == ["hospital", "feature_set", "model", "fold"]
