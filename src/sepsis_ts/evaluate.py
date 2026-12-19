"""Hour-level metrics, and uncertainty that respects the fact that hours are not independent.

The challenge scores a prediction at every hour of every stay, so the unit of *evaluation* is
the stay-hour. The unit of *sampling* is still the patient: a 300-hour stay contributes 300
correlated rows, and a bootstrap over rows treats them as 300 independent draws, which shrinks
every confidence interval by roughly the square root of the average stay length. Everything
here that reports an interval resamples patients and keeps their hours together.

Metrics, and why these:

``auroc``   familiar, and almost useless on its own here - at a 1.8% hourly positive rate it is
            dominated by the enormous negative class.
``auprc``   the one to read, with its floor stated next to it. The floor *is* the prevalence, so
            an AUPRC of 0.10 is a different achievement in hospital A (1.9%) than in B (1.6%).
``lift``    AUPRC divided by that floor, which is what makes the two hospitals comparable.
``brier``   a proper score, kept here because a ranking metric cannot see a model that is right
            about order and wrong about magnitude. Decomposition and recalibration are M4.
"""

from __future__ import annotations

from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

#: The default score for hyperparameter selection. Chosen before any model was fitted.
SELECTION_METRIC = average_precision_score


def hour_metrics(y: np.ndarray, proba: np.ndarray, patient_id: Sequence[str] | None = None) -> dict:
    """Hour-level metrics for one set of predictions.

    ``auprc_lift`` is ``auprc / prevalence``: 1.0 means the model has ordered the hours no better
    than a coin, whatever the raw AUPRC looks like.
    """
    y = np.asarray(y)
    proba = np.asarray(proba, dtype="float64")
    if y.shape != proba.shape:
        raise ValueError(f"shape mismatch: y {y.shape} vs proba {proba.shape}")
    prevalence = float(np.mean(y))
    out = {
        "n_rows": int(len(y)),
        "n_positive_rows": int(np.sum(y)),
        "prevalence": prevalence,
        "auroc": float(roc_auc_score(y, proba)) if 0 < prevalence < 1 else float("nan"),
        "auprc": float(average_precision_score(y, proba)) if 0 < prevalence < 1 else float("nan"),
        "brier": float(brier_score_loss(y, proba)),
    }
    out["auprc_lift"] = out["auprc"] / prevalence if prevalence else float("nan")
    if patient_id is not None:
        out["n_patients"] = int(len(set(map(str, patient_id))))
    return out


def patient_starts(patient_id: Sequence[str]) -> tuple[np.ndarray, np.ndarray]:
    """Row slices per patient, for a frame already grouped by patient.

    Returns ``(starts, lengths)``. Raises if a patient's rows are not contiguous, because a
    cluster bootstrap that quietly drops the second block of a split patient would under-report
    exactly the correlation it exists to capture.
    """
    ids = np.asarray(list(map(str, patient_id)))
    if len(ids) == 0:
        return np.empty(0, dtype="int64"), np.empty(0, dtype="int64")
    change = np.flatnonzero(ids[1:] != ids[:-1]) + 1
    starts = np.concatenate([[0], change])
    lengths = np.diff(np.concatenate([starts, [len(ids)]]))
    if len(np.unique(ids[starts])) != len(starts):
        raise ValueError("patient rows are not contiguous; sort by patient before bootstrapping")
    return starts, lengths


def cluster_bootstrap(
    y: np.ndarray,
    proba: np.ndarray,
    patient_id: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Percentile interval for *metric*, resampling patients with replacement.

    Resamples that contain no positive hour at all are skipped and counted rather than scored:
    at this prevalence a small test fold can produce one, and ``average_precision_score`` on a
    single-class resample is not a number worth averaging in.
    """
    y = np.asarray(y)
    proba = np.asarray(proba, dtype="float64")
    starts, lengths = patient_starts(patient_id)
    rng = np.random.default_rng(seed)
    values: list[float] = []
    skipped = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(starts), size=len(starts))
        rows = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in pick])
        yb = y[rows]
        if yb.min() == yb.max():
            skipped += 1
            continue
        values.append(float(metric(yb, proba[rows])))
    if not values:
        return {"n_boot": n_boot, "n_skipped": skipped, "lo": float("nan"), "hi": float("nan"), "mean": float("nan")}
    array = np.asarray(values)
    return {
        "n_boot": n_boot,
        "n_skipped": skipped,
        "mean": float(array.mean()),
        "lo": float(np.percentile(array, 2.5)),
        "hi": float(np.percentile(array, 97.5)),
    }


def cluster_bootstrap_difference(
    y: np.ndarray,
    proba_a: np.ndarray,
    proba_b: np.ndarray,
    patient_id: Sequence[str],
    metric: Callable[[np.ndarray, np.ndarray], float] = average_precision_score,
    n_boot: int = 200,
    seed: int = 0,
) -> dict:
    """Paired interval for ``metric(a) - metric(b)`` on the same resampled patients.

    Paired, not two independent intervals. The two feature sets are scored on identical rows, so
    most of the variation between resamples is shared and subtracting first removes it; comparing
    two separately-bootstrapped intervals for overlap answers a different and weaker question.
    """
    y = np.asarray(y)
    proba_a = np.asarray(proba_a, dtype="float64")
    proba_b = np.asarray(proba_b, dtype="float64")
    starts, lengths = patient_starts(patient_id)
    rng = np.random.default_rng(seed)
    diffs: list[float] = []
    skipped = 0
    for _ in range(n_boot):
        pick = rng.integers(0, len(starts), size=len(starts))
        rows = np.concatenate([np.arange(starts[i], starts[i] + lengths[i]) for i in pick])
        yb = y[rows]
        if yb.min() == yb.max():
            skipped += 1
            continue
        diffs.append(float(metric(yb, proba_a[rows])) - float(metric(yb, proba_b[rows])))
    if not diffs:
        return {"n_boot": n_boot, "n_skipped": skipped, "mean": float("nan"), "lo": float("nan"),
                "hi": float("nan"), "fraction_positive": float("nan")}
    array = np.asarray(diffs)
    return {
        "n_boot": n_boot,
        "n_skipped": skipped,
        "mean": float(array.mean()),
        "lo": float(np.percentile(array, 2.5)),
        "hi": float(np.percentile(array, 97.5)),
        "fraction_positive": float(np.mean(array > 0)),
    }


def metrics_frame(rows: Sequence[dict]) -> pd.DataFrame:
    """Collected metric dicts as a frame with a stable column order."""
    frame = pd.DataFrame(list(rows))
    leading = [c for c in ("hospital", "feature_set", "model", "fold") if c in frame.columns]
    rest = [c for c in frame.columns if c not in leading]
    return frame[leading + rest]
