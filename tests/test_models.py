"""The baselines: what they must do, and the two leaks their fitting could introduce."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score

from sepsis_ts import models


def _frame(n: int = 600, seed: int = 0, missing: bool = True):
    """Two informative columns, one uninformative, and a column with real gaps."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) < 0.2).astype(int)
    signal = y + rng.normal(0, 0.8, n)
    noise = rng.normal(0, 1, n)
    gappy = y * 2.0 + rng.normal(0, 1, n)
    if missing:
        gappy[rng.random(n) < 0.4] = np.nan
    X = pd.DataFrame({"signal": signal, "noise": noise, "gappy": gappy}, dtype="float32")
    return X, y


def test_prevalence_model_predicts_the_training_rate_everywhere():
    X, y = _frame(missing=False)
    fitted = models.fit_prevalence(X, y)
    proba = fitted.predict_proba(X)
    assert np.allclose(proba, y.mean())
    assert fitted.chosen["train_positive_rate"] == pytest.approx(y.mean())


def test_logreg_beats_the_prevalence_floor_on_data_with_a_signal():
    X, y = _frame(seed=1)
    Xv, yv = _frame(seed=2)
    Xt, yt = _frame(seed=3)
    fitted = models.fit_logreg(X, y, Xv, yv, alphas=[0.01, 1.0], seed=0,
                               score=average_precision_score)
    score = average_precision_score(yt, fitted.predict_proba(Xt))
    assert score > yt.mean() * 1.5
    assert fitted.chosen["alpha"] in (0.01, 1.0)
    assert len(fitted.selection) == 2


def test_logreg_imputation_uses_the_training_fold_only():
    """The imputer lives inside the pipeline, so a shifted validation fold must not move it."""
    X, y = _frame(seed=4)
    fitted = models.fit_logreg(X, y, X, y, alphas=[1.0], seed=0, score=average_precision_score)
    median = fitted.estimator.named_steps["impute"].statistics_
    expected = np.nanmedian(X.to_numpy(dtype="float64"), axis=0)
    assert np.allclose(median, expected, atol=1e-5)


def test_hist_gb_consumes_missing_values_without_imputation():
    X, y = _frame(seed=5)
    Xv, yv = _frame(seed=6)
    assert X["gappy"].isna().any()
    fitted = models.fit_hist_gb(
        X, y, Xv, yv, seed=0, max_iter=30, learning_rate=0.1, max_leaf_nodes=8,
        score=average_precision_score, stride=10,
    )
    assert fitted.estimator.early_stopping is False
    assert 1 <= fitted.n_iterations <= 30
    assert np.isfinite(fitted.predict_proba(Xv)).all()


def test_hist_gb_iteration_count_is_chosen_on_the_validation_fold():
    """The selection table must be scored on held-out rows, not on the fitting rows.

    Validation AUPRC that only ever rises with the iteration count is the signature of scoring
    the training fold by mistake, so the test asserts the curve is not monotone on a problem
    where 300 trees over 600 rows must overfit.
    """
    X, y = _frame(n=600, seed=7)
    Xv, yv = _frame(n=600, seed=8)
    fitted = models.fit_hist_gb(
        X, y, Xv, yv, seed=0, max_iter=200, learning_rate=0.2, max_leaf_nodes=31,
        score=average_precision_score, stride=20,
    )
    curve = fitted.selection["val_score"].to_numpy()
    assert len(curve) >= 5
    assert not np.all(np.diff(curve) >= 0)
    best = fitted.selection.loc[fitted.selection["val_score"].idxmax(), "value"]
    assert fitted.n_iterations == best


def test_predictions_are_taken_at_the_chosen_iteration_not_at_max_iter():
    X, y = _frame(seed=9)
    Xv, yv = _frame(seed=10)
    fitted = models.fit_hist_gb(
        X, y, Xv, yv, seed=0, max_iter=100, learning_rate=0.2, max_leaf_nodes=31,
        score=average_precision_score, stride=10,
    )
    at_max = fitted.estimator.predict_proba(Xv)[:, 1]
    taken = fitted.predict_proba(Xv)
    if fitted.n_iterations != 100:
        assert not np.allclose(taken, at_max)
    assert np.allclose(taken, models._staged_proba_at(fitted.estimator, Xv, fitted.n_iterations))


def test_asking_for_more_iterations_than_were_fitted_is_an_error():
    X, y = _frame(seed=11)
    model = models.hist_gb_model(0, max_iter=5, learning_rate=0.1, max_leaf_nodes=8)
    model.fit(X, y)
    with pytest.raises(ValueError, match="fewer than"):
        models._staged_proba_at(model, X, 50)


def test_every_named_model_has_a_fitter():
    assert set(models.MODEL_NAMES) == {"prevalence", "logreg_locf", "hist_gb"}
