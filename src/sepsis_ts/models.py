"""The M2 baselines and the rule for choosing between their variants.

Three models, chosen so that each one answers a different question rather than to fill a table:

``prevalence``   predicts the training positive rate at every hour. Not a formality - at a 1.8%
                 hourly positive rate, AUPRC has a floor equal to the prevalence, and a model
                 can look respectable while beating that floor by very little.
``logreg_locf``  last observation carried forward, median imputation, explicit missingness
                 indicators, standardised, L2 logistic regression. The indicators are the point:
                 *that* a variable was measured is a decision somebody made about the patient,
                 and on this dataset it is often worth more than the value.
``hist_gb``      histogram gradient boosting, consuming ``NaN`` natively. No imputation at all,
                 so the comparison with the linear model is partly a comparison of two ways of
                 saying "not measured".

Everything that could be tuned is tuned on the validation fold of the training hospital and
nowhere else. The number of boosting iterations is selected from a single fit with
``staged_predict_proba`` rather than by refitting the grid, which is the same selection at a
quarter of the cost.
"""

from __future__ import annotations

import dataclasses
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

MODEL_NAMES: tuple[str, ...] = ("prevalence", "logreg_locf", "hist_gb")


@dataclasses.dataclass
class Fitted:
    """A fitted model plus the record of how its hyperparameter was chosen."""

    name: str
    estimator: object
    chosen: dict[str, object]
    selection: pd.DataFrame
    n_features: int
    #: Set for ``hist_gb``: predictions are taken at this many trees, not at ``max_iter``.
    n_iterations: int | None = None

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Positive-class probability for every row of *X*."""
        if self.n_iterations is not None:
            return _staged_proba_at(self.estimator, X, self.n_iterations)
        return self.estimator.predict_proba(X)[:, 1]


def prevalence_model() -> DummyClassifier:
    """Predicts the training positive rate. ``prior`` not ``most_frequent``: the latter returns
    a hard 0 at this prevalence, which makes Brier and AUPRC meaningless rather than floored."""
    return DummyClassifier(strategy="prior")


def logreg_model(alpha: float, seed: int, max_iter: int = 400) -> Pipeline:
    """Median imputation, standardisation and L2 logistic regression, fitted in that order.

    The imputer sits inside the pipeline so its medians come from the training fold only.
    Computing them on the whole hospital first is a leak that costs nothing to avoid and is
    invisible once it is in a notebook.

    *alpha* is the regularisation strength in scikit-learn's current parameterisation, which is
    ``1/C`` in the older one - larger means more regularised. The old name is deprecated from
    1.10, which is why the dependency is pinned to that version rather than left open.

    No ``class_weight``: reweighting the classes improves nothing in a ranking metric and makes
    the output probabilities uninterpretable, and calibration is the next milestone's subject.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median", keep_empty_features=True)),
            ("scale", StandardScaler()),
            ("lr", LogisticRegression(alpha=alpha, max_iter=max_iter, random_state=seed)),
        ]
    )


def hist_gb_model(seed: int, max_iter: int, learning_rate: float, max_leaf_nodes: int) -> HistGradientBoostingClassifier:
    """Histogram gradient boosting with native ``NaN`` handling and no internal early stopping.

    ``early_stopping=False`` on purpose. The built-in version carves its validation set out of
    the training rows at random, which splits stays across the boundary and lets the model tune
    its own stopping point against hours of patients it is also fitting. The iteration count is
    chosen here instead, against the held-out patients of the validation fold.
    """
    return HistGradientBoostingClassifier(
        max_iter=max_iter,
        learning_rate=learning_rate,
        max_leaf_nodes=max_leaf_nodes,
        early_stopping=False,
        random_state=seed,
    )


def _staged_proba_at(estimator: HistGradientBoostingClassifier, X: pd.DataFrame, n: int) -> np.ndarray:
    """Positive-class probability after exactly *n* boosting iterations."""
    for i, proba in enumerate(estimator.staged_predict_proba(X), start=1):
        if i == n:
            return proba[:, 1]
    raise ValueError(f"estimator has fewer than {n} iterations")


def fit_prevalence(X_train: pd.DataFrame, y_train: np.ndarray) -> Fitted:
    model = prevalence_model()
    model.fit(X_train, y_train)
    return Fitted(
        name="prevalence",
        estimator=model,
        chosen={"train_positive_rate": float(np.mean(y_train))},
        selection=pd.DataFrame(columns=["model", "parameter", "value", "val_score"]),
        n_features=X_train.shape[1],
    )


def fit_logreg(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    alphas: Sequence[float],
    seed: int,
    score,
    max_iter: int = 400,
) -> Fitted:
    """Fit one logistic regression per *alpha* and keep the best validation score."""
    rows = []
    best: tuple[float, float, Pipeline] | None = None
    for alpha in alphas:
        model = logreg_model(alpha, seed=seed, max_iter=max_iter)
        model.fit(X_train, y_train)
        value = float(score(y_val, model.predict_proba(X_val)[:, 1]))
        rows.append({"model": "logreg_locf", "parameter": "alpha", "value": float(alpha), "val_score": value})
        if best is None or value > best[0]:
            best = (value, float(alpha), model)
    assert best is not None
    return Fitted(
        name="logreg_locf",
        estimator=best[2],
        chosen={"alpha": best[1], "val_score": best[0]},
        selection=pd.DataFrame(rows),
        n_features=X_train.shape[1],
    )


def fit_hist_gb(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    seed: int,
    max_iter: int,
    learning_rate: float,
    max_leaf_nodes: int,
    score,
    stride: int = 10,
) -> Fitted:
    """Fit once to *max_iter* and pick the iteration count on the validation fold.

    *stride* is the spacing of the iteration counts that are scored, not of the fit: scoring
    every single iteration on a six-figure validation fold costs more than the fit itself and
    the curve is smooth at this scale.
    """
    model = hist_gb_model(seed, max_iter, learning_rate, max_leaf_nodes)
    model.fit(X_train, y_train)
    rows = []
    best: tuple[float, int] | None = None
    for i, proba in enumerate(model.staged_predict_proba(X_val), start=1):
        if i % stride and i != max_iter:
            continue
        value = float(score(y_val, proba[:, 1]))
        rows.append({"model": "hist_gb", "parameter": "n_iterations", "value": i, "val_score": value})
        if best is None or value > best[0]:
            best = (value, i)
    assert best is not None
    return Fitted(
        name="hist_gb",
        estimator=model,
        chosen={
            "n_iterations": best[1],
            "max_iter": int(max_iter),
            "learning_rate": float(learning_rate),
            "max_leaf_nodes": int(max_leaf_nodes),
            "val_score": best[0],
        },
        selection=pd.DataFrame(rows),
        n_features=X_train.shape[1],
        n_iterations=best[1],
    )
