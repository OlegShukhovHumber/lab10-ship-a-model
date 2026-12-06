"""Build, fit and score models.

The choice is made on average precision (the area under the precision-recall
curve). About one row in four is positive, so accuracy flatters a model that
always says "no"; average precision does not, and it does not depend on the
warning threshold.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .config import Config

SELECTION_METRIC = "average_precision"


def build_model(cfg: Config):
    if cfg.model_type == "logreg":
        return Pipeline(
            [
                ("scale", StandardScaler()),
                (
                    "model",
                    LogisticRegression(
                        C=cfg.logreg_c, max_iter=2000, random_state=cfg.seed
                    ),
                ),
            ]
        )
    return RandomForestClassifier(
        n_estimators=cfg.forest_n_estimators,
        max_depth=cfg.forest_max_depth,
        min_samples_leaf=cfg.forest_min_samples_leaf,
        random_state=cfg.seed,
        n_jobs=1,
    )


def build_baseline():
    """Always answers the most common label ("does not run empty")."""
    return DummyClassifier(strategy="most_frequent")


def fit(model, X, y):
    return model.fit(X, y)


def positive_proba(model, X) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def score(y_true, proba, threshold: float) -> dict[str, Any]:
    """Threshold-free scores plus the counts at the warning threshold."""
    y_true = np.asarray(y_true)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "average_precision": round(float(average_precision_score(y_true, proba)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, proba)), 4),
        "brier": round(float(brier_score_loss(y_true, proba)), 4),
        "accuracy": round(float(accuracy_score(y_true, pred)), 4),
        "recall": round(float(recall_score(y_true, pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_true, pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, pred, zero_division=0)), 4),
        "threshold": threshold,
        "tp": int(tp),
        "fp": int(fp),
        "fn": int(fn),
        "tn": int(tn),
    }


def threshold_for_recall(y_true, proba, target_recall: float) -> float:
    """The highest threshold (2 decimals) whose recall is at least the target."""
    y_true = np.asarray(y_true)
    for t in np.round(np.arange(0.99, 0.0, -0.01), 2):
        if recall_score(y_true, (proba >= t).astype(int)) >= target_recall:
            return float(t)
    return 0.01


def bootstrap_ap_difference(
    y_true, proba_a, proba_b, seed: int, n: int = 1000
) -> tuple[float, float]:
    """95% interval of AP(a) - AP(b), resampling the same rows for both."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    diffs = []
    for _ in range(n):
        idx = rng.integers(0, len(y_true), len(y_true))
        if y_true[idx].sum() == 0:
            continue
        diffs.append(
            average_precision_score(y_true[idx], proba_a[idx])
            - average_precision_score(y_true[idx], proba_b[idx])
        )
    low, high = np.percentile(diffs, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)
