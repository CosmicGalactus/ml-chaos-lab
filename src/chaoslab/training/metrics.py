"""Scores that make sense when fraud is rare.

Accuracy is useless here: calling everything "not fraud" would be over 99% accurate.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score


def _days(ts: pd.Series) -> int:
    return ts.dt.normalize().nunique()


def pick_threshold(scores: np.ndarray, ts: pd.Series, alerts_per_day: float) -> float:
    """Lowest threshold whose alerts fit the budget that a review team could handle."""
    return threshold_for(scores, int(alerts_per_day * _days(ts)))


def threshold_for(scores: np.ndarray, budget: int) -> float:
    """Lowest threshold with at most so many alerts."""
    ranked = np.sort(scores)[::-1]
    if budget >= len(ranked):
        return float(ranked[-1])
    above = ranked[ranked > ranked[budget]]  # strictly above, so ties cannot overspend
    return float(above[-1]) if len(above) else float(np.nextafter(ranked[0], np.inf))


def evaluate(y: np.ndarray, scores: np.ndarray, alerts: np.ndarray, ts: pd.Series) -> dict:
    """Used on the offline blocks and on live purchases, so both mean the same thing."""
    y = np.asarray(y)
    caught = int((alerts & (y == 1)).sum())
    return {
        "pr_auc": float(average_precision_score(y, scores)),
        "recall": caught / max(int(y.sum()), 1),
        "precision": caught / max(int(alerts.sum()), 1),
        "alerts_per_day": float(alerts.sum() / _days(ts)),
        "fraud_rate": float(y.mean()),  # the PR-AUC of random guessing
    }
