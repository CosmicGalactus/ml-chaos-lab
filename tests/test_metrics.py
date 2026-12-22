import numpy as np
import pandas as pd
import pytest

from chaoslab.training.metrics import evaluate, pick_threshold

TWO_DAYS = pd.Series(pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-02", "2020-01-02"]))
TWO_DAYS_OF_THREE = pd.Series(pd.to_datetime(["2020-01-01"] * 3 + ["2020-01-02"] * 3))


def test_threshold_spends_the_daily_alert_budget_on_the_highest_scores():
    scores = np.array([0.9, 0.1, 0.8, 0.3])
    threshold = pick_threshold(scores, TWO_DAYS, alerts_per_day=1)
    assert (scores >= threshold).tolist() == [True, False, True, False]


def test_tied_scores_never_exceed_the_budget():
    scores = np.array([0.9, 0.5, 0.5, 0.5])
    threshold = pick_threshold(scores, TWO_DAYS, alerts_per_day=1)
    assert (scores >= threshold).sum() == 1


def test_evaluate_reports_what_the_alert_team_would_see():
    result = evaluate(
        y=np.array([1, 0, 0, 1, 1, 0]), scores=np.array([0.9, 0.8, 0.2, 0.1, 0.05, 0.01]),
        alerts=np.array([True, True, False, False, False, False]), ts=TWO_DAYS_OF_THREE,
    )
    assert result["recall"] == pytest.approx(1 / 3)
    assert result["precision"] == 0.5
    assert result["alerts_per_day"] == 1.0
    assert result["fraud_rate"] == 0.5
    assert result["pr_auc"] == pytest.approx((1 / 1 + 2 / 4 + 3 / 5) / 3)
