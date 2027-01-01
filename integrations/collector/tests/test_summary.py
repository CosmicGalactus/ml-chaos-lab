from datetime import UTC, datetime, timedelta

import pytest
from chaoslab_collector.config import Project
from chaoslab_collector.summary import evaluate

AT = datetime(2026, 1, 31, tzinfo=UTC)
PROJECT = Project(
    project="example",
    environment="test",
    features={"value"},
    positive_class="yes",
    horizon_hours=24,
    grace_hours=1,
    min_samples=1,
    min_positives=1,
    min_coverage=0.75,
    token_env="CHAOSLAB_TOKEN_EXAMPLE",
)


def row(score, decision, truth, age=48, delay=24):
    then = AT - timedelta(hours=age)
    return (
        then,
        {
            "features": {"value": None},
            "score": score,
            "predicted_class": decision,
            "latency_ms": None,
        },
        then + timedelta(hours=delay) if truth is not None else None,
        truth,
    )


def test_metrics_use_actual_decisions_and_rank_scores():
    result = evaluate(PROJECT, [row(0.9, 0, 1), row(0.8, 1, 0), row(0.4, 1, 1)], AT)
    assert result["precision"] == result["recall"] == 0.5
    assert result["average_precision"] == pytest.approx((1 + 2 / 3) / 2)
    assert result["missing_features"] == {"value": 0}
    assert result["p95_latency_ms"] is None


def test_maturity_grace_and_invalid_timeline():
    rows = [
        row(0.7, 1, 1, age=23, delay=1),
        row(0.6, 1, None, age=24),
        row(0.5, 1, None, age=25),
        row(0.4, 1, 1, delay=26),
        row(0.3, 0, 0, delay=-1),
    ]
    result = evaluate(PROJECT, rows, AT)
    assert result["pending"] == result["waiting_in_grace"] == result["late_labels"] == 1
    assert result["overdue"] == 2 and result["timeline_errors"] == 1
    assert result["coverage"] == 0.25
    assert result["unavailable"]["recall"] == "insufficient_coverage"


def test_no_false_zero_when_metrics_undefined():
    result = evaluate(PROJECT, [], AT)
    assert result["coverage"] is None and result["recall"] is None
    result = evaluate(PROJECT, [row(0.2, 0, 0), row(0.3, 0, 1)], AT)
    assert result["precision"] is None and result["recall"] == 0
    assert result["unavailable"] == {"precision": "no_predicted_positives"}
