"""Evaluate only mature, matched predictions, using the decision actually served."""

from datetime import datetime, timedelta
from statistics import mean

from sklearn.metrics import average_precision_score

from .config import Project


def evaluate(project: Project, rows: list, at: datetime) -> dict:
    horizon = timedelta(hours=project.horizon_hours)
    grace = timedelta(hours=project.grace_hours)
    pending = overdue = waiting = inconsistent = late = 0
    truth, scores, decisions, latency = [], [], [], []
    missing = dict.fromkeys(sorted(project.features), 0)
    for occurred, event, observed, label in rows:
        for feature in missing:
            missing[feature] += feature not in event["features"]
        if event["latency_ms"] is not None:
            latency.append(event["latency_ms"])
        age = at - occurred
        if observed and observed < occurred:
            inconsistent += 1
            label = None
        if age < horizon:
            pending += 1
        elif label is not None:
            truth.append(int(label))
            scores.append(event["score"])
            decisions.append(event["predicted_class"])
            late += observed - occurred > horizon + grace
        elif age < horizon + grace:
            waiting += 1
        else:
            overdue += 1

    matched, mature = len(truth), len(rows) - pending
    positives = sum(truth)
    coverage = matched / mature if mature else None
    caught = sum(y * d for y, d in zip(truth, decisions, strict=True))
    metrics = {"precision": None, "recall": None, "average_precision": None}
    reasons = {}
    if matched < project.min_samples:
        reason = "insufficient_samples"
    elif coverage < project.min_coverage:
        reason = "insufficient_coverage"
    elif positives < project.min_positives:
        reason = "insufficient_positives"
    else:
        reason = None
    if reason:
        reasons = dict.fromkeys(metrics, reason)
    else:
        metrics["recall"] = caught / positives
        if sum(decisions):
            metrics["precision"] = caught / sum(decisions)
        else:
            reasons["precision"] = "no_predicted_positives"
        if positives == matched:
            reasons["average_precision"] = "single_class"
        else:
            metrics["average_precision"] = float(average_precision_score(truth, scores))

    return {
        "predictions": len(rows),
        "mature": mature,
        "pending": pending,
        "waiting_in_grace": waiting,
        "overdue": overdue,
        "matched": matched,
        "positives": positives,
        "timeline_errors": inconsistent,
        "late_labels": late,
        "coverage": coverage,
        "positive_share": mean(row[1]["predicted_class"] for row in rows) if rows else None,
        "missing_features": missing,
        "mean_latency_ms": mean(latency) if latency else None,
        "p95_latency_ms": sorted(latency)[(95 * len(latency) - 1) // 100] if latency else None,
        "unavailable": reasons,
        **metrics,
    }
