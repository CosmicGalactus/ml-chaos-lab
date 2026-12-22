"""The monitor: stores the late labels, then measures the live model and its inputs.

It measures in simulated time, from what is stored in PostgreSQL. So a restart loses nothing, and
the replay speed changes how often it measures, but not what. Prometheus collects the results.

    python -m chaoslab.monitoring.monitor
"""

import json
import logging
import time
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from confluent_kafka import Consumer, KafkaException
from prometheus_client import REGISTRY, Counter, start_http_server
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from pydantic import ValidationError

from chaoslab import settings
from chaoslab.monitoring.clock import SimulatedClock
from chaoslab.monitoring.drift import drift, hour_weights
from chaoslab.serving.database import Database
from chaoslab.serving.schema import Label
from chaoslab.stream import LABEL_DELAY, TOPICS, create_topic, open_consumer
from chaoslab.training.metrics import evaluate

MEASURE_EVERY = 10  # real seconds
STALE_AFTER = 60  # rather no numbers than old ones
DAY = timedelta(days=1)

# Seven days hold enough frauds for a steady PR-AUC. With fewer than 20, luck decides.
LABEL_DAYS = 7
MIN_FRAUDS = 20

# A single day shows quickly when the purchases themselves change. How often cards are used follows
# the weekday and the season, so for that only a whole week is a fair comparison.
DRIFT_INPUTS = {
    1: ["amount", "category", "hour", "age", "distance_from_home_km", "amount_vs_card_avg"],
    7: ["is_weekend", "count_1h", "count_24h", "spend_1h", "spend_24h", "hours_since_last"],
}
# With less than this, chance or missing hours look like drift. On the healthy stream, 1,000
# purchases never did, and neither did two missing hours. 100 purchases nearly always do.
MIN_PURCHASES = 1_000
MIN_HOURS = 22 / 24
QUIET = timedelta(hours=6)  # when purchases stay away for longer, the last ones are old news

NEVER_SCORED = "none"  # stands in for the model version

LABELS = Counter("chaoslab_labels_total", "Labels read from Kafka", ["outcome"])
for outcome in ("valid", "invalid"):
    LABELS.labels(outcome)  # start at zero, so the very first one already shows as a rise

log = logging.getLogger("monitor")


def collect_labels(consumer: Consumer, database: Database) -> int:
    """Store whatever labels have arrived. Returns how many messages that were."""
    messages, labels = consumer.consume(1_000, timeout=1), []
    for message in messages:
        if message.error():
            raise KafkaException(message.error())
        try:
            labels.append(Label.model_validate_json(message.value() or b""))
        except ValidationError:
            # Kafka keeps it, so partition and offset are enough to look at it later.
            log.warning("skipped a broken label: %d/%d", message.partition(), message.offset())
            LABELS.labels("invalid").inc()
    if messages:
        database.save_labels(labels, {m.partition(): m.offset() for m in messages})
        LABELS.labels("valid").inc(len(labels))
    return len(messages)


def quality(labelled: pd.DataFrame, min_frauds: int = MIN_FRAUDS) -> dict[str, dict]:
    """For each model version, the same scores as in training, but on live purchases."""
    results = {}
    for version, rows in labelled.dropna(subset="score").groupby("model_version"):
        if rows["is_fraud"].sum() >= min_frauds:
            results[version] = evaluate(
                rows["is_fraud"].to_numpy(dtype=int), rows["score"].to_numpy(dtype=float),
                rows["alert"].to_numpy(dtype=bool), rows["event_time"],
            )
    return results


def measure(
    database: Database, now: datetime | None, info: dict, reference: dict
) -> list[Metric]:
    """Everything known about the live model and its inputs at this moment of simulated time."""
    metrics = [_gauge(
        "test_pr_auc", "PR-AUC on the test block, for comparison",
        {(info["version"],): info["test_pr_auc"]}, "model_version",
    )]
    if now is None:
        return metrics
    clock = {(): pd.Timestamp(now).timestamp()}
    metrics.append(_gauge("simulated_time_seconds", "The simulated clock", clock))

    metrics += _accuracy(database.labelled(now - LABEL_DAYS * DAY, now))
    # A label counts as overdue once it is a day late.
    due = now - LABEL_DELAY
    overdue = database.count_unlabelled(due - LABEL_DAYS * DAY, due - DAY)
    metrics.append(_gauge(
        "labels_overdue", "Purchases of the last week with a label due that has not arrived",
        {(): overdue},
    ))

    recent = database.scored(now - max(DRIFT_INPUTS) * DAY - QUIET, now)
    metrics += _volume(recent[recent["event_time"] > now - DAY], info["version"])
    if len(recent) and recent["event_time"].max() >= now - QUIET:
        metrics.append(_drift(recent, info["version"], reference))
    return metrics


def _accuracy(labelled: pd.DataFrame) -> list[Metric]:
    window = f"the last {LABEL_DAYS} simulated days of labels"
    live = quality(labelled)
    versions = labelled["model_version"].fillna(NEVER_SCORED)
    purchases = {NEVER_SCORED: 0, **labelled.groupby(versions).size()}
    frauds = {NEVER_SCORED: 0, **labelled.groupby(versions)["is_fraud"].sum()}
    all_frauds, caught = sum(frauds.values()), 0
    if all_frauds >= MIN_FRAUDS:
        caught = labelled.loc[labelled["is_fraud"].astype(bool), "alert"].eq(True).sum()
    return [
        *(_gauge(f"live_{name}", f"{description}, over {window}",
                 {(version,): result[name] for version, result in live.items()}, "model_version")
          for name, description in (
              ("pr_auc", "PR-AUC"),
              ("recall", "Share of the frauds it scored that raised an alert"),
              ("precision", "Share of alerts that were fraud"))),
        _gauge("frauds_caught_share", f"Share of all frauds that raised an alert, over {window}",
               {(): caught / all_frauds} if all_frauds >= MIN_FRAUDS else {}),
        _gauge("label_window_purchases", f"Purchases in {window}, by who scored them",
               {(version,): count for version, count in purchases.items()}, "model_version"),
        _gauge("label_window_frauds", f"Frauds in {window}, by who scored them",
               {(version,): count for version, count in frauds.items()}, "model_version"),
    ]


def _volume(last_day: pd.DataFrame, version: str) -> list[Metric]:
    by_version = last_day.groupby("model_version")["alert"]
    purchases, alerts = {version: 0, **by_version.size()}, {version: 0, **by_version.sum()}
    return [
        _gauge("purchases_last_day", "Purchases scored in the last simulated day",
               {(v,): count for v, count in purchases.items()}, "model_version"),
        _gauge("alerts_last_day", "Alerts raised in the last simulated day",
               {(v,): count for v, count in alerts.items()}, "model_version"),
    ]


def _drift(recent: pd.DataFrame, version: str, reference: dict) -> Metric:
    """Compare the newest purchases with the validation data.

    The windows end at the newest purchase, not at the clock. A worker that is a few hours behind
    would otherwise leave a gap, and the missing hours would look like drift.
    """
    until, moved = recent["event_time"].max(), {}
    table = pd.DataFrame(recent["features"].tolist(), index=recent.index)
    table["score"] = recent["score"]
    for days, inputs in DRIFT_INPUTS.items():
        rows = recent[recent["event_time"] > until - days * DAY]
        parts = [(rows, inputs, "")]
        if days == 1:
            # Scores are only comparable with those of the same model. A new version that is just
            # as good still scores differently.
            parts.append((rows[rows["model_version"] == version], ["score"], version))
        for part, columns, scored_by in parts:
            if _is_whole(part, days):
                weights = hour_weights(reference, part["event_time"]) if days == 1 else None
                for name, value in drift(reference, table.loc[part.index, columns], weights).items():
                    moved[name, f"{days}d", scored_by] = value
    return _gauge("drift_psi", "How far an input has moved from the validation data (PSI)",
                  moved, "feature", "window", "model_version")


def _is_whole(rows: pd.DataFrame, days: int) -> bool:
    """Whether these purchases represent the whole stretch of days."""
    if len(rows) < MIN_PURCHASES:
        return False
    return rows["event_time"].dt.floor("h").nunique() >= MIN_HOURS * 24 * days


def _gauge(name: str, description: str, values: Mapping[tuple, float], *labels: str) -> Metric:
    gauge = GaugeMetricFamily(f"chaoslab_{name}", description, labels=labels)
    for label_values, value in values.items():
        gauge.add_metric(label_values, float(value))
    return gauge


class Results(Collector):
    """Hands Prometheus the latest round of measurements, and never a mix of two rounds."""

    def __init__(self) -> None:
        self.update([])

    def update(self, metrics: list[Metric]) -> None:
        self._metrics, self._measured = metrics, time.monotonic()

    def collect(self) -> list[Metric]:
        # If PostgreSQL hangs, so does the main loop, but this still answers. Failing here makes
        # the monitor show as down, instead of old numbers as current ones.
        if time.monotonic() - self._measured > STALE_AFTER:
            raise RuntimeError(f"nothing was measured for over {STALE_AFTER} seconds")
        return self._metrics


def read_model(folder: Path) -> tuple[dict, dict]:
    """The exported model's facts and its normal data."""
    return tuple(json.loads((folder / f"{name}.json").read_text()) for name in ("info", "reference"))


def step(
    consumer: Consumer, database: Database, clock: SimulatedClock, results: Results,
    folder: Path, due: float,
) -> float:
    """Store new labels, and measure if it is time. Returns when to measure next.

    It measures even if no label came, because missing labels are themselves worth noticing.
    """
    collect_labels(consumer, database)
    if time.monotonic() < due:
        return due
    # The model is read anew each time, because a release replaces it.
    results.update(measure(database, clock.now(), *read_model(folder)))
    return time.monotonic() + MEASURE_EVERY


def main() -> None:
    """Run until stopped. Any failure ends the process, and Docker starts it again."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    folder, servers = Path(settings.MODEL_DIR), settings.KAFKA_SERVERS
    database = Database(settings.DATABASE_URL)
    for topic in TOPICS:
        create_topic(servers, topic)
    consumer = open_consumer(servers, TOPICS.labels, "monitor", last_offset=database.label_position)
    clock, results, due = SimulatedClock(servers, TOPICS), Results(), 0.0
    REGISTRY.register(results)
    start_http_server(settings.MONITOR_METRICS_PORT, settings.METRICS_HOST)
    log.info("measuring every %d seconds", MEASURE_EVERY)

    while True:
        due = step(consumer, database, clock, results, folder, due)


if __name__ == "__main__":
    main()
