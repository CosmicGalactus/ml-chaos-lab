"""The monitor: stores the late labels, then measures the live model and its inputs.

It measures in simulated time, from what is stored in PostgreSQL. So a restart loses nothing, and
the replay speed changes how often it measures, but not what. Prometheus collects the results.

    python -m chaoslab.monitoring.monitor
"""

import logging
import time
from collections.abc import Mapping
from datetime import datetime, timedelta

import pandas as pd
from confluent_kafka import KafkaException
from prometheus_client import REGISTRY, Counter, start_http_server
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from pydantic import ValidationError

from chaoslab import settings
from chaoslab.monitoring.clock import SimulatedClock
from chaoslab.monitoring.drift import drift, hour_weights
from chaoslab.serving.database import Database
from chaoslab.serving.releases import Release, last_trial
from chaoslab.serving.schema import Label
from chaoslab.stream import (
    LABEL_DELAY,
    TIME_TOLERANCE,
    TOPICS,
    WRONG_TIME,
    create_topic,
    is_unreadable,
    open_consumer,
    replay_time,
    step_over,
)
from chaoslab.training.metrics import evaluate

# In real seconds. Prometheus also looks every five seconds, so up to a speed of 7200 (a day in
# twelve seconds) every purchase is in at least one of the one-day windows that it sees.
MEASURE_EVERY = 5
STALE_AFTER = 60  # rather no numbers than old ones. The replay's longest pause is half a second.
DAY = timedelta(days=1)

# Seven days hold enough frauds for a steady PR-AUC. With fewer than 20, luck decides.
LABEL_DAYS = 7
MIN_FRAUDS = 20
# Two versions are compared by their alerts. With fewer than 30, a healthy new version can look as
# different from the champion as a broken one.
MIN_ALERTS = 30

# A single day shows quickly when the purchases themselves change. How often cards are used follows
# the weekday and the season, so for that only a whole week is a fair comparison.
DRIFT_INPUTS = {
    1: ["amount", "category", "age", "distance_from_home_km", "amount_vs_card_avg"],
    7: ["is_weekend", "count_1h", "count_24h", "spend_1h", "spend_24h", "hours_since_last"],
}
# With less than this, chance or missing hours look like drift. On the healthy stream, 1,000
# purchases hardly ever do, and two missing hours never do. 100 purchases nearly always do.
MIN_PURCHASES = 1_000
MIN_HOURS = 22 / 24
QUIET = timedelta(hours=6)  # when purchases stay away for longer, the last ones are old news

# Long enough that even at a speed of 7200, every purchase is in at least one round.
RECENTLY = timedelta(hours=12)

NEVER_SCORED = "none"  # stands in for the model version
SIMPLE_RULES = "simple rules"  # the same, for purchases that were set aside and answered by them
# It would give a bad model away, and whoever looks for a cause must not know it.
NOT_STORED = {"test_pr_auc"}

LABELS = Counter("chaoslab_labels_total", "Labels read from Kafka", ["outcome"])
for outcome in ("new", "duplicate", "corrected", "invalid"):
    LABELS.labels(outcome)  # start at zero, so the very first one already shows as a rise
WRONG_TIME.labels(TOPICS.labels)

log = logging.getLogger("monitor")


class LabelCollector:
    """Reads labels from Kafka and stores them, together with how far it has read."""

    def __init__(self, servers: str, topic: str, database: Database) -> None:
        self.database, self._stored = database, {}
        self.consumer = open_consumer(servers, topic, "monitor", self._stored_position)

    def _stored_position(self, partition: int) -> int | None:
        self._stored[partition] = self.database.label_position(partition)
        return self._stored[partition]

    def collect(self) -> int:
        """Store whatever labels have arrived. Returns how many messages that were."""
        labels, until, unreadable = [], {}, {}
        messages = self.consumer.consume(1_000, timeout=1)
        for message in messages:
            if is_unreadable(message):
                unreadable[message.partition()] = message.topic()
                continue
            if message.error():
                raise KafkaException(message.error())
            if message.partition() in unreadable:
                continue  # it is read again after the step over
            until[message.partition()] = message.offset()
            try:
                label = Label.model_validate_json(message.value() or b"")
            except ValidationError:
                # Kafka keeps it, so partition and offset are enough to look at it later.
                log.warning("skipped a broken label: %d/%d", message.partition(), message.offset())
                LABELS.labels("invalid").inc()
                continue
            labels.append(label)
            sent_at = replay_time(message)
            if sent_at and abs(label.ts - sent_at) > TIME_TOLERANCE:
                WRONG_TIME.labels(TOPICS.labels).inc()
        for partition, offset in step_over(self.consumer, unreadable, self._stored | until).items():
            log.warning("skipped something unreadable: %d/%d", partition, offset)
            LABELS.labels("invalid").inc()
            until[partition] = offset
        if until:
            after = {partition: self._stored[partition] for partition in until}
            for outcome, count in self.database.save_labels(labels, after, until).items():
                LABELS.labels(outcome).inc(count)
            self._stored |= until
        return len(messages)

    def has(self, offsets: dict[int, int]) -> bool:
        """Whether everything up to these offsets is stored."""
        stored = {p: -1 if offset is None else offset for p, offset in self._stored.items()}
        return all(stored.get(partition, -1) >= offset for partition, offset in offsets.items())


def scored_by(rows: pd.DataFrame, version: str) -> pd.DataFrame:
    """Everything one version scored, with its own answers, whether or not they counted."""
    answered = rows["model_version"] == version
    watched = (rows["shadow_version"] == version) & rows["shadow_score"].notna()
    own = rows[watched]
    own = own.assign(score=own["shadow_score"], alert=own["shadow_alert"])
    return pd.concat([part for part in (rows[answered], own) if len(part)] or [own]).sort_index()


def quality(rows: pd.DataFrame, min_frauds: int = MIN_FRAUDS) -> dict[str, float]:
    """The same scores as in training, but on live purchases. Empty if there are too few frauds."""
    if rows["is_fraud"].sum() < min_frauds:
        return {}
    return evaluate(
        rows["is_fraud"].to_numpy(dtype=int), rows["score"].to_numpy(dtype=float),
        rows["alert"].to_numpy(dtype=bool), rows["event_time"],
    )


def measure(database: Database, now: datetime | None, silent: float = 0) -> list[Metric]:
    """Everything known about the live models and their inputs at this moment of simulated time.

    `silent` says for how many real seconds the replay has sent nothing.
    """
    with database.snapshot() as release:
        return _measure(database, release, now, silent) if release else []


def _measure(database, release, now, silent) -> list[Metric]:
    info, reference = database.facts(release.champion)
    metrics = [
        _gauge("release", "The number of the newest release, and what runs since then",
               {(release.action, release.champion, release.canary or "none"): release.id},
               "action", "champion", "canary"),
        _gauge("canary_share", "Share of the purchases that the version on trial answers",
               {(): release.share}),
        _gauge("test_pr_auc", "PR-AUC on the test block, for comparison",
               {(info["version"],): info["test_pr_auc"]}, "model_version"),
        _gauge("expected_recall", "Share of the frauds that the champion caught in its offline test",
               {(info["version"],): info["test_recall"]}, "model_version"),
        _gauge("expected_alert_share", "Share of purchases with an alert, when its threshold was chosen",
               {(info["version"],): info["alert_share"]}, "model_version"),
    ]
    if now is None:
        return metrics
    clock = {(): pd.Timestamp(now).timestamp()}
    metrics.append(_gauge("simulated_time_seconds", "The simulated clock", clock))
    metrics.append(_gauge(
        "replay_silent_seconds", "Real seconds since the replay last sent something", {(): silent}
    ))
    if silent > STALE_AFTER:
        return metrics  # simulated time stands still, so all numbers below would look current forever

    labelled = database.labelled(now - LABEL_DAYS * DAY, now)
    metrics += _accuracy(labelled, release.champion, now)
    # A label counts as overdue once it is a day late.
    due = now - LABEL_DELAY
    overdue = database.count_unlabelled(
        due - LABEL_DAYS * DAY, due - DAY, known_after=now - LABEL_DAYS * DAY, known_until=now
    )
    metrics.append(_gauge(
        "labels_overdue", "Purchases whose label is due but missing, or carries a wrong time",
        {(): overdue},
    ))

    newest, answered = database.processed(now, RECENTLY)
    if newest and newest >= now - QUIET:
        metrics.append(_gauge(
            "processed_recently", f"Messages of {RECENTLY.seconds // 3600} simulated hours, by who answered",
            {(who,): count for who, count in answered.items()}, "answered_by",
        ))

    recent = database.scored(now - max(DRIFT_INPUTS) * DAY - QUIET, now)
    last_day = recent[recent["event_time"] > now - DAY]
    metrics += _volume(last_day, release)
    if len(last_day):
        # Compared with the purchase's own time, not with old data: missing hours or a busy evening
        # would look like drift, and a shifted hour would not.
        wrong = (last_day["hour"] != last_day["event_time"].dt.hour).mean()
        metrics.append(_gauge(
            "wrong_hour_share", "Purchases of the last day scored with a wrong hour", {(): wrong}
        ))
    if len(recent) and recent["event_time"].max() >= now - QUIET:
        metrics.append(_drift(recent, release.champion, reference))

    trial = last_trial(database.releases())
    if trial:
        ids = [step.id for step in trial]
        metrics += _trial(
            recent[recent["release_id"].isin(ids)], labelled[labelled["release_id"].isin(ids)],
            trial[-1], running=release.canary is not None,
            gated="gate" in database.facts(trial[-1].canary)[0],
        )
        if release.canary and _is_whole(last_day, 1):
            metrics.append(_input_gap(last_day, reference, database.facts(release.canary)[1]))
    return metrics


def _accuracy(labelled: pd.DataFrame, champion: str, now: datetime) -> list[Metric]:
    """The champion on everything it scored, and what the platform as a whole caught."""
    window = f"the last {LABEL_DAYS} simulated days of labels"
    live = quality(scored_by(labelled, champion))
    by_rules = labelled["model_version"].isna() & labelled["rule_alert"].notna()
    versions = labelled["model_version"].mask(by_rules, SIMPLE_RULES).fillna(NEVER_SCORED)
    purchases = {NEVER_SCORED: 0, **labelled.groupby(versions).size()}
    frauds = {NEVER_SCORED: 0, **labelled.groupby(versions)["is_fraud"].sum()}
    all_frauds, caught = sum(frauds.values()), 0
    if all_frauds >= MIN_FRAUDS:
        alert = labelled["alert"].eq(True) | labelled["rule_alert"].eq(True)
        caught = alert[labelled["is_fraud"].astype(bool)].sum()
    days = (now - labelled["known_at"].min()) / DAY if len(labelled) else 0
    return [
        _gauge("label_window_days", "Simulated days of labels so far, at most the whole window",
               {(): days}),
        *(_gauge(f"live_{name}", f"{description}, over {window}",
                 {(champion,): live[name]} if live else {}, "model_version")
          for name, description in (
              ("pr_auc", "The champion's PR-AUC"),
              ("recall", "Share of the frauds the champion scored that it would flag"),
              ("precision", "Share of the champion's alerts that were fraud"))),
        _gauge("frauds_caught_share", f"Share of all frauds that raised an alert, over {window}",
               {(): caught / all_frauds} if all_frauds >= MIN_FRAUDS else {}),
        _gauge("label_window_purchases", f"Purchases in {window}, by who answered them",
               {(version,): count for version, count in purchases.items()}, "model_version"),
        _gauge("label_window_frauds", f"Frauds in {window}, by who answered them",
               {(version,): count for version, count in frauds.items()}, "model_version"),
    ]


def _volume(last_day: pd.DataFrame, release: Release) -> list[Metric]:
    by_version = last_day.groupby("model_version")["alert"]
    none = dict.fromkeys(filter(None, (release.champion, release.canary)), 0)
    purchases, alerts = {**none, **by_version.size()}, {**none, **by_version.sum()}
    champion = scored_by(last_day, release.champion)["alert"]
    share = {(release.champion,): champion.astype(bool).mean()} if len(champion) >= MIN_PURCHASES else {}
    return [
        _gauge("alert_share", "Share of the last day's purchases for which the champion raises an alert",
               share, "model_version"),
        _gauge("purchases_last_day", "Purchases answered in the last simulated day",
               {(v,): count for v, count in purchases.items()}, "model_version"),
        _gauge("alerts_last_day", "Alerts raised in the last simulated day",
               {(v,): count for v, count in alerts.items()}, "model_version"),
    ]


def _trial(
    recent: pd.DataFrame, labelled: pd.DataFrame, trial: Release, running: bool, gated: bool
) -> list[Metric]:
    """The version on trial against the champion, on the same purchases."""
    metrics = []
    if running:
        failed = (recent["model_version"] == trial.champion) & recent["shadow_score"].isna()
        both = recent[~failed]
        old = scored_by(both, trial.champion)["alert"].astype(bool)
        new = scored_by(both, trial.canary)["alert"].astype(bool)
        flagged = {"both": (old & new).sum(), "champion": (old & ~new).sum(), "canary": (new & ~old).sum()}
        either = sum(flagged.values())
        metrics += [
            _gauge("trial_gated", "Whether the version on trial was better on newer labels, before its trial",
                   {(): gated}),
            _gauge("trial_purchases", "Purchases that both versions scored", {(): len(both)}),
            _gauge("trial_failures", "Purchases that the version on trial failed to score",
                   {(): failed.sum()}),
            _gauge("trial_alerts", "Alerts that both versions, or only one of them, would raise",
                   {(who,): count for who, count in flagged.items()}, "raised_by"),
            _gauge("trial_agreement", "Of all purchases that either version flags, how many both flag",
                   {(): flagged["both"] / either} if either >= MIN_ALERTS else {}),
        ]
    # Labels come a week late, so these go on after the trial is over and show who was right.
    both = labelled[labelled["shadow_score"].notna()]
    results = {
        (role, version): quality(scored_by(both, version))
        for role, version in (("champion", trial.champion), ("canary", trial.canary))
    }
    return [
        *metrics,
        _gauge("trial_pr_auc", "PR-AUC of both versions on the same purchases, as labels arrive",
               {(role, version): result["pr_auc"] for (role, version), result in results.items() if result},
               "role", "model_version"),
    ]


def _input_gap(last_day: pd.DataFrame, champion: dict, canary: dict) -> Metric:
    """Does the version on trial know the inputs that it gets here? If its training computed one of them
    otherwise, they look strange to it, but not to the champion. On its own, the hour differs from day to day
    by more than that. Compared with the champion on the same purchases, this cancels out."""
    weighted, moved = [name for name in DRIFT_INPUTS[1] if name in canary["columns"]], []
    for reference in (canary, champion):
        weights = hour_weights(champion, last_day["event_time"])
        moved.append(drift(reference, last_day[weighted], weights) | drift(reference, last_day[["hour"]]))
    return _gauge("trial_input_gap", "How much stranger an input is to the version on trial than to the champion (PSI)",
                  {(name,): moved[0][name] - moved[1][name] for name in moved[0]}, "feature")


def _drift(recent: pd.DataFrame, champion: str, reference: dict) -> Metric:
    """Compare the newest purchases and the champion's scores with the validation data.

    The windows end at the newest purchase, not at the clock. A worker that is a few hours behind
    would otherwise leave a gap, and the missing hours would look like drift.
    """
    until, moved = recent["event_time"].max(), {}
    for days, inputs in DRIFT_INPUTS.items():
        rows = recent[recent["event_time"] > until - days * DAY]
        parts = [(rows, inputs, "")]
        if days == 1:
            # Scores are only comparable with those of the same model. A new version that is just
            # as good still scores differently.
            parts.append((scored_by(rows, champion), ["score"], champion))
        for part, columns, model_version in parts:
            if _is_whole(part, days):
                weights = hour_weights(reference, part["event_time"]) if days == 1 else None
                for name, value in drift(reference, part[columns], weights).items():
                    moved[name, f"{days}d", model_version] = value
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


def as_numbers(metrics: list[Metric]) -> dict[str, float | str | None]:
    """One round as a flat list of names and values, for everyone who decides something."""
    numbers = {}
    for metric in metrics:
        name = metric.name.removeprefix("chaoslab_")
        for sample in metric.samples:
            if name == "release":
                canary = sample.labels["canary"]
                numbers |= {"champion": sample.labels["champion"], "canary": None if canary == "none" else canary}
            elif name not in NOT_STORED:
                labels = ", ".join(value for value in sample.labels.values() if value)
                numbers[f"{name}[{labels}]" if labels else name] = sample.value
    return numbers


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


def step(labels: LabelCollector, clock: SimulatedClock, results: Results, due: float) -> float:
    """Store new labels, and measure if it is time. Returns when to measure next.

    It measures even if no label came, because missing labels are themselves worth noticing.
    """
    labels.collect()
    started = time.monotonic()
    if started < due:
        return due
    moment = clock.look()
    # After a break, many labels may be waiting. Measured without them, the accuracy would be wrong,
    # and they would count as lost.
    while moment and not labels.has(moment.labels):
        labels.collect()
    now, silent = (moment.now, moment.silent) if moment else (None, 0)
    metrics = measure(labels.database, now, silent)
    results.update(metrics)
    if metrics and now and silent <= STALE_AFTER:
        labels.database.save_round(now, as_numbers(metrics))
    return started + MEASURE_EVERY


def main() -> None:
    """Run until stopped. Any failure ends the process, and Docker starts it again."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    servers, database = settings.KAFKA_SERVERS, Database(settings.DATABASE_URL, limit="60s")
    for topic in TOPICS:
        create_topic(servers, topic)
    labels = LabelCollector(servers, TOPICS.labels, database)
    clock, results, due = SimulatedClock(servers, TOPICS), Results(), 0.0
    REGISTRY.register(results)
    start_http_server(settings.MONITOR_METRICS_PORT, settings.METRICS_HOST)
    log.info("measuring every %d seconds", MEASURE_EVERY)

    while True:
        due = step(labels, clock, results, due)


if __name__ == "__main__":
    main()
