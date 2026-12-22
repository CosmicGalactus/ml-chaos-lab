"""The stream worker: scores every transaction that arrives through Kafka.

    python -m chaoslab.serving.worker
"""

import logging
import time
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import prometheus_client
from confluent_kafka import Consumer, KafkaException
from prometheus_client.registry import Collector
from pydantic import ValidationError

from chaoslab import settings
from chaoslab.features.card import OutOfOrderError
from chaoslab.serving import fallback
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.card_store import CardStore, DifferentDataError
from chaoslab.serving.database import Database, Prediction, Rejection
from chaoslab.serving.releases import Release, Releases, describe
from chaoslab.serving.router import Router
from chaoslab.serving.schema import Transaction
from chaoslab.serving.scorer import Scorer
from chaoslab.stream import (
    PARTITIONS,
    TIME_TOLERANCE,
    TOPICS,
    WRONG_TIME,
    StalePositionError,
    create_topic,
    is_unreadable,
    open_consumer,
    replay_time,
    step_over,
)

BATCH_SIZE = 500
# Per card. Each purchase looks at the card's whole last day, so without a limit a flood on one card
# would take longer and longer. The busiest real card makes 36.
MAX_PER_DAY = 10_000
WAIT_SECONDS = 0.2    # how long to collect a batch: longer is more efficient, but slower to react
REPORT_SECONDS = 10
HANGS_AFTER = 60

EVENTS = prometheus_client.Counter(
    "chaoslab_events_total", "Events read from Kafka, by what became of them", ["outcome"]
)
for outcome in ("scored", "invalid", "out_of_order", "duplicate"):
    EVENTS.labels(outcome)  # start at zero, so the very first one already shows as a rise
WRONG_TIME.labels(TOPICS.transactions)
DELAY = prometheus_client.Histogram(
    "chaoslab_delay_seconds", "From being sent to being stored",
    buckets=(0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1, 2, 5, 10, 30, 60, 300, 1800),
)

log = logging.getLogger("worker")


class Event(NamedTuple):
    partition: int
    offset: int
    value: bytes | None
    sent_at: datetime | None = None  # simulated time, if the sender wrote it on the message
    readable: bool = True


class Worker:
    def __init__(self, cards: CardStore, database: Database) -> None:
        self.cards, self.database, self._router = cards, database, Router()

    def process(self, events: list[Event]) -> Counter:
        """Score one batch and save it. Running the same batch twice changes nothing.

        The two saves at the end cannot be one transaction, so their order matters:
        - a crash before the first saves nothing, and the batch simply runs again
        - a crash between them leaves the histories untouched, so the second run computes the
          same features. Purchases with an answer keep it, even if another model runs by now
        - after the second, the saved position is past this batch, so it is never read again
        """
        batch_starts, last, valid, broken, rejections = {}, {}, [], [], []
        for event in events:
            batch_starts.setdefault(event.partition, event.offset)
            expected = last.get(event.partition, event.offset - 1) + 1
            if event.offset != expected:
                raise StalePositionError(f"Partition {event.partition}: message {expected} is missing")
            last[event.partition] = event.offset
            if not event.readable:
                broken.append(_reject(event, "invalid", "event: cannot be unpacked"))
                continue
            try:
                valid.append((event, Transaction.model_validate_json(event.value or b"").to_txn()))
            except ValidationError as error:
                left = fallback.read(event.value)
                broken.append(_reject(event, "invalid", _explain(error), left and left.txn_id))

        with self.database.batch() as release:
            stored = self.database.find([txn["txn_id"] for _, txn in valid])
            history = self.cards.load((txn["card"] for _, txn in valid), batch_starts)
            first_seen, accepted = dict(stored), []
            for event, txn in valid:
                here = (event.partition, event.offset)
                # Seen at this very offset: a repeat after a crash, so do it again.
                # Seen at another offset: the sender sent it twice, so ignore this copy.
                if first_seen.get(txn["txn_id"], here) != here:
                    continue
                problem = _wrong_time(event, txn)
                if problem:
                    rejections.append(_reject(event, "invalid", problem, txn["txn_id"]))
                    continue
                try:
                    seen = history.features(txn)
                except OutOfOrderError as error:
                    rejections.append(_reject(event, "out_of_order", str(error), txn["txn_id"]))
                    continue
                if seen["count_24h"] >= MAX_PER_DAY:
                    problem = "card: too many purchases in a day"
                    rejections.append(_reject(event, "invalid", problem, txn["txn_id"]))
                    continue
                accepted.append((event, txn, seen))
                history.add(txn)
                first_seen[txn["txn_id"]] = here  # only now: a refused copy must not hide a good one

            new = [entry for entry in accepted if entry[1]["txn_id"] not in stored]
            answers = self._router.answer(
                release, self.database.model, [(txn["txn_id"], seen) for _, txn, seen in new]
            )
            predictions = [
                Prediction(
                    txn_id=txn["txn_id"], card=txn["card"], event_time=txn["ts"], features=seen,
                    kafka_partition=event.partition, kafka_offset=event.offset,
                    release_id=release.id, **answer._asdict(),
                )
                for (event, txn, seen), answer in zip(new, answers, strict=True)
            ]
            if broken and self.database.emergency():
                broken = self._answer_by_rules(broken, predictions)
            rejections += broken
            self.database.save(predictions, rejections)
        self.cards.save(history, last)

        counts = Counter(rejection.reason for rejection in rejections)
        counts["scored"] = len(accepted)
        counts["duplicate"] = len(events) - counts.total()
        return +counts  # drops the zeros


    def _answer_by_rules(self, broken: list[Rejection], predictions: list[Prediction]) -> list[Rejection]:
        """They stay set aside, but get at least a simple answer, if enough of them is left."""
        left = {rejection: found for rejection in broken if (found := fallback.read(rejection.payload))}
        if not left:
            return broken
        times = [purchase.ts for purchase in left.values()]
        alerts = self.database.alerts(
            [purchase.card for purchase in left.values()],
            after=min(times) - fallback.SUSPICIOUS_FOR, until=max(times),
        )
        for prediction in predictions:  # of this batch, so not stored yet
            if prediction.alert:
                alerts.setdefault(prediction.card, []).append(prediction.event_time)
        return [
            rejection._replace(**fallback.answer(left[rejection], alerts.get(left[rejection].card, []))._asdict())
            if rejection in left else rejection
            for rejection in broken
        ]


def _wrong_time(event: Event, txn: dict) -> str | None:
    """Compare the purchase's time with when it was sent. Returns why it cannot be accepted."""
    if event.sent_at is None:
        return None
    ahead = txn["ts"] - event.sent_at
    if abs(ahead) > TIME_TOLERANCE:
        WRONG_TIME.labels(TOPICS.transactions).inc()
    # Late is possible, but nothing comes from the future. Accepted, it would block its card: every
    # later purchase would be older than this one.
    return "ts: in the future" if ahead > TIME_TOLERANCE else None


def _reject(event: Event, reason: str, detail: str, txn_id: str | None = None) -> Rejection:
    payload = event.value or b""
    return Rejection(event.partition, event.offset, reason, detail, payload, event.sent_at, txn_id)


def _explain(error: ValidationError) -> str:
    """Name the broken fields without copying their values."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'event'}: {e['type']}" for e in error.errors()
    )


def step(consumer: Consumer, worker: Worker) -> Counter:
    """Handle whatever has arrived. The counts are empty if nothing has."""
    messages, unreadable = [], {}
    for message in consumer.consume(BATCH_SIZE, timeout=WAIT_SECONDS):
        if is_unreadable(message):
            unreadable[message.partition()] = message.topic()
        elif message.error():
            raise KafkaException(message.error())
        elif message.partition() not in unreadable:
            messages.append(message)
    events = [Event(m.partition(), m.offset(), m.value(), replay_time(m)) for m in messages]
    done = {partition: worker.cards.position(partition) for partition in unreadable}
    done |= {event.partition: event.offset for event in events}
    events += [
        Event(partition, offset, None, readable=False)
        for partition, offset in step_over(consumer, unreadable, done).items()
    ]
    if not events:
        return Counter()
    counts = worker.process(events)
    for outcome, count in counts.items():
        EVENTS.labels(outcome).inc(count)
    for message in messages:
        DELAY.observe(time.time() - message.timestamp()[1] / 1000)
    # Redis holds the real position. This only lets Kafka's own tools show how far behind we are.
    if messages:
        consumer.commit(asynchronous=True)
    return counts


class Heartbeat(Collector):
    """Makes the metrics fail when the main loop stands still.

    They are served by another thread, which would go on answering for ever. Now Prometheus shows a
    hanging worker as down, and Kubernetes restarts it.
    """

    def __init__(self) -> None:
        self.beat()

    def beat(self) -> None:
        self._last = time.monotonic()

    def collect(self) -> list:
        if time.monotonic() - self._last > HANGS_AFTER:
            raise RuntimeError(f"the worker stands still for over {HANGS_AFTER} seconds")
        return []


class LostDatabaseError(RuntimeError):
    """PostgreSQL has forgotten what the platform has done, but Redis has not."""


def install_first_release(releases: Releases, path: str | Path, cards: CardStore) -> Release:
    """A fresh platform starts with the exported champion. After that, the release log decides."""
    # In this order. The other way round, a second worker could do both steps in between.
    has_scored = any(cards.position(partition) is not None for partition in range(PARTITIONS))
    release = releases.newest()
    if release is None:
        if has_scored:
            # Going on from the position in Redis would leave out everything scored before.
            raise LostDatabaseError(
                "PostgreSQL has lost its data. To score all purchases in Kafka again, empty Redis as"
                " well: docker compose exec redis redis-cli flushall"
            )
        bundle = Bundle.read(path)
        if bundle.info.get("data") != cards.data():
            raise DifferentDataError(
                f"{path} holds {bundle.info['model']}, but it was not exported for the data that the"
                " platform runs on, or by an older version of this project. Export the champion again:"
                " python -m chaoslab.serving.export --config configs/..."
            )
        Scorer.open(bundle)  # better to stop here than to release a model that does not work
        release = releases.start(bundle)
    return release


def main() -> None:
    """Run until stopped. Any failure ends the process, and Docker starts it again.

    There is no shutdown code, because stopping is no different from crashing: everything needed
    to continue is already in Redis, PostgreSQL and Kafka.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    cards = CardStore(settings.REDIS_URL)
    if cards.seed(Path(settings.DATA_DIR) / "cards.json"):
        log.info("loaded the starting card histories into Redis")
    create_topic(settings.KAFKA_SERVERS, TOPICS.transactions)
    worker = Worker(cards, Database(settings.DATABASE_URL))
    release = install_first_release(Releases(settings.DATABASE_URL), settings.CHAMPION_FILE, cards)
    consumer = open_consumer(
        settings.KAFKA_SERVERS, TOPICS.transactions, "worker", last_offset=cards.position
    )
    heartbeat = Heartbeat()
    prometheus_client.REGISTRY.register(heartbeat)
    prometheus_client.start_http_server(settings.WORKER_METRICS_PORT, settings.METRICS_HOST)
    log.info(describe(release))

    totals, reported = Counter(), time.monotonic()
    while True:
        totals += step(consumer, worker)
        heartbeat.beat()
        if totals and time.monotonic() - reported >= REPORT_SECONDS:
            log.info(" ".join(f"{name}={count}" for name, count in totals.items()))
            totals, reported = Counter(), time.monotonic()


if __name__ == "__main__":
    main()
