"""The stream worker: scores every transaction that arrives through Kafka.

    python -m chaoslab.serving.worker
"""

import logging
import socket
import time
from collections import Counter
from pathlib import Path
from typing import NamedTuple

from confluent_kafka import OFFSET_BEGINNING, Consumer, KafkaException
from pydantic import ValidationError

from chaoslab import settings
from chaoslab.features.card import OutOfOrderError
from chaoslab.serving.card_store import CardStore
from chaoslab.serving.database import Database, Prediction, Rejection
from chaoslab.serving.schema import Transaction
from chaoslab.serving.scorer import Scorer
from chaoslab.stream import TOPIC, create_topic

BATCH_SIZE = 500
WAIT_SECONDS = 0.2    # how long to collect a batch: longer is more efficient, but slower to react
REPORT_SECONDS = 10

log = logging.getLogger("worker")


class Event(NamedTuple):
    partition: int
    offset: int
    value: bytes | None


class Worker:
    def __init__(self, scorer: Scorer, cards: CardStore, database: Database) -> None:
        self.scorer, self.cards, self.database = scorer, cards, database

    def process(self, events: list[Event]) -> Counter:
        """Score one batch and save it. Running the same batch twice changes nothing.

        The two saves at the end cannot be one transaction, so their order matters:
        - a crash before the first saves nothing, and the batch simply runs again
        - a crash between them leaves the histories untouched, so the second run computes the
          same features, and the rows already stored stay as they are
        - after the second, the saved position is past this batch, so it is never read again
        """
        batch_starts, valid, rejections = {}, [], []
        for event in events:
            batch_starts.setdefault(event.partition, event.offset)
            try:
                valid.append((event, Transaction.model_validate_json(event.value or b"").to_txn()))
            except ValidationError as error:
                rejections.append(_reject(event, "invalid", _explain(error)))

        first_seen = self.database.find([txn["txn_id"] for _, txn in valid])
        history = self.cards.load((txn["card"] for _, txn in valid), batch_starts)
        accepted, features = [], []
        for event, txn in valid:
            here = (event.partition, event.offset)
            # Seen at this very offset: a repeat after a crash, so do it again.
            # Seen at another offset: the sender sent it twice, so ignore this copy.
            if first_seen.setdefault(txn["txn_id"], here) != here:
                continue
            try:
                features.append(history.features(txn))
            except OutOfOrderError as error:
                rejections.append(_reject(event, "out_of_order", str(error)))
                continue
            history.add(txn)
            accepted.append((event, txn))

        predictions = [
            Prediction(
                txn_id=txn["txn_id"], card=txn["card"], event_time=txn["ts"], features=seen,
                kafka_partition=event.partition, kafka_offset=event.offset, **result,
            )
            for (event, txn), seen, result in zip(accepted, features, self._score(features))
        ]
        self.database.save(predictions, rejections)
        positions = {event.partition: event.offset for event in events}
        self.cards.save(history, positions, batch_starts)

        counts = Counter(scored=len(predictions), rejected=len(rejections))
        counts["duplicate"] = len(events) - counts.total()
        return +counts  # drops the zeros

    def _score(self, features: list[dict]) -> list[dict]:
        return self.scorer.score(features) if features else []


def _reject(event: Event, reason: str, detail: str) -> Rejection:
    return Rejection(event.partition, event.offset, reason, detail, event.value or b"")


def _explain(error: ValidationError) -> str:
    """Name the broken fields without copying their values."""
    return "; ".join(
        f"{'.'.join(map(str, e['loc'])) or 'event'}: {e['type']}" for e in error.errors()
    )


def open_consumer(servers: str, cards: CardStore, topic: str = TOPIC) -> Consumer:
    """Read the topic from wherever the saved card histories end."""

    def start_after_saved_position(consumer, partitions) -> None:
        for partition in partitions:
            saved = cards.position(partition.partition)
            partition.offset = OFFSET_BEGINNING if saved is None else saved + 1
        consumer.assign(partitions)

    consumer = Consumer({
        "bootstrap.servers": servers,
        "group.id": f"{topic}-worker",
        # A restarted worker keeps its name, so Kafka gives it its partitions back at once. If a
        # worker is gone for good, the others take over its partitions after ten seconds.
        "group.instance.id": socket.gethostname(),
        "session.timeout.ms": 10_000,
        "enable.auto.commit": False,
        # If the saved position is not in the topic, stop. Starting over quietly would mix two
        # different streams into one history.
        "auto.offset.reset": "error",
    })
    consumer.subscribe([topic], on_assign=start_after_saved_position)
    return consumer


def step(consumer: Consumer, worker: Worker) -> Counter:
    """Handle whatever has arrived. The counts are empty if nothing has."""
    messages = consumer.consume(BATCH_SIZE, timeout=WAIT_SECONDS)
    for message in messages:
        if message.error():
            raise KafkaException(message.error())
    if not messages:
        return Counter()
    counts = worker.process([Event(m.partition(), m.offset(), m.value()) for m in messages])
    # Redis holds the real position. This only lets Kafka's own tools show how far behind we are.
    consumer.commit(asynchronous=True)
    return counts


def main() -> None:
    """Run until stopped. Any failure ends the process, and Docker starts it again.

    There is no shutdown code, because stopping is no different from crashing: everything needed
    to continue is already in Redis, PostgreSQL and Kafka.
    """
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    scorer = Scorer.load(settings.MODEL_DIR)
    cards = CardStore(settings.REDIS_URL)
    if cards.seed(Path(settings.DATA_DIR) / "cards.json"):
        log.info("loaded the starting card histories into Redis")
    create_topic(settings.KAFKA_SERVERS)
    worker = Worker(scorer, cards, Database(settings.DATABASE_URL))
    consumer = open_consumer(settings.KAFKA_SERVERS, cards)
    log.info("scoring with %s v%s", scorer.info["model"], scorer.info["version"])

    totals, reported = Counter(), time.monotonic()
    while True:
        totals += step(consumer, worker)
        if totals and time.monotonic() - reported >= REPORT_SECONDS:
            log.info(" ".join(f"{name}={count}" for name, count in totals.items()))
            totals, reported = Counter(), time.monotonic()


if __name__ == "__main__":
    main()
