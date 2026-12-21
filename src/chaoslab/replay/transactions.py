"""Replay the held-back transactions as if they were happening now.

By default one simulated day takes one real minute. The fraud labels are never sent: in real
life nobody knows yet which purchases are fraud.

    python -m chaoslab.replay.transactions
"""

import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import pyarrow.parquet as pq
from confluent_kafka import Consumer, KafkaException, Message, Producer, TopicPartition

from chaoslab import settings
from chaoslab.stream import PARTITIONS, TOPIC, create_topic

OWN = ("sender", b"replay")  # a header on every message, to tell ours from anyone else's
LOOK_BACK = 1_000

log = logging.getLogger("replay")


def read_rows(path: str | Path, after: tuple[str, str] | None = None) -> Iterator[dict]:
    """Purchases in time order without their labels, starting after the given (time, id)."""
    file = pq.ParquetFile(path)
    columns = [name for name in file.schema_arrow.names if name != "is_fraud"]
    for batch in file.iter_batches(batch_size=5_000, columns=columns):
        for row in batch.to_pylist():
            if after is None or (row["ts"].isoformat(), row["txn_id"]) > after:
                yield row


def encode(row: dict) -> bytes:
    dates = {"ts": row["ts"].isoformat(), "dob": row["dob"].date().isoformat()}
    return json.dumps({**row, **dates}).encode()


def paced(
    rows: Iterable[dict],
    speed: float,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[dict]:
    """Hand over each row when its moment comes. Speed 1440 turns a day into a minute."""
    started = first = None
    for row in rows:
        if first is None:
            started, first = clock(), row["ts"]
        # Always measured from the start, so small delays are caught up and never add up.
        wait = started + (row["ts"] - first).total_seconds() / speed - clock()
        if wait > 0:
            sleep(wait)
        yield row


def last_delivered(servers: str, topic: str) -> tuple[str, str] | None:
    """The (time, id) up to which the topic surely has every purchase, or None.

    Purchases are sent in time order and each partition keeps that order, so a partition is
    complete up to its own last message. The whole topic is then complete up to the earliest
    of those. Continuing from there may resend a few purchases, which the worker ignores,
    but it can never skip one.

    Only the replay's own messages count, since anyone else's could be broken or misdated. If a
    partition has none among its newest ones, everything is sent again, which is slow but safe.
    """
    consumer = Consumer({"bootstrap.servers": servers, "group.id": "replay-resume"})
    try:
        ends = []
        for partition in range(PARTITIONS):
            newest = _newest_own_message(consumer, topic, partition)
            if newest is None:
                return None
            event = json.loads(newest.value())
            ends.append((event["ts"], event["txn_id"]))
        return min(ends)
    finally:
        consumer.close()


def _newest_own_message(consumer: Consumer, topic: str, partition: int) -> Message | None:
    _, end = consumer.get_watermark_offsets(TopicPartition(topic, partition), timeout=10)
    position, newest = max(0, end - LOOK_BACK), None
    consumer.assign([TopicPartition(topic, partition, position)])
    while position < end:
        message = consumer.poll(10)
        if message is None:
            raise TimeoutError(f"Could not read the end of partition {partition}")
        if message.error():
            raise KafkaException(message.error())
        if OWN in (message.headers() or []):
            newest = message
        position = message.offset() + 1
    return newest


def replay(path: str | Path, servers: str, topic: str = TOPIC, speed: float = 1440) -> int:
    """Send every purchase the topic does not surely have yet. Returns how many were sent.

    If this fails or is stopped halfway, just run it again. It never trusts its own memory of
    what was sent; it looks at what really arrived.
    """
    create_topic(servers, topic)
    after = last_delivered(servers, topic)
    log.info("starting %s", f"after {after[0]}" if after else "from the beginning")

    failures = []

    def delivered(error, _message) -> None:
        if error:
            failures.append(error)

    # Idempotence keeps the order, drops duplicates when the client retries, and stops with an
    # error if Kafka ever loses a message it had confirmed.
    producer = Producer({"bootstrap.servers": servers, "enable.idempotence": True})
    sent, day = 0, None
    for row in paced(read_rows(path, after), speed):
        if row["ts"].date() != day:
            day = row["ts"].date()
            log.info("simulated day %s, %d sent so far", day, sent)
        while True:
            try:
                producer.produce(
                    topic, encode(row), row["card"], on_delivery=delivered, headers=[OWN]
                )
                break
            except BufferError:  # the local queue is full, so let it drain a little
                producer.poll(0.5)
        producer.poll(0)
        if failures:
            raise KafkaException(failures[0])
        sent += 1
    undelivered = producer.flush(30)
    if failures or undelivered:
        raise RuntimeError(f"{len(failures) + undelivered} purchases could not be delivered")
    return sent


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    path = Path(settings.DATA_DIR) / "stream.parquet"
    sent = replay(path, settings.KAFKA_SERVERS, speed=settings.REPLAY_SPEED)
    log.info("finished: the stream is complete, %d sent in this run", sent)


if __name__ == "__main__":
    main()
