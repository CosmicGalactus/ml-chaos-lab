"""Replay the held-back transactions as if they were happening now, and their labels a week later.

By default one simulated day takes one real minute. A purchase never carries its label, because in
real life nobody knows yet whether it is fraud. The label follows seven simulated days later on a
topic of its own, the way a bank learns about fraud once customers complain.

    python -m chaoslab.replay.transactions
"""

import heapq
import json
import logging
import time
from collections import Counter
from collections.abc import Callable, Iterable, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import pyarrow.parquet as pq
from confluent_kafka import KafkaException, Message, Producer

from chaoslab import settings
from chaoslab.chaos.faults import FaultFile, stream_id
from chaoslab.monitoring.clock import SimulatedClock
from chaoslab.stream import (
    LABEL_DELAY,
    MAX_BATCH_BYTES,
    PARTITIONS,
    TOPICS,
    Topics,
    create_topic,
    newest,
    open_viewer,
    parse_time,
    replay_headers,
    replay_time,
)

log = logging.getLogger("replay")


class Outgoing(NamedTuple):
    due: datetime  # simulated time
    txn_id: str
    topic: str
    key: str
    event: dict


def timeline(
    path: str | Path,
    topics: Topics,
    after: Mapping[str, tuple[str, str] | None] | None = None,
) -> Iterator[Outgoing]:
    """Purchases and labels together, in the order in which the bank gets to know them.

    `after` holds the (time, id) of the last message that each topic already has.
    """
    after = after or {}
    return heapq.merge(
        _purchases(path, topics.transactions, after.get(topics.transactions)),
        _labels(path, topics.labels, after.get(topics.labels)),
        key=lambda message: message.due,
    )


def _purchases(path, topic, after) -> Iterator[Outgoing]:
    for row in _rows(path):
        due, txn_id = row["ts"], row["txn_id"]
        if after is None or (due.isoformat(), txn_id) > after:
            del row["is_fraud"]
            dates = {"ts": due.isoformat(), "dob": row["dob"].date().isoformat()}
            yield Outgoing(due, txn_id, topic, row["card"], {**row, **dates})


def _labels(path, topic, after) -> Iterator[Outgoing]:
    for row in _rows(path):
        due, txn_id = row["ts"] + LABEL_DELAY, row["txn_id"]
        if after is None or (due.isoformat(), txn_id) > after:
            label = {"txn_id": txn_id, "is_fraud": bool(row["is_fraud"]), "ts": due.isoformat()}
            yield Outgoing(due, txn_id, topic, txn_id, label)


def _rows(path: str | Path) -> Iterator[dict]:
    """The stream block in time order, read bit by bit to save memory."""
    for batch in pq.ParquetFile(path).iter_batches(batch_size=5_000):
        yield from batch.to_pylist()


def paced(
    messages: Iterable[Outgoing],
    speed: float,
    start: datetime | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Iterator[Outgoing]:
    """Hand over each message when it is due. Speed 1440 turns a day into a minute.

    `start` is the simulated time right now, by default that of the first message. Whatever was
    due before it goes out at once.
    """
    began = None
    for message in messages:
        if began is None:
            began, start = clock(), start or message.due
        # Always measured from the start, so small delays are caught up and never add up.
        wait = began + (message.due - start).total_seconds() / speed - clock()
        if wait > 0:
            sleep(wait)
        yield message


def last_delivered(servers: str, topic: str) -> tuple[str, str] | None:
    """The (time, id) up to which the topic surely has every message, or None.

    Messages are sent in time order and each partition keeps that order, so a partition is
    complete up to its own last message. The whole topic is then complete up to the earliest
    of those. Continuing from there may resend a few, which their readers ignore, but it can
    never skip one.

    Only the replay's own messages count, since anyone else's could be broken or misdated. If a
    partition has none, everything is sent again, which is slow but safe.
    """
    viewer = open_viewer(servers, "replay-resume")
    try:
        ends = [newest(viewer, topic, partition, _time_and_id) for partition in range(PARTITIONS)]
        return None if None in ends else min(ends)
    finally:
        viewer.close()


def _time_and_id(message: Message) -> tuple[str, str] | None:
    """None for messages from others, and for damaged copies of our own.

    Also for one dated later than it was sent. Trusting it would skip everything in between.
    """
    sent_at = replay_time(message)
    if sent_at is None:
        return None
    try:
        event = json.loads(message.value())
        time, txn_id = parse_time(event["ts"]), event["txn_id"]
    except (KeyError, TypeError, ValueError, RecursionError):  # the last one: endless brackets
        return None
    if time is None or time > sent_at or not isinstance(txn_id, str):
        return None
    return time.isoformat(), txn_id


def replay(
    path: str | Path,
    servers: str,
    topics: Topics = TOPICS,
    speed: float = 1440,
    fault_file: str | Path | None = None,
) -> Counter:
    """Send everything the topics do not surely have yet. Returns how many went to each topic.

    If this fails or is stopped halfway, just run it again. It never trusts its own memory of
    what was sent; it looks at what really arrived.
    """
    for topic in topics:
        create_topic(servers, topic)
    after = {topic: last_delivered(servers, topic) for topic in topics}
    # The simulated time goes on from the newest message. Without this, old labels that are sent
    # again would turn the clock back a week.
    start = SimulatedClock(servers, topics).now()
    log.info("starting %s", f"at {start}" if start else "from the beginning")

    failures = []

    def delivered(error, _message) -> None:
        if error:
            failures.append(error)

    # Idempotence keeps the order, drops duplicates when the client retries, and stops with an
    # error if Kafka ever loses a message it had confirmed.
    # It never gives up on a message. Otherwise, after a long outage, a later one could arrive
    # while an earlier one is dropped, and resuming would not notice the gap.
    producer = Producer({
        "bootstrap.servers": servers, "enable.idempotence": True, "message.timeout.ms": 0,
        "batch.size": MAX_BATCH_BYTES // 2,  # stay well below what the topic accepts
    })
    sent, day, simulated_time = Counter(), None, start
    faults = FaultFile(fault_file, stream_id(servers)) if fault_file else None
    for message in paced(timeline(path, topics, after), speed, start):
        event = message.event
        if faults and message.topic == topics.transactions:
            # Only now, when it is due. At night it has been waiting for a while, and a fault that was
            # injected meanwhile would miss it.
            event = faults.change(event, message.due)
        # An overdue message goes out now, so it does not turn the clock back.
        simulated_time = max(simulated_time or message.due, message.due)
        if message.due.date() != day:
            day = message.due.date()
            log.info("simulated day %s, sent so far: %s", day, _describe(sent))
        while True:
            try:
                producer.produce(
                    message.topic, json.dumps(event).encode(), message.key,
                    on_delivery=delivered, headers=replay_headers(simulated_time),
                )
                break
            except BufferError:  # the local queue is full, so let it drain a little
                producer.poll(0.5)
        producer.poll(0)
        if failures:
            raise KafkaException(failures[0])
        sent[message.topic] += 1
    undelivered = producer.flush(30)
    if failures or undelivered:
        raise RuntimeError(f"{len(failures) + undelivered} messages could not be delivered")
    return sent


def _describe(sent: Counter) -> str:
    return ", ".join(f"{count} {topic}" for topic, count in sent.items()) or "nothing"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    path = Path(settings.DATA_DIR) / "stream.parquet"
    sent = replay(
        path, settings.KAFKA_SERVERS, speed=settings.REPLAY_SPEED, fault_file=settings.FAULT_FILE
    )
    log.info("finished: the stream is complete. Sent in this run: %s", _describe(sent))


if __name__ == "__main__":
    main()
