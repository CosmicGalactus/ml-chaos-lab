"""The Kafka topics and how to read them, shared by everything that sends or reads events."""

import socket
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta
from typing import NamedTuple

from confluent_kafka import (
    OFFSET_BEGINNING,
    Consumer,
    KafkaError,
    KafkaException,
    Message,
    TopicPartition,
)
from confluent_kafka.admin import AdminClient, NewTopic
from prometheus_client import Counter

# Purchases on one card always share a partition, so they stay in order. Up to this many
# workers could split the cards between them.
PARTITIONS = 3

LABEL_DELAY = timedelta(days=7)

# A purchase has about 350 bytes. But a compressed message of 33 KB can hold a gigabyte, so without a
# limit a single one could use up the memory of every reader.
MAX_BATCH_BYTES = 100_000

# Clocks are never perfectly equal, and after a restart the replay sends a few messages late.
TIME_TOLERANCE = timedelta(minutes=30)
WRONG_TIME = Counter(
    "chaoslab_wrong_time_total", "Messages whose own time is not when they were sent", ["topic"]
)


class Topics(NamedTuple):
    transactions: str = "transactions"
    labels: str = "labels"  # whether each purchase was fraud, which is known a week later


TOPICS = Topics()


class StalePositionError(RuntimeError):
    """The saved position is not the one that this reader last saw.

    Either another reader has taken over, or older data was restored. Carrying on would skip or
    repeat messages, so the reader must start again from the saved position.
    """


def create_topic(servers: str, topic: str) -> None:
    """Create the topic unless it already exists."""
    # Keep events forever: if Redis or PostgreSQL is ever lost, reading them again rebuilds it.
    config = {"retention.ms": "-1", "max.message.bytes": str(MAX_BATCH_BYTES)}
    new = NewTopic(topic, PARTITIONS, replication_factor=1, config=config)
    admin = AdminClient({"bootstrap.servers": servers})  # must outlive the request below
    try:
        admin.create_topics([new])[topic].result(30)
    except KafkaException as error:
        if error.args[0].code() != KafkaError.TOPIC_ALREADY_EXISTS:
            raise


def open_consumer(
    servers: str, topic: str, reader: str, last_offset: Callable[[int], int | None]
) -> Consumer:
    """Read a topic from wherever the reader's saved results end.

    `last_offset` tells, per partition, the last event those results include. It is stored together
    with them, so the two can never disagree, whatever crashes or is erased.
    """

    def start_after_saved_results(consumer, partitions) -> None:
        for partition in partitions:
            saved = last_offset(partition.partition)
            partition.offset = OFFSET_BEGINNING if saved is None else saved + 1
        consumer.assign(partitions)

    consumer = Consumer({
        "bootstrap.servers": servers,
        "group.id": f"{topic}-{reader}",
        # A restarted program keeps its name, so Kafka gives it its partitions back at once. If
        # one is gone for good, the others take over its partitions after ten seconds.
        "group.instance.id": socket.gethostname(),
        "session.timeout.ms": 10_000,
        "enable.auto.commit": False,
        # If the saved position is not in the topic, stop. Starting over quietly would mix two
        # different streams.
        "auto.offset.reset": "error",
    })
    consumer.subscribe([topic], on_assign=start_after_saved_results)
    return consumer


def open_viewer(servers: str, name: str) -> Consumer:
    """For a quick look at the topics. It leaves no trace, so it cannot pass for a real reader."""
    return Consumer({
        "bootstrap.servers": servers,
        "group.id": name,
        "enable.auto.commit": False,
        # At the end of a partition Kafka would otherwise wait half a second for something new.
        "fetch.wait.max.ms": 10,
    })


def newest[T](
    viewer: Consumer, topic: str, partition: int, read: Callable[[Message], T | None]
) -> T | None:
    """What `read` makes of the newest message that it accepts, or None if it accepts none.

    Usually that is the very last one. But others may write here too, so this looks back ever
    further until one turns up.
    """
    start, end = viewer.get_watermark_offsets(TopicPartition(topic, partition), timeout=10)
    count = 100
    while end > start:
        first, found = max(start, end - count), None
        for message in _messages(viewer, topic, partition, first, end):
            result = read(message)
            found = found if result is None else result
        if found is not None:
            return found
        end, count = first, count * 10
    return None


def _messages(viewer, topic, partition, first, end) -> Iterator[Message]:
    viewer.assign([TopicPartition(topic, partition, first)])
    while first < end:
        message = viewer.poll(10)
        if message is None:
            raise TimeoutError(f"Could not read the end of {topic}, partition {partition}")
        if is_unreadable(message):
            first += 1
            viewer.assign([TopicPartition(topic, partition, first)])
            continue
        if message.error():
            raise KafkaException(message.error())
        first = message.offset() + 1
        yield message


def is_unreadable(message: Message) -> bool:
    """Whether this stands for messages that cannot be unpacked, for example because they would be
    larger than 100 MB. The client would report them again for ever, see `step_over`."""
    return bool(message.error()) and message.error().code() == KafkaError._BAD_COMPRESSION


def step_over(consumer: Consumer, unreadable: dict[int, str], done: dict[int, int | None]) -> dict[int, int]:
    """Leave out one offset in each partition where something cannot be unpacked, and go on after it.

    `unreadable` holds the topic for each such partition, and `done` the last offset that was read
    there. Returns the offsets that were left out. If there are several in one batch, the client
    reports the next one, and so on until the batch is over.
    """
    skipped = {}
    for partition, topic in unreadable.items():
        last = done.get(partition)
        skipped[partition] = 0 if last is None else last + 1
        consumer.seek(TopicPartition(topic, partition, skipped[partition] + 1))
    return skipped


def replay_headers(simulated_time: datetime) -> list[tuple[str, bytes]]:
    """What the replay writes on every message, to tell its own from anyone else's."""
    return [("sender", b"replay"), ("simulated_time", simulated_time.isoformat().encode())]


def is_from_replay(message: Message) -> bool:
    return _headers(message).get("sender") == b"replay"


def replay_time(message: Message) -> datetime | None:
    """The simulated time at which the replay sent this, or None if it came from elsewhere."""
    return parse_time(_headers(message).get("simulated_time")) if is_from_replay(message) else None


def parse_time(text: str | bytes | None) -> datetime | None:
    """A simulated time, or None if this is not one. Simulated times never have a zone."""
    try:
        time = datetime.fromisoformat(text.decode() if isinstance(text, bytes) else text)
    except (TypeError, ValueError):
        return None
    # Far outside, simple sums with days would fail.
    return time if time.tzinfo is None and 1900 < time.year < 2200 else None


def _headers(message: Message) -> dict[str, bytes | None]:
    try:
        return dict(message.headers() or [])
    except UnicodeDecodeError:  # the replay never writes such a header, so it is someone else's
        return {}
