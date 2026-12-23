"""The whole path with real services: replay -> Kafka -> worker -> PostgreSQL."""

import json
import time
import uuid
from datetime import datetime, timedelta

import numpy as np
import pandas as pd
import pytest
import redis
from confluent_kafka import Consumer, KafkaException, Producer, TopicPartition
from confluent_kafka.admin import AdminClient, ConfigResource
from prometheus_client import REGISTRY

from chaoslab.features.card import FEATURES
from chaoslab.replay.transactions import last_delivered, replay
from chaoslab.serving.worker import step
from chaoslab.stream import LABEL_DELAY, PARTITIONS, open_consumer, replay_headers

SERVERS = "127.0.0.1:19092"
FAST = 1e9  # no waiting between purchases


@pytest.fixture
def stream(run):
    return run["root"] / "processed" / "stream.parquet"


def send(path, topics):
    """Replay without any waiting. Says how many purchases were sent."""
    return replay(path, SERVERS, topics, FAST)[topics.transactions]


def read_purchases(worker, topics):
    return open_consumer(SERVERS, topics.transactions, "worker", worker.cards.position)


def work(worker, topics, events):
    """Run a fresh worker until it has handled `events` events, and check that no more follow."""
    consumer, handled, deadline = read_purchases(worker, topics), 0, time.monotonic() + 30
    try:
        while handled < events and time.monotonic() < deadline:
            handled += step(consumer, worker).total()
        assert handled + step(consumer, worker).total() == events
    finally:
        consumer.close()


def test_restarting_the_replay_and_the_worker_loses_and_repeats_nothing(
    worker, topics, stream, query, offline, tmp_path
):
    first_part = pd.read_parquet(stream).head(300)
    first_part.to_parquet(tmp_path / "part.parquet")
    assert send(tmp_path / "part.parquet", topics) == 300
    work(worker, topics, 300)

    sent = send(stream, topics)  # continues, perhaps resending a few to be sure
    assert len(offline) - 300 <= sent < len(offline)
    work(worker, topics, sent)

    stored = query("SELECT txn_id, features FROM predictions")
    assert len(stored) == len(offline)
    numeric = [f for f in FEATURES if f != "category"]
    np.testing.assert_allclose(
        pd.DataFrame([r[1] for r in stored])[numeric].astype(float),
        offline.loc[[r[0] for r in stored], numeric].astype(float),
        rtol=1e-12,
    )


def test_a_restarted_replay_continues_the_labels_too(topics, stream, tmp_path):
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    assert replay(tmp_path / "part.parquet", SERVERS, topics, FAST)[topics.labels] == 300
    everything = len(pd.read_parquet(stream))
    assert everything - 300 <= replay(stream, SERVERS, topics, FAST)[topics.labels] < everything
    assert replay(stream, SERVERS, topics, FAST)[topics.labels] < 20


def test_events_from_other_senders_do_not_confuse_a_restarted_replay(
    worker, topics, stream, query, offline, tmp_path
):
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    send(tmp_path / "part.parquet", topics)
    other = Producer({"bootstrap.servers": SERVERS})
    for partition in range(3):
        other.produce(topics.transactions, b'{"ts": "2099-01-01T00:00:00", "txn_id": "z"}', partition=partition)
        if partition:
            other.produce(topics.transactions, b"broken", partition=partition)
    other.flush(10)

    sent = send(stream, topics)
    assert len(offline) - 300 <= sent < len(offline)
    work(worker, topics, 300 + 5 + sent)
    assert query("SELECT count(*) FROM predictions") == [(len(offline),)]


def test_resuming_trusts_only_the_partition_that_is_furthest_behind(topics):
    """After a kill, one partition may lack messages that the others already have."""
    producer = Producer({"bootstrap.servers": SERVERS})
    for partition, minute in enumerate((8, 4, 9)):
        event = {"ts": f"2020-10-03T00:0{minute}:00", "txn_id": f"t{minute}"}
        producer.produce(topics.transactions, json.dumps(event).encode(), partition=partition,
                         headers=replay_headers(datetime(2020, 10, 3, 0, minute)))
    producer.flush(10)
    assert last_delivered(SERVERS, topics.transactions) == ("2020-10-03T00:04:00", "t4")


def test_purchases_dated_too_late_do_not_make_a_restarted_replay_skip_the_next_ones(topics):
    producer = Producer({"bootstrap.servers": SERVERS})
    for partition in range(PARTITIONS):
        for minute, ts in ((1, "2020-10-03T00:01:00"), (2, "2020-10-03T05:02:00")):
            producer.produce(topics.transactions, json.dumps({"ts": ts, "txn_id": "t"}).encode(),
                             partition=partition, headers=replay_headers(datetime(2020, 10, 3, 0, minute)))
    producer.flush(10)
    assert last_delivered(SERVERS, topics.transactions) == ("2020-10-03T00:01:00", "t")


def test_a_restarted_replay_goes_on_at_the_newest_time_it_reached(topics, stream, monkeypatch, tmp_path):
    """Not at that of the oldest label still to be sent, which would hold up the purchases."""
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    replay(tmp_path / "part.parquet", SERVERS, topics, FAST)
    starts = []

    def paced(messages, speed, start, **options):
        starts.append(start)
        return iter(())

    monkeypatch.setattr("chaoslab.replay.transactions.paced", paced)
    replay(stream, SERVERS, topics, FAST)
    last_label = pd.read_parquet(stream)["ts"].iloc[299] + LABEL_DELAY
    assert timedelta(0) <= last_label - starts[0] < timedelta(hours=12)


DAMAGED = {
    "a copy with a broken body": (b'{"amount": "x"}', replay_headers(datetime(2020, 10, 9))),
    "a copy without a body": (None, replay_headers(datetime(2020, 10, 9))),
    "an unreadable time": (b"{}", [("sender", b"replay"), ("simulated_time", b"soon")]),
    "a time with a zone": (b"{}", [("sender", b"replay"), ("simulated_time", b"2020-10-09T00:00:00+05:30")]),
    "no time": (b"{}", [("sender", b"replay")]),
    "endless brackets": (b"[" * 50_000, replay_headers(datetime(2020, 10, 9))),
    "a time far in the future": (b"{}", replay_headers(datetime(9999, 1, 1))),
    "a time long ago": (b"{}", replay_headers(datetime(1, 1, 1))),
}


@pytest.mark.parametrize("value, headers", DAMAGED.values(), ids=DAMAGED)
def test_a_damaged_message_does_not_keep_the_replay_from_continuing(
    topics, stream, tmp_path, value, headers
):
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    send(tmp_path / "part.parquet", topics)
    other = Producer({"bootstrap.servers": SERVERS})
    for topic in topics:
        for partition in range(PARTITIONS):
            other.produce(topic, value, partition=partition, headers=headers)
    other.flush(10)
    everything = len(pd.read_parquet(stream))
    assert everything - 300 <= send(stream, topics) < everything


def enormous(topic, codec, megabytes):
    """A few kilobytes that unpack to this. Returns Kafka's error, if it refuses them."""
    result = []
    sender = Producer({"bootstrap.servers": SERVERS, "compression.type": codec, "message.max.bytes": 200_000_000})
    sender.produce(topic, b" " * (megabytes * 2**20), partition=0, on_delivery=lambda error, _: result.append(error))
    sender.flush(30)
    return result[0] and result[0].name()


def test_enormous_messages_are_refused_or_stepped_over(worker, topics, stream, offline, query, tmp_path):
    """Such a message is small until someone unpacks it. It must neither eat up the memory of a reader
    nor stop it for good."""
    assert enormous(topics.transactions, "gzip", 120) == "MSG_SIZE_TOO_LARGE"
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    send(tmp_path / "part.parquet", topics)
    for _ in range(2):
        assert enormous(topics.transactions, "zstd", 101) is None

    sent = send(stream, topics)  # a restarted replay looks past them
    assert len(offline) - 300 <= sent < len(offline)
    work(worker, topics, 300 + 2 + sent)
    assert query("SELECT count(*) FROM predictions") == [(len(offline),)]
    assert query("SELECT detail, payload FROM rejected_events") == [("event: cannot be unpacked", b"")] * 2


def test_a_replay_buried_under_foreign_messages_still_knows_the_time(topics, stream, tmp_path):
    """One partition full of someone else's messages must not turn the clock back to the first day."""
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    send(tmp_path / "part.parquet", topics)
    other = Producer({"bootstrap.servers": SERVERS})
    for _ in range(1_500):
        other.produce(topics.transactions, b"{}", partition=1)
    other.flush(10)
    assert len(pd.read_parquet(stream)) - 300 <= send(stream, topics) < len(pd.read_parquet(stream))


def test_the_replay_knows_the_time_even_if_one_partition_has_nothing_from_it(topics, stream, monkeypatch):
    """That happens when it stops right after the start. Everything is sent again, but at once."""
    producer, starts = Producer({"bootstrap.servers": SERVERS}), []
    event = json.dumps({"ts": "2020-10-05T00:00:00", "txn_id": "a"}).encode()
    producer.produce(topics.transactions, event, partition=0, headers=replay_headers(datetime(2020, 10, 5)))
    producer.flush(10)
    monkeypatch.setattr("chaoslab.replay.transactions.paced",
                        lambda messages, speed, start: starts.append(start) or iter(()))
    replay(stream, SERVERS, topics, FAST)
    assert starts == [datetime(2020, 10, 5)]


def test_kafka_writes_to_disk_before_it_confirms(topics):
    """The image for developers does not, and would lose confirmed purchases in a crash."""
    admin = AdminClient({"bootstrap.servers": SERVERS})
    topic = ConfigResource(ConfigResource.Type.TOPIC, topics.transactions)
    config = admin.describe_configs([topic])[topic].result(10)
    assert config["write.caching"].value == "false"
    assert config["retention.ms"].value == "-1"  # everything can be rebuilt from Kafka, however old it is


def test_kafka_refuses_transactions(topics):
    """Their end markers take up offsets without being messages. To the worker, such a gap looks
    like lost purchases, so it would stop for good."""
    other = Producer({"bootstrap.servers": SERVERS, "transactional.id": uuid.uuid4().hex})
    with pytest.raises(KafkaException):
        other.init_transactions(3)


def test_nothing_is_sent_again_once_the_stream_is_complete(worker, topics, stream, offline):
    send(stream, topics)
    assert send(stream, topics) < 20  # only the few it cannot be sure about


def test_if_redis_loses_its_last_moments_the_worker_rereads_them(
    worker, topics, stream, query, tmp_path, redis_url
):
    """Redis may lose its last second in a crash. Kafka still has it, so nothing is lost."""
    store = redis.Redis.from_url(redis_url)
    pd.read_parquet(stream).head(200).to_parquet(tmp_path / "early.parquet")
    send(tmp_path / "early.parquet", topics)
    work(worker, topics, 200)
    backup = {key: store.get(key) for key in store.scan_iter()}

    sent = send(stream, topics)
    work(worker, topics, sent)
    expected = worker.cards.load(pd.read_parquet(stream)["card"]).to_dict()
    predictions = query("SELECT * FROM predictions ORDER BY txn_id")

    store.flushdb()
    store.mset(backup)
    work(worker, topics, sent)
    assert worker.cards.load(pd.read_parquet(stream)["card"]).to_dict() == expected
    assert query("SELECT * FROM predictions ORDER BY txn_id") == predictions


def test_the_replacement_for_a_crashed_worker_starts_at_once(worker, topics, stream, tmp_path):
    """A crashed worker never says goodbye, and Kafka would wait 45 seconds to be sure it is gone."""
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    send(tmp_path / "part.parquet", topics)
    crashed, handled, deadline = read_purchases(worker, topics), 0, time.monotonic() + 30
    while handled < 300 and time.monotonic() < deadline:
        handled += step(crashed, worker).total()

    sent = send(stream, topics)
    started = time.monotonic()
    work(worker, topics, sent)
    assert time.monotonic() - started < 10


def test_a_position_that_kafka_no_longer_has_stops_the_worker(worker, topics):
    """Starting over quietly would count old purchases twice."""
    worker.cards.save(worker.cards.load([]), {0: 10_000})
    consumer = read_purchases(worker, topics)
    with pytest.raises(KafkaException):
        for _ in range(100):
            step(consumer, worker)
    consumer.close()


def test_the_worker_tells_kafka_how_far_it_is(worker, topics, stream):
    """It does not rely on this itself, but the backlog on the dashboard does."""
    work(worker, topics, send(stream, topics))
    reader = Consumer({"bootstrap.servers": SERVERS, "group.id": f"{topics.transactions}-worker"})
    partitions = [TopicPartition(topics.transactions, p) for p in range(PARTITIONS)]
    committed = {p.partition: p.offset for p in reader.committed(partitions, timeout=10)}
    reader.close()
    assert committed == {p: worker.cards.position(p) + 1 for p in range(PARTITIONS)}


def test_the_worker_checks_each_time_against_the_one_on_the_message(worker, topics, stream, query):
    purchase = pd.read_parquet(stream).iloc[0]
    event = {**purchase.drop("is_fraud"), "dob": str(purchase["dob"].date())}
    producer = Producer({"bootstrap.servers": SERVERS})
    for i, ts in enumerate((purchase["ts"] + timedelta(days=365), purchase["ts"])):
        value = json.dumps({**event, "txn_id": f"t{i}", "ts": ts.isoformat()}).encode()
        producer.produce(topics.transactions, value, partition=0, headers=replay_headers(purchase["ts"]))
    producer.flush(10)
    work(worker, topics, 2)
    assert query("SELECT txn_id FROM predictions") == [("t1",)]


def test_the_delay_is_in_seconds_and_includes_storing(worker, topics, stream, monkeypatch):
    purchase = pd.read_parquet(stream).iloc[0]
    event = {**purchase.drop("is_fraud"), "ts": purchase["ts"].isoformat(), "dob": str(purchase["dob"].date())}
    sent, save = time.time() - 20, worker.database.save
    producer = Producer({"bootstrap.servers": SERVERS})
    producer.produce(topics.transactions, json.dumps(event).encode(), timestamp=int(sent * 1000))
    producer.flush(10)
    monkeypatch.setattr(worker.database, "save", lambda *args: (time.sleep(1), save(*args)))
    before = REGISTRY.get_sample_value("chaoslab_delay_seconds_sum")
    work(worker, topics, 1)
    measured = REGISTRY.get_sample_value("chaoslab_delay_seconds_sum") - before
    assert 21 < measured < time.time() - sent + 0.1
