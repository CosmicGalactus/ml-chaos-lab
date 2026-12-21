"""The whole path with real services: replay -> Kafka -> worker -> PostgreSQL."""

import time

import numpy as np
import pandas as pd
import pytest
import redis
from confluent_kafka import KafkaException, Producer

from chaoslab.features.card import FEATURES
from chaoslab.replay.transactions import replay
from chaoslab.serving.worker import open_consumer, step

SERVERS = "127.0.0.1:19092"
FAST = 1e9  # no waiting between purchases


@pytest.fixture
def stream(run):
    return run["root"] / "processed" / "stream.parquet"


def work(worker, topic, events):
    """Run a fresh worker until it has handled `events` events, and check that no more follow."""
    consumer, handled, deadline = open_consumer(SERVERS, worker.cards, topic), 0, time.monotonic() + 30
    try:
        while handled < events and time.monotonic() < deadline:
            handled += step(consumer, worker).total()
        assert handled + step(consumer, worker).total() == events
    finally:
        consumer.close()


def test_restarting_the_replay_and_the_worker_loses_and_repeats_nothing(
    worker, topic, stream, query, offline, tmp_path
):
    first_part = pd.read_parquet(stream).head(300)
    first_part.to_parquet(tmp_path / "part.parquet")
    assert replay(tmp_path / "part.parquet", SERVERS, topic, FAST) == 300
    work(worker, topic, 300)

    sent = replay(stream, SERVERS, topic, FAST)  # continues, perhaps resending a few to be sure
    assert len(offline) - 300 <= sent < len(offline)
    work(worker, topic, sent)

    stored = query("SELECT txn_id, features FROM predictions")
    assert len(stored) == len(offline)
    numeric = [f for f in FEATURES if f != "category"]
    np.testing.assert_allclose(
        pd.DataFrame([r[1] for r in stored])[numeric].astype(float),
        offline.loc[[r[0] for r in stored], numeric].astype(float),
        rtol=1e-12,
    )


def test_events_from_other_senders_do_not_confuse_a_restarted_replay(
    worker, topic, stream, query, offline, tmp_path
):
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    replay(tmp_path / "part.parquet", SERVERS, topic, FAST)
    other = Producer({"bootstrap.servers": SERVERS})
    for partition in range(3):
        other.produce(topic, b'{"ts": "2099-01-01T00:00:00", "txn_id": "z"}', partition=partition)
        if partition:
            other.produce(topic, b"broken", partition=partition)
    other.flush(10)

    sent = replay(stream, SERVERS, topic, FAST)
    assert len(offline) - 300 <= sent < len(offline)
    work(worker, topic, 300 + 5 + sent)
    assert query("SELECT count(*) FROM predictions") == [(len(offline),)]


def test_nothing_is_sent_again_once_the_stream_is_complete(worker, topic, stream, offline):
    replay(stream, SERVERS, topic, FAST)
    assert replay(stream, SERVERS, topic, FAST) < 20  # only the few it cannot be sure about


def test_if_redis_loses_its_last_moments_the_worker_rereads_them(
    worker, topic, stream, query, tmp_path, redis_url
):
    """Redis may lose its last second in a crash. Kafka still has it, so nothing is lost."""
    store = redis.Redis.from_url(redis_url)
    pd.read_parquet(stream).head(200).to_parquet(tmp_path / "early.parquet")
    replay(tmp_path / "early.parquet", SERVERS, topic, FAST)
    work(worker, topic, 200)
    backup = {key: store.get(key) for key in store.scan_iter()}

    sent = replay(stream, SERVERS, topic, FAST)
    work(worker, topic, sent)
    expected = worker.cards.load(pd.read_parquet(stream)["card"]).to_dict()
    predictions = query("SELECT * FROM predictions ORDER BY txn_id")

    store.flushdb()
    store.mset(backup)
    work(worker, topic, sent)
    assert worker.cards.load(pd.read_parquet(stream)["card"]).to_dict() == expected
    assert query("SELECT * FROM predictions ORDER BY txn_id") == predictions


def test_the_replacement_for_a_crashed_worker_starts_at_once(worker, topic, stream, tmp_path):
    """A crashed worker never says goodbye, and Kafka would wait 45 seconds to be sure it is gone."""
    pd.read_parquet(stream).head(300).to_parquet(tmp_path / "part.parquet")
    replay(tmp_path / "part.parquet", SERVERS, topic, FAST)
    crashed, handled = open_consumer(SERVERS, worker.cards, topic), 0
    while handled < 300:
        handled += step(crashed, worker).total()

    sent = replay(stream, SERVERS, topic, FAST)
    started = time.monotonic()
    work(worker, topic, sent)
    assert time.monotonic() - started < 10


def test_a_position_that_kafka_no_longer_has_stops_the_worker(worker, topic):
    """Starting over quietly would count old purchases twice."""
    worker.cards.save(worker.cards.load([]), {0: 10_000})
    consumer = open_consumer(SERVERS, worker.cards, topic)
    with pytest.raises(KafkaException):
        for _ in range(100):
            step(consumer, worker)
    consumer.close()
