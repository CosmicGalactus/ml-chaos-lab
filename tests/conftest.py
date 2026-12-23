import json
import os
import shutil
import socket
import uuid
from datetime import datetime, timedelta

import pandas as pd
import psycopg
import pytest
import redis
import yaml
from confluent_kafka.admin import AdminClient
from test_rules import HEALTHY

from chaoslab.config import load_config
from chaoslab.data.load import load_raw
from chaoslab.data.prepare import prepare
from chaoslab.data.sample import write_sample
from chaoslab.data.validate import clean
from chaoslab.features.card import build_features
from chaoslab.recovery.incidents import Incidents
from chaoslab.recovery.recover import Recovery
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.card_store import CardStore
from chaoslab.serving.database import Database
from chaoslab.serving.export import build
from chaoslab.serving.releases import Releases
from chaoslab.serving.scorer import Scorer
from chaoslab.serving.worker import Worker
from chaoslab.stream import Topics, create_topic
from chaoslab.training.train import train

KAFKA = "127.0.0.1:19092"

# For a platform whose numbers are made up, one round every two hours.
START = datetime(2020, 11, 1)
MODEL = Bundle({"model": "fraud-unit", "version": "1", "run_id": "a"}, {}, b"")
NORMAL = {**HEALTHY, "canary": None, "alert_share[1]": 0.009, "expected_alert_share[1]": 0.008}


@pytest.fixture
def make_txns():
    """Build a small transaction table; each row overrides sensible defaults."""

    def _make(*rows):
        base = {
            "ts": "2020-01-01 12:00:00", "card": "A", "amount": 10.0, "category": "grocery_pos",
            "home_lat": 28.6, "home_long": 77.2, "merch_lat": 28.6, "merch_long": 77.2,
            "dob": "1990-01-01", "is_fraud": 0,
        }
        df = pd.DataFrame([{**base, "txn_id": f"t{i}", **r} for i, r in enumerate(rows)])
        df["ts"] = pd.to_datetime(df["ts"], format="ISO8601")
        df["dob"] = pd.to_datetime(df["dob"])
        return df

    return _make


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    write_sample(root / "sample.csv", n_cards=40, days=60, seed=1)
    config = {
        "name": "unit", "raw_files": [str(root / "sample.csv")],
        "processed_dir": str(root / "processed"),
        "split": {"train": 0.6, "valid": 0.15, "test": 0.1}, "alerts_per_day": 3,
        "tracking_uri": f"sqlite:///{root}/mlflow.db", "artifact_dir": str(root / "artifacts"),
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return {"root": root, "config": path, "report": prepare(path), "first": train(path), "second": train(path)}


@pytest.fixture(scope="session")
def bundle(run):
    """The exported champion, version 1."""
    return build(load_config(run["config"]))


@pytest.fixture(scope="session")
def scorer(bundle):
    return Scorer.open(bundle)


@pytest.fixture(scope="session")
def bad_candidate(run, tmp_path_factory):
    """A copy of the registry in which version 3, trained on shuffled labels, is the candidate."""
    root = tmp_path_factory.mktemp("bad")
    shutil.copy(run["root"] / "mlflow.db", root / "mlflow.db")
    config = {**yaml.safe_load(run["config"].read_text()), "tracking_uri": f"sqlite:///{root}/mlflow.db"}
    (root / "config.yaml").write_text(yaml.safe_dump(config))
    train(root / "config.yaml", shuffle_labels=True)
    return root


@pytest.fixture
def lab(bad_candidate, tmp_path):
    """The configuration of a registry that a test may change."""
    shutil.copy(bad_candidate / "mlflow.db", tmp_path / "mlflow.db")
    config = load_config(bad_candidate / "config.yaml")
    return {**config, "tracking_uri": f"sqlite:///{tmp_path}/mlflow.db"}


def as_version(bundle, version, **info):
    """The same model under another number, as if it had been trained again."""
    return bundle._replace(info={**bundle.info, "version": version, "run_id": f"run-{version}", **info})


@pytest.fixture(scope="session")
def offline(run):
    """The stream block's features computed the offline way: one pass over the raw file."""
    df, _ = clean(load_raw([run["root"] / "sample.csv"]))
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet")
    return build_features(df).tail(len(stream)).set_index(stream["txn_id"])


@pytest.fixture(scope="session")
def known_card(run):
    """A card that already has history when the stream begins."""
    return next(iter(json.loads((run["root"] / "processed" / "cards.json").read_text())))


def missing(service: str, why: str) -> None:
    """Without the service, skip on a laptop but fail in CI, where it must be running."""
    message = f"{service}: {why}. Try: docker compose up -d --wait redis postgres redpanda"
    pytest.fail(message) if os.environ.get("CI") else pytest.skip(message)


def need(service: str, port: int) -> None:
    try:
        socket.create_connection(("127.0.0.1", port), timeout=2).close()
    except OSError:
        missing(service, "not running")


@pytest.fixture
def redis_url():
    """Real Redis, on a numbered database that the live platform (number 0) never uses."""
    need("Redis", 6379)
    url = f"redis://127.0.0.1:6379/{os.environ.get('TEST_REDIS_DB', '15')}"
    empty_our_redis(redis.Redis.from_url(url))
    return url


def empty_our_redis(database: redis.Redis) -> None:
    """Someone may run a Redis of their own on this port. Its data must survive our tests."""
    foreign = [key for key in database.scan_iter(count=1_000) if not key.startswith((b"card:", b"cards:", b"position:"))]
    if foreign:
        missing("Redis", "there is another one with data that is not ours")
    database.flushdb()


@pytest.fixture
def empty_cards(redis_url):
    return CardStore(redis_url)


@pytest.fixture
def cards(empty_cards, run):
    """Redis holding what is known about each card when the stream begins."""
    empty_cards.seed(run["root"] / "processed" / "cards.json")
    return empty_cards


@pytest.fixture
def database_url():
    """A throwaway database on the real server, so the live platform's rows are never touched."""
    need("PostgreSQL", 5432)
    try:
        psycopg.connect("postgresql://chaoslab:chaoslab@127.0.0.1:5432/chaoslab", connect_timeout=5).close()
    except psycopg.OperationalError:
        missing("PostgreSQL", "there is another one that does not know us")
    server, name = "postgresql://chaoslab:chaoslab@127.0.0.1:5432", f"test_{uuid.uuid4().hex[:12]}"
    with psycopg.connect(f"{server}/chaoslab", autocommit=True) as admin:
        admin.execute(f"CREATE DATABASE {name}")
        yield f"{server}/{name}"
        admin.execute(f"DROP DATABASE {name} WITH (FORCE)")


@pytest.fixture
def database(database_url):
    return Database(database_url)


@pytest.fixture
def releases(database, database_url):
    """The release log of a platform that has not started yet."""
    return Releases(database_url)


@pytest.fixture
def worker(bundle, cards, database, releases):
    """A platform that has just started with version 1."""
    releases.start(bundle)
    return Worker(cards, database)


@pytest.fixture
def query(database_url):
    def _query(sql):
        with psycopg.connect(database_url) as connection:
            return connection.execute(sql).fetchall()

    return _query


@pytest.fixture
def topics():
    """Throwaway topics, deleted afterwards."""
    need("Redpanda", 19092)
    name = f"test-{uuid.uuid4().hex[:12]}"
    topics = Topics(name, f"{name}-labels")
    for topic in topics:
        create_topic(KAFKA, topic)
    yield topics
    admin = AdminClient({"bootstrap.servers": KAFKA})
    for deleted in admin.delete_topics(list(topics)).values():
        deleted.result(10)


class Platform:
    """A platform without a worker and a monitor. It says itself what they would have measured."""

    def __init__(self, url, database, releases):
        self.url, self.database, self.releases = url, database, releases
        self.incidents, self.now = Incidents(url), START
        self.restart()

    def restart(self, **options):
        self.recovery = Recovery(self.url, **options)

    def measure(self, hours=2.0, without=(), **more):
        """One more round, that recovery has not seen yet. What runs is taken from the release log."""
        self.now += timedelta(hours=hours)
        release = self.releases.newest()
        numbers = {**NORMAL, "champion": release.champion, "canary": release.canary, **more}
        self.database.save_round(self.now, {k: v for k, v in numbers.items() if k not in without})
        return self.now

    def look(self, hours=2.0, **more):
        now = self.measure(hours, **more)
        self.recovery.step()
        return now

    def look_for(self, days, **more):
        for _ in range(round(days * 12)):
            self.look(**more)

    def newest(self):
        return self.incidents.all()[-1]

    def is_quiet(self):
        return not self.incidents.all(only_open=True)

    def log(self):
        return [(r.action, r.version, r.reason) for r in self.releases.history()]


@pytest.fixture
def platform(database_url, database, releases):
    releases.start(MODEL)
    return Platform(database_url, database, releases)


@pytest.fixture
def trial(platform):
    platform.releases.canary(as_version(MODEL, "2"), 0.1)
    return platform
