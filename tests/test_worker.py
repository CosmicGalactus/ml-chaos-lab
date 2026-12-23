"""The stream worker with real Redis and PostgreSQL. test_stream.py adds Kafka."""

import json
import time
from datetime import datetime
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest
from conftest import as_version
from prometheus_client import REGISTRY, CollectorRegistry, generate_latest

from chaoslab.features.card import FEATURES
from chaoslab.serving.card_store import DifferentDataError
from chaoslab.serving.releases import Releases
from chaoslab.serving.scorer import BrokenModelError
from chaoslab.serving.worker import (
    Event,
    Heartbeat,
    LostDatabaseError,
    Worker,
    install_first_release,
    main,
)
from chaoslab.stream import StalePositionError


def event(offset, partition=0, sent_at=None, **changes):
    purchase = {
        "txn_id": f"n{offset}", "ts": "2030-01-01T12:00:00", "card": "new-card", "amount": 25.0,
        "category": "travel", "home_lat": 28.6, "home_long": 77.2, "merch_lat": 28.7,
        "merch_long": 77.1, "dob": "1990-01-01", **changes,
    }
    return Event(partition, offset, json.dumps(purchase).encode(), sent_at)


def counts_last_hour(query):
    return dict(query("SELECT txn_id, (features->>'count_1h')::int FROM predictions"))


def test_streamed_features_and_scores_equal_the_offline_ones(worker, scorer, run, offline, query):
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet")
    rows = stream.drop(columns="is_fraud").to_dict("records")
    events = [
        event(i, **{**row, "ts": row["ts"].isoformat(), "dob": str(row["dob"].date())})
        for i, row in enumerate(rows)
    ]
    for start in range(0, len(events), 100):
        worker.process(events[start:start + 100])

    stored = query("SELECT txn_id, features, score, model_version FROM predictions")
    assert sorted(r[0] for r in stored) == sorted(stream["txn_id"])
    assert {r[3] for r in stored} == {"1"}
    expected = offline.loc[[r[0] for r in stored], FEATURES].reset_index(drop=True)
    live = pd.DataFrame([r[1] for r in stored])[FEATURES]
    numeric = [f for f in FEATURES if f != "category"]
    # Sines and cosines may round differently in the last digit, so allow for that alone.
    np.testing.assert_allclose(
        live[numeric].astype(float), expected[numeric].astype(float), rtol=1e-12
    )
    np.testing.assert_allclose(
        [r[2] for r in stored], scorer.model.predict_proba(expected)[:, 1], rtol=1e-9
    )


# ---- the first start ---------------------------------------------------------------------------


@pytest.fixture
def champion_file(bundle, tmp_path):
    bundle.write(tmp_path / "champion.zip")
    return tmp_path / "champion.zip"


def test_a_fresh_platform_starts_with_the_exported_champion(releases, cards, champion_file):
    release = install_first_release(releases, champion_file, cards)
    assert (release.action, release.champion) == ("start", "1")
    champion_file.unlink()  # after that, the release log decides
    assert install_first_release(releases, champion_file, cards) == release


def test_a_model_for_other_data_never_starts(releases, bundle, cards, champion_file):
    """After trying the sample data, the file holds the model of the sample. On the real purchases it
    would give scores that look normal and mean nothing."""
    bundle._replace(info={**bundle.info, "model": "fraud-sample", "data": "other"}).write(champion_file)
    with pytest.raises(DifferentDataError, match="fraud-sample"):
        install_first_release(releases, champion_file, cards)
    assert releases.newest() is None


def test_if_postgresql_is_lost_the_worker_does_not_go_on_as_if_nothing_had_happened(
    worker, champion_file, database_url
):
    """Its position is in Redis. Going on there would leave out all purchases scored before, and
    nobody would notice."""
    worker.process([event(0)])
    for table in ("predictions", "releases", "models"):
        worker.database._connection.execute(f"TRUNCATE {table} CASCADE")
    releases = Releases(database_url)
    with pytest.raises(LostDatabaseError, match="flushall"):
        install_first_release(releases, champion_file, worker.cards)
    assert releases.newest() is None


def test_first_purchase_on_a_card_is_stored_with_empty_history(worker, query):
    worker.process([event(0)])
    [(features,)] = query("SELECT features FROM predictions")
    assert features["count_24h"] == 0 and features["hours_since_last"] is None


def test_bad_events_are_set_aside_with_a_reason_and_the_rest_are_scored(worker, query):
    no_amount = json.loads(event(1).value)
    del no_amount["amount"]
    garbage = b"\xff\x00 not json"
    counts = worker.process([
        Event(0, 0, garbage), Event(0, 1, json.dumps(no_amount).encode()), Event(0, 2, None), event(3),
    ])
    assert counts == {"scored": 1, "invalid": 3}
    assert query("SELECT txn_id FROM predictions") == [("n3",)]
    rejected = query("SELECT reason, detail, payload FROM rejected_events ORDER BY kafka_offset")
    assert {r[0] for r in rejected} == {"invalid"}
    assert rejected[0][2] == garbage
    assert rejected[1][1] == "amount: missing"


@pytest.mark.parametrize("dies_before", ["database", "cards"])
def test_crash_around_either_save_counts_every_purchase_once(worker, query, monkeypatch, dies_before):
    batch = [event(0), event(1, ts="2030-01-01T12:10:00")]

    def power_cut(*_):
        raise ConnectionError("power cut")

    with monkeypatch.context() as patch:
        patch.setattr(getattr(worker, dies_before), "save", power_cut)
        with pytest.raises(ConnectionError):
            worker.process(batch)
    assert worker.cards.position(0) is None  # so Kafka hands over the same batch again
    worker.process(batch)
    worker.process([event(2, ts="2030-01-01T12:20:00")])
    assert counts_last_hour(query) == {"n0": 0, "n1": 1, "n2": 2}


def test_answers_survive_a_crash_even_if_the_model_changes_before_the_restart(
    worker, bundle, releases, query, monkeypatch
):
    """Stored answers count. Nothing is scored twice, and the history is still exact."""
    releases.canary(as_version(bundle, "2"), 0.5)
    batch = [event(i, ts=f"2030-01-01T12:{i:02}:00") for i in range(20)]

    def power_cut(*_):
        raise ConnectionError("power cut")

    with monkeypatch.context() as patch, pytest.raises(ConnectionError):
        patch.setattr(worker.cards, "save", power_cut)
        worker.process(batch)
    before = query("SELECT * FROM predictions ORDER BY kafka_offset")
    assert {row[6] for row in before} == {"1", "2"}  # both had answered
    releases.rollback("2")
    worker.process([*batch, event(20, ts="2030-01-01T12:20:00")])
    after = query("SELECT * FROM predictions ORDER BY kafka_offset")
    assert after[:20] == before
    assert after[20][3]["count_1h"] == 20 and after[20][6] == "1"


def test_during_a_trial_both_answers_of_every_purchase_are_stored(worker, bundle, releases, query):
    strict = as_version(bundle, "2", threshold=0.0)
    releases.canary(strict, 0.5)
    worker.process([event(i, ts=f"2030-01-01T12:{i:02}:00") for i in range(40)])
    rows = query("SELECT model_version, alert, shadow_version, shadow_alert, score = shadow_score, release_id FROM predictions")
    assert set(rows) == {("1", False, "2", True, True, 2), ("2", True, "1", False, True, 2)}


def test_a_broken_new_version_never_stops_the_stream(worker, bundle, releases, query):
    releases.canary(as_version(bundle, "2")._replace(model=b"broken"), 0.5)
    assert worker.process([event(0), event(1, ts="2030-01-01T12:10:00")]) == {"scored": 2}
    assert set(query("SELECT model_version, shadow_version, shadow_score FROM predictions")) == {("1", "2", None)}


def test_a_worker_that_hangs_stops_reporting(monkeypatch):
    """A hanging program never crashes, so nobody would restart it. Kubernetes asks for its metrics
    and restarts it when they fail, and Prometheus shows it as down."""
    registry, heartbeat = CollectorRegistry(), Heartbeat()
    registry.register(heartbeat)
    assert generate_latest(registry) == b""
    now = time.monotonic()
    monkeypatch.setattr("chaoslab.serving.worker.time.monotonic", lambda: now + 61)
    with pytest.raises(RuntimeError, match="stands still"):
        generate_latest(registry)
    heartbeat.beat()
    generate_latest(registry)


def test_the_running_worker_reports_if_it_hangs(monkeypatch):
    """The check is worth nothing if the program does not switch it on."""
    registry = CollectorRegistry()
    monkeypatch.setattr("prometheus_client.REGISTRY", registry)
    for name in ("CardStore", "Database", "Releases", "create_topic", "open_consumer", "install_first_release", "describe"):
        monkeypatch.setattr(f"chaoslab.serving.worker.{name}", MagicMock())
    monkeypatch.setattr("prometheus_client.start_http_server", MagicMock())
    monkeypatch.setattr("chaoslab.serving.worker.step", MagicMock(side_effect=[{}, KeyboardInterrupt]))
    with pytest.raises(KeyboardInterrupt):
        main()
    now = time.monotonic()
    monkeypatch.setattr("chaoslab.serving.worker.time.monotonic", lambda: now + 61)
    with pytest.raises(RuntimeError, match="stands still"):
        generate_latest(registry)


def test_purchase_sent_twice_is_counted_once(worker, query):
    worker.process([event(0), event(1, txn_id="n0")])  # both copies in one batch
    counts = worker.process([event(2, txn_id="n0"), event(3, ts="2030-01-01T12:10:00")])
    assert counts == {"scored": 1, "duplicate": 1}
    assert counts_last_hour(query) == {"n0": 0, "n3": 1}


def test_purchase_older_than_the_cards_last_one_is_set_aside(worker, query):
    counts = worker.process([event(0), event(1, ts="2030-01-01T11:00:00")])
    assert counts == {"scored": 1, "out_of_order": 1}
    assert query("SELECT kafka_offset, reason FROM rejected_events") == [(1, "out_of_order")]


def test_a_purchase_from_the_future_does_not_block_its_card(worker, query):
    """Every later purchase on the card would be older than this one, and would be set aside."""
    noon = datetime(2030, 1, 1, 12)
    counts = worker.process([
        event(0, sent_at=noon, ts="2031-01-01T12:00:00"),
        event(1, sent_at=noon, ts="2030-01-01T12:00:00"),
    ])
    assert counts == {"scored": 1, "invalid": 1}
    assert query("SELECT kafka_offset, detail FROM rejected_events") == [(0, "ts: in the future")]


@pytest.mark.parametrize("wrong, sent_at", [
    ("2031-01-01T12:00:00", datetime(2030, 1, 1, 12)),  # from the future
    ("2030-01-01T10:00:00", None),  # older than the card's last purchase
])
@pytest.mark.parametrize("size", [1, 3])
def test_a_corrected_copy_of_a_refused_purchase_is_scored_however_the_batches_fall(
    worker, query, wrong, sent_at, size
):
    events = [
        event(0, ts="2030-01-01T11:00:00"),
        event(1, sent_at=sent_at, txn_id="same", ts=wrong),
        event(2, txn_id="same", ts="2030-01-01T12:00:00"),
    ]
    for start in range(0, 3, size):
        worker.process(events[start:start + size])
    assert query("SELECT kafka_offset FROM predictions ORDER BY 1") == [(0,), (2,)]


def test_purchases_whose_time_is_not_when_they_were_sent_are_counted(worker):
    """A wrong time zone for example. Late ones are still scored, because late is possible."""

    def wrong_times():
        return REGISTRY.get_sample_value("chaoslab_wrong_time_total", {"topic": "transactions"})

    before, sent = wrong_times(), datetime(2030, 1, 1, 17)
    counts = worker.process([
        event(0, sent_at=sent, ts="2030-01-01T12:00:00"),
        event(1, sent_at=sent, ts="2030-01-01T16:59:00"),
        event(2, sent_at=sent, ts="2030-01-01T22:00:00"),
        event(3, ts="2030-01-01T17:00:00"),  # from someone else, so this cannot be checked
    ])
    assert counts == {"scored": 3, "invalid": 1}
    assert wrong_times() == before + 2


def test_position_moves_past_every_event_even_when_all_are_bad(worker):
    worker.process([event(0, partition=0), Event(2, 0, b"bad"), Event(2, 1, b"bad")])
    assert [worker.cards.position(p) for p in (0, 1, 2)] == [0, None, 1]


@pytest.mark.parametrize("field, value", [
    ("amount", True), ("amount", "25.0"), ("merch_lat", True), ("dob", 0), ("dob", "0"), ("dob", "2030-01-02"),
])
def test_values_that_only_look_right_are_set_aside(worker, query, field, value):
    """true would count as an amount of 1.00, and nobody is born after their purchase. Accepted, they
    would quietly spoil the card's history, or make a model fail."""
    assert worker.process([event(0, **{field: value})]) == {"invalid": 1}
    [(detail,)] = query("SELECT detail FROM rejected_events")
    assert field in detail


def test_whole_numbers_are_fine(worker):
    assert worker.process([event(0, amount=25, home_lat=28, dob="2030-01-01")]) == {"scored": 1}


@pytest.mark.parametrize("amount", [1e308, 5e-324])
def test_absurd_amounts_are_set_aside_instead_of_stopping_the_worker(worker, amount):
    """Adding up huge amounts, or dividing by a tiny one, gives infinity. That cannot be stored,
    so the worker would fail again after every restart."""
    counts = worker.process([event(i, amount=amount) for i in range(3)] + [event(3)])
    assert counts == {"scored": 1, "invalid": 3}


def test_a_batch_that_does_not_follow_the_saved_history_is_refused(worker, query):
    """For example when Redis came back with older data. Carrying on would skip purchases."""
    worker.process([event(0)])
    with pytest.raises(StalePositionError):
        worker.process([event(2, ts="2030-01-01T12:20:00")])
    assert counts_last_hour(query) == {"n0": 0}


def test_a_gap_inside_a_batch_is_noticed_as_well(worker, query):
    """Every message has a number. If one is missing, purchases may be lost."""
    with pytest.raises(StalePositionError, match="2 is missing"):
        worker.process([event(0), event(0, partition=1), event(1, ts="2030-01-01T12:10:00"),
                        event(3, ts="2030-01-01T12:20:00")])
    assert query("SELECT count(*) FROM predictions") == [(0,)] and worker.cards.position(0) is None


def test_a_flood_of_purchases_on_one_card_cannot_stop_the_worker(worker, query):
    """Every purchase looks at the card's whole last day. With hundreds of thousands, a batch would
    take longer than PostgreSQL allows, again after every restart. The busiest real card has 36."""
    history = worker.cards.load(["new-card"])
    for second in range(9_999):
        history.add({"card": "new-card", "ts": pd.Timestamp("2030-01-01") + pd.Timedelta(seconds=second), "amount": 1.0})
    worker.cards.save(history, {})
    counts = worker.process([event(i, ts=f"2030-01-01T12:0{i}:00") for i in range(4)])
    assert counts == {"scored": 1, "invalid": 3}
    assert set(query("SELECT detail FROM rejected_events")) == {("card: too many purchases in a day",)}
    assert worker.process([event(4, ts="2030-01-02T12:30:00")]) == {"scored": 1}  # the next day is fine


def test_two_workers_cannot_overwrite_each_others_purchases_on_a_card(worker, query, monkeypatch):
    """A sender without a key puts a card's purchase into a partition of another worker."""
    other, save = Worker(worker.cards, worker.database), worker.database.save

    def slowly(*args):  # the other worker is faster
        monkeypatch.setattr(worker.database, "save", save)
        save(*args)
        other.process([event(0, partition=1), event(1, partition=1, ts="2030-01-01T12:10:00")])

    monkeypatch.setattr(worker.database, "save", slowly)
    wrong_partition = [event(0, partition=0, txn_id="x", ts="2030-01-01T12:20:00")]
    with pytest.raises(StalePositionError):
        worker.process(wrong_partition)
    worker.process(wrong_partition)  # after the restart
    assert worker.cards.load(["new-card"]).to_dict()["new-card"]["count"] == 3


def test_a_paused_worker_cannot_overwrite_what_its_replacement_did(worker, query, monkeypatch):
    replacement = Worker(worker.cards, worker.database)
    batch, save = [event(0)], worker.database.save

    def paused(*args):
        monkeypatch.setattr(worker.database, "save", save)
        replacement.process(batch)
        replacement.process([event(1, ts="2030-01-01T12:10:00")])
        save(*args)

    monkeypatch.setattr(worker.database, "save", paused)
    with pytest.raises(StalePositionError):
        worker.process(batch)
    replacement.process([event(2, ts="2030-01-01T12:20:00")])
    assert counts_last_hour(query) == {"n0": 0, "n1": 1, "n2": 2}


def test_a_model_that_does_not_work_is_never_the_first_release(releases, bundle, cards, champion_file):
    examples = {**bundle.info["examples"], "scores": [0.5] * len(bundle.info["examples"]["scores"])}
    bundle._replace(info={**bundle.info, "examples": examples}).write(champion_file)
    with pytest.raises(BrokenModelError):
        install_first_release(releases, champion_file, cards)
    assert releases.newest() is None
