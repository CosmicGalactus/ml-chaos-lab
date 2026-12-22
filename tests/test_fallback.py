"""Simple rules for purchases that no model can score, because the amount is missing."""

import json
from datetime import datetime, timedelta

import pytest
from test_worker import event

from chaoslab.serving.fallback import answer, read
from chaoslab.serving.router import Answer
from chaoslab.serving.worker import Event

NOON, LATE = datetime(2030, 1, 1, 12), datetime(2030, 1, 1, 22, 30)


def broken(offset, sent_at=None, **changes):
    """As the replay sends it under the fault "broken schema"."""
    purchase = json.loads(event(offset, **changes).value)
    del purchase["amount"]
    return Event(0, offset, json.dumps(purchase).encode(), sent_at)


def purchase(**changes):
    return read(broken(0, **{"ts": NOON.isoformat(), **changes}).value)


# ---- the rules -----------------------------------------------------------------------------------


def test_a_card_stays_suspicious_for_a_day_after_an_alert():
    """Fraud comes in bursts on one card."""
    for hours, suspicious in ((0, True), (1, True), (23, True), (25, False), (-1, False)):
        result = answer(purchase(), [NOON - timedelta(hours=hours)])
        assert result.alert == suspicious, hours
    assert "card" in answer(purchase(), [NOON]).rule


@pytest.mark.parametrize("ts, category, alert", [
    (LATE, "shopping_net", True), (LATE, "grocery_pos", True), (LATE, "travel", False),
    (NOON, "shopping_net", False), (LATE + timedelta(hours=2), "shopping_net", False),
])
def test_some_shops_are_risky_late_in_the_evening(ts, category, alert):
    assert answer(purchase(ts=ts.isoformat(), category=category), []).alert == alert


@pytest.mark.parametrize("payload", [
    None, b"", b"\xff", b"[]", b'{"txn_id": "a"}', broken(0, ts="soon").value, broken(0, card=7).value,
    broken(0, ts="0001-01-01T00:00:00").value,    # a common "empty date"
])
def test_without_the_essentials_there_is_no_answer(payload):
    assert read(payload) is None


# ---- in the worker -------------------------------------------------------------------------------


@pytest.fixture
def emergency(database):
    """An open incident is the switch."""
    at = datetime(2030, 1, 1)
    database.save_round(at, {})
    database._connection.execute(
        "INSERT INTO incidents (alarm, subject, round_id, opened_at, action, acted_at)"
        " VALUES ('purchases_broken', '', 1, %s, 'use simple rules', %s)", [at, at],
    )


def rejected(query):
    return query("SELECT txn_id, alert, rule FROM rejected_events ORDER BY kafka_offset")


def test_normally_a_broken_purchase_is_only_set_aside(worker, query):
    assert worker.process([broken(0)]) == {"invalid": 1}
    assert rejected(query) == [("n0", None, None)]


def test_in_an_emergency_the_rules_answer_what_is_set_aside(worker, emergency, query):
    counts = worker.process([
        broken(0, ts=NOON.isoformat()), broken(1, ts=LATE.isoformat(), category="misc_net", card="b"),
        Event(0, 2, b"not json"), event(3, ts="2030-01-01T23:00:00"),
    ])
    assert counts == {"scored": 1, "invalid": 3}
    [(first, quiet, _), (second, loud, rule), nothing] = rejected(query)
    assert (first, quiet, second, loud, nothing) == ("n0", False, "n1", True, (None, None, None))
    assert "evening" in rule
    assert query("SELECT txn_id FROM predictions") == [("n3",)]  # no model has seen the others


def test_a_senseless_date_cannot_stop_the_worker_in_an_emergency(worker, emergency, query):
    """There is no day before the first one, so looking for alerts in it would fail."""
    assert worker.process([broken(0, ts="0001-01-01T00:00:00"), event(1)]) == {"invalid": 1, "scored": 1}
    assert rejected(query) == [("n0", None, None)] or rejected(query) == [(None, None, None)]


@pytest.mark.parametrize("change", ["acted_at = NULL", "closed_at = '2030-01-02'", "action = 'retrain'"])
def test_only_an_open_incident_with_this_action_is_an_emergency(worker, emergency, database, query, change):
    database._connection.execute(f"UPDATE incidents SET {change}")
    worker.process([broken(0)])
    assert rejected(query) == [("n0", None, None)]


def test_the_rules_know_the_alerts_of_the_model(worker, emergency, query, monkeypatch):
    """Stored ones and those of the same batch, but only from the day before the purchase."""
    monkeypatch.setattr(worker._router, "answer", lambda *args: [Answer(0.9, True, "1") for _ in args[2]])
    worker.process([event(0, ts="2030-01-01T12:00:00")])
    worker.process([
        broken(1, ts="2030-01-01T11:59:00"), broken(2, ts="2030-01-02T11:00:00"),
        broken(3, ts="2030-01-02T13:00:00"), event(4, card="b", ts="2030-01-02T14:00:00"),
        broken(5, card="b", ts="2030-01-02T14:05:00"),
    ])
    assert [alert for _, alert, _ in rejected(query)] == [False, True, False, True]


def test_a_repeated_batch_gives_the_same_answers(worker, emergency, query, monkeypatch):
    save = worker.cards.save
    monkeypatch.setattr(worker.cards, "save", lambda *_: (_ for _ in ()).throw(OSError("killed")))
    batch = [broken(0, ts=LATE.isoformat(), category="misc_net"), event(1, ts="2030-01-01T23:00:00")]
    with pytest.raises(OSError):
        worker.process(batch)
    monkeypatch.setattr(worker.cards, "save", save)
    worker.process(batch)
    assert [alert for _, alert, _ in rejected(query)] == [True]


def test_a_corrected_copy_is_still_scored_by_the_model(worker, emergency, query):
    worker.process([broken(0)])
    corrected = event(1, txn_id="n0")
    assert worker.process([corrected]) == {"scored": 1}
    assert query("SELECT txn_id FROM predictions") == [("n0",)]


def test_the_simulated_time_of_a_broken_purchase_is_kept(worker, query):
    """The monitor needs it, to say how many got no answer lately."""
    worker.process([broken(0, sent_at=NOON), broken(1)])
    assert query("SELECT sent_at FROM rejected_events ORDER BY kafka_offset") == [(NOON,), (None,)]
