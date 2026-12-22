import json
from datetime import datetime, timedelta
from types import SimpleNamespace
from unittest.mock import MagicMock

import pandas as pd
import pytest

from chaoslab import settings
from chaoslab.replay.transactions import main, paced, timeline
from chaoslab.serving.schema import Label, Transaction
from chaoslab.stream import TOPICS, is_from_replay, replay_time

START = datetime(2020, 10, 3)


class Clock:
    """Time that only moves when someone sleeps or works."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


def due(*hours):
    return [SimpleNamespace(due=START + timedelta(hours=h)) for h in hours]


@pytest.fixture
def messages(run):
    """Everything the replay sends, in order."""
    return list(timeline(run["root"] / "processed" / "stream.parquet", TOPICS))


@pytest.fixture
def truth(run):
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet")
    return stream.set_index("txn_id")


def test_a_simulated_day_takes_a_minute_at_speed_1440():
    clock = Clock()
    sent_at = [clock.now for _ in paced(due(0, 6, 24), 1440, clock=lambda: clock.now, sleep=clock.sleep)]
    assert sent_at == pytest.approx([0, 15, 60])


def test_a_slow_moment_is_caught_up_instead_of_delaying_everything_after_it():
    clock, sent_at = Clock(), []
    for _ in paced(due(0, 6, 24), 1440, clock=lambda: clock.now, sleep=clock.sleep):
        sent_at.append(clock.now)
        clock.now += 20  # sending took 20 seconds
    assert sent_at == pytest.approx([0, 20, 60])


def test_overdue_messages_are_sent_at_once_after_a_restart():
    """Labels that should be out already must not hold up the purchases behind them."""
    clock = Clock()
    waiting = paced(due(-240, -24, 0, 6), 1440, START, clock=lambda: clock.now, sleep=clock.sleep)
    assert [clock.now for _ in waiting] == pytest.approx([0, 0, 0, 15])


def test_purchases_are_valid_and_never_carry_their_label(messages, truth):
    purchases = [m.event for m in messages if m.topic == "transactions"]
    assert [p["txn_id"] for p in purchases] == list(truth.index)
    assert all(set(p) == set(Transaction.model_fields) for p in purchases)
    assert Transaction(**purchases[0]).to_txn()["ts"] == truth["ts"].iloc[0]


def test_every_label_becomes_known_seven_days_after_its_purchase(messages, truth):
    labels = {m.txn_id: (m, Label.model_validate_json(json.dumps(m.event))) for m in messages if m.topic == "labels"}
    assert labels.keys() == set(truth.index)
    for txn_id, (message, label) in labels.items():
        assert message.due == label.ts == truth["ts"][txn_id] + timedelta(days=7)
        assert label.txn_id == txn_id and label.is_fraud == bool(truth["is_fraud"][txn_id])


def test_purchases_and_labels_share_one_clock(messages):
    assert [m.due for m in messages] == sorted(m.due for m in messages)
    first_label = next(i for i, m in enumerate(messages) if m.topic == "labels")
    assert any(m.topic == "transactions" for m in messages[first_label:])  # they really overlap


def test_a_restart_continues_each_topic_from_its_own_position(run, messages):
    path = run["root"] / "processed" / "stream.parquet"
    purchase = [m for m in messages if m.topic == "transactions"][500]
    label = [m for m in messages if m.topic == "labels"][20]
    after = {m.topic: (m.due.isoformat(), m.txn_id) for m in (purchase, label)}
    rest = list(timeline(path, TOPICS, after))
    assert [m for m in rest if m.topic == "transactions"] == [m for m in messages if m.topic == "transactions"][501:]
    assert [m for m in rest if m.topic == "labels"] == [m for m in messages if m.topic == "labels"][21:]


def test_the_replay_program_looks_for_faults(monkeypatch):
    """Without this, injecting a fault would do nothing, and only the count at the end would show it."""
    started = MagicMock(return_value={})
    monkeypatch.setattr("chaoslab.replay.transactions.replay", started)
    monkeypatch.setattr(settings, "FAULT_FILE", "/faults/fault.json")
    main()
    assert started.call_args.kwargs["fault_file"] == "/faults/fault.json"


@pytest.mark.parametrize("text", [
    None, b"", b"soon", b"\xff", b"2020-10-09T00:00:00+05:30", b"9999-01-01T00:00:00", b"0001-01-01T00:00:00",
])
def test_what_is_no_simulated_time_counts_as_none(text):
    """Near the ends of the calendar, adding or subtracting a week would raise an error."""
    message = SimpleNamespace(headers=lambda: [("sender", b"replay"), ("simulated_time", text)])
    assert replay_time(message) is None


def test_a_message_with_unreadable_headers_is_not_ours():
    """Kafka allows any bytes as a header's name, but the client only reads UTF-8."""

    def headers():
        return b"\xff".decode()

    message = SimpleNamespace(headers=headers)
    assert not is_from_replay(message)
    assert replay_time(message) is None
