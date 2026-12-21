import json
from datetime import datetime, timedelta

import pytest

from chaoslab.replay.transactions import encode, paced, read_rows
from chaoslab.serving.schema import Transaction


class Clock:
    """Time that only moves when someone sleeps or works."""

    def __init__(self):
        self.now = 0.0

    def sleep(self, seconds):
        self.now += seconds


def at(hours):
    return {"ts": datetime(2020, 10, 3) + timedelta(hours=hours)}


def test_a_simulated_day_takes_a_minute_at_speed_1440():
    clock = Clock()
    sent_at = [clock.now for _ in paced([at(0), at(6), at(24)], 1440, lambda: clock.now, clock.sleep)]
    assert sent_at == pytest.approx([0, 15, 60])


def test_a_slow_moment_is_caught_up_instead_of_delaying_everything_after_it():
    clock, sent_at = Clock(), []
    for _ in paced([at(0), at(6), at(24)], 1440, lambda: clock.now, clock.sleep):
        sent_at.append(clock.now)
        clock.now += 20  # sending took 20 seconds
    assert sent_at == pytest.approx([0, 20, 60])


def test_events_are_valid_transactions_and_never_carry_the_label(run):
    row = next(read_rows(run["root"] / "processed" / "stream.parquet"))
    event = json.loads(encode(row))
    assert set(event) == set(Transaction.model_fields)
    assert Transaction(**event).to_txn()["ts"] == row["ts"]
