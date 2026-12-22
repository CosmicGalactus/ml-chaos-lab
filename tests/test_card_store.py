"""Card history in a real Redis."""

import pandas as pd
import pytest
import redis
from conftest import empty_our_redis

from chaoslab.serving.card_store import DifferentDataError, HistoryNotReadyError


def purchase(ts, card="A"):
    return {
        "card": card, "ts": pd.Timestamp(ts), "amount": 10.0, "category": "travel",
        "dob": pd.Timestamp("1990-01-01"),
        "home_lat": 28.6, "home_long": 77.2, "merch_lat": 28.7, "merch_long": 77.1,
    }


def purchases_in_last_day(cards, ts, card="A"):
    return cards.load([card]).features(purchase(ts, card))["count_24h"]


def test_the_tests_never_empty_a_redis_that_is_not_ours(redis_url, monkeypatch):
    """Someone who tries this project may run another Redis on the same port."""
    monkeypatch.delenv("CI", raising=False)
    database = redis.Redis.from_url(redis_url)
    database.set("somebody's data", "important")
    with pytest.raises(pytest.skip.Exception):
        empty_our_redis(database)
    assert database.getdel("somebody's data") == b"important"


def test_history_and_stream_position_are_saved_together(cards):
    history = cards.load(["A"])
    history.add(purchase("2030-01-01 10:00"))
    cards.save(history, {2: 41})
    assert purchases_in_last_day(cards, "2030-01-01 11:00") == 1
    assert cards.position(2) == 41


def test_a_partition_never_read_has_no_position(cards):
    assert cards.position(0) is None


def test_unknown_card_has_no_history(cards):
    assert purchases_in_last_day(cards, "2030-01-01", "never-seen") == 0


def test_seeding_again_never_overwrites_newer_history(cards, run, known_card):
    history = cards.load([known_card])
    history.add(purchase("2030-01-01 10:00", known_card))
    cards.save(history, {0: 7})
    assert cards.seed(run["root"] / "processed" / "cards.json") is False
    assert purchases_in_last_day(cards, "2030-01-01 11:00", known_card) == 1


def test_history_from_other_data_is_refused(cards, tmp_path):
    """Otherwise every card of the new data would quietly look brand new."""
    other = tmp_path / "cards.json"
    other.write_text("{}")
    with pytest.raises(DifferentDataError):
        cards.seed(other)


def test_reading_before_seeding_is_an_error_not_an_empty_history(empty_cards):
    """Otherwise every card would quietly look brand new and be scored wrongly."""
    with pytest.raises(HistoryNotReadyError):
        empty_cards.load(["A"])
