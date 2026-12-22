"""The release log with a real PostgreSQL: who may run, and the moment at which it changes."""

import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

import psycopg
import pytest

from chaoslab.serving.bundle import Bundle
from chaoslab.serving.database import Database, Prediction
from chaoslab.serving.releases import RefusedError


def fake(version, model="fraud-unit", run_id=None):
    """The log never looks inside a model."""
    info = {"model": model, "version": version, "run_id": run_id or f"run-{version}"}
    return Bundle(info, {}, b"model " + version.encode())


def store(database, count=1, *, version=None, failed=False):
    """Store answers the way a worker does. Returns the release under which it happened."""
    with database.batch() as release:
        [last] = database._connection.execute("SELECT count(*) FROM predictions").fetchone()
        canary = release.canary
        shadow = (canary, None if failed else 0.2, None if failed else False) if canary else (None,) * 3
        database.save([
            Prediction(f"t{last + i}", "card", datetime(2020, 11, 1), {}, 0.1, False,
                       version or release.champion, *shadow, release.id, 0, last + i)
            for i in range(count)
        ], [])
    return release


@pytest.fixture
def running(releases):
    """Version 1 is the champion."""
    releases.start(fake("1"))
    return releases


@pytest.fixture
def on_trial(running, database):
    """Version 2 is on trial and has scored a purchase."""
    running.canary(fake("2"), 0.1)
    store(database)
    return running


def state(releases):
    now = releases.newest()
    return now.champion, now.canary


# ---- the usual way ---------------------------------------------------------------------------


def test_the_first_start_makes_one_release_even_with_several_workers(releases):
    assert releases.newest() is None
    with ThreadPoolExecutor(3) as pool:
        started = list(pool.map(lambda _: releases.start(fake("1")), range(3)))
    assert {release.id for release in started} == {1}
    assert len(releases.history()) == 1


def test_a_later_start_does_not_replace_what_runs(running):
    assert running.start(fake("7")).champion == "1"


def test_trial_promotion_and_rollback(on_trial):
    assert state(on_trial) == ("1", "2")
    on_trial.promote("2")
    assert state(on_trial) == ("2", None)
    on_trial.rollback("2", reason="too many false alarms")
    assert state(on_trial) == ("1", None)
    assert [r.action for r in on_trial.history()] == ["start", "canary", "promote", "rollback"]
    assert on_trial.newest().reason == "too many false alarms"


def test_the_platform_keeps_every_model_it_ran(on_trial):
    on_trial.promote("2")
    assert on_trial.model("1") == fake("1") and on_trial.model("2") == fake("2")


def test_the_share_of_a_trial_can_be_changed(on_trial):
    assert on_trial.canary(fake("2"), 0.5).share == 0.5
    on_trial.promote("2")  # what it scored with the smaller share still counts


# ---- rolling back ----------------------------------------------------------------------------


def test_rolling_back_twice_changes_nothing_more(on_trial):
    first = on_trial.rollback("2")
    assert on_trial.rollback("2") == first


def test_two_rollbacks_at_the_same_time_are_one(on_trial):
    on_trial.promote("2")
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(on_trial.rollback, ["2", "2"]))
    assert state(on_trial) == ("1", None)
    assert Counter(r.action for r in on_trial.history())["rollback"] == 1


def test_a_rollback_that_comes_too_early_stops_the_version_when_it_arrives(running):
    """The trial is still being prepared, or nobody knows whether it went through."""
    running.rollback("2")
    assert state(running) == ("1", None)
    with pytest.raises(RefusedError, match="was rolled back"):
        running.canary(fake("2"), 0.1)


def test_a_rolled_back_champion_is_replaced_by_the_last_good_one(running, database):
    for version in ("2", "3"):
        running.canary(fake(version), 0.1)
        store(database)
        running.promote(version)
    running.rollback("2")  # it does not run, but it must not come back either
    assert state(running) == ("3", None)
    running.rollback("3")
    assert state(running) == ("1", None)


def test_rolling_back_the_champion_also_ends_a_trial(on_trial, database):
    on_trial.promote("2")
    on_trial.canary(fake("3"), 0.1)
    on_trial.rollback("2")
    assert state(on_trial) == ("1", None)


def promote(releases, database, version):
    releases.canary(fake(version), 0.1, by_name=True)
    store(database)
    releases.promote(version)


def test_a_version_that_is_only_tried_again_does_not_become_champion_by_a_rollback(running, database):
    """Version 3 was champion and failed. A new trial does not make up for that."""
    for version in ("2", "3"):
        promote(running, database, version)
    running.rollback("3")
    running.canary(fake("3"), 0.01, by_name=True)
    running.rollback("2")
    assert state(running) == ("1", None)


def test_a_withdrawn_version_that_was_promoted_again_counts_as_good_again(running, database):
    promote(running, database, "2")
    running.rollback("2")
    promote(running, database, "2")
    promote(running, database, "3")
    running.rollback("3")
    assert state(running) == ("2", None)


def test_a_bad_champion_can_always_be_replaced_by_naming_the_replacement(running, database):
    """The old champion was compared with the new one, and that trial was ended by a rollback."""
    promote(running, database, "2")
    running.canary(fake("1"), 0.1)
    running.rollback("1")
    with pytest.raises(RefusedError, match="--to"):
        running.rollback("2")
    running.rollback("2", to="1")
    assert state(running) == ("1", None)


def test_a_champion_that_was_put_back_on_purpose_counts_as_good_again(running, database):
    """Someone looked at it and chose it with --to. The next rollback must not pass it over."""
    for version in ("2", "3"):
        promote(running, database, version)
    running.rollback("2")
    running.rollback("3", to="2")
    assert running.withdrawn() == {"3"}
    promote(running, database, "4")
    running.rollback("4")
    assert state(running) == ("2", None)


def test_after_a_rescue_with_to_the_next_rollback_works_without_it(running, database):
    promote(running, database, "2")
    running.canary(fake("1"), 0.1)
    running.rollback("1")  # only the end of a comparison
    running.rollback("2", to="1")
    promote(running, database, "3")
    running.rollback("3")
    assert state(running) == ("1", None)


def test_the_purchases_of_a_trial_are_still_counted_after_the_next_one_began(running, database):
    """The injector asks how much its bad model scored, maybe long after someone has replaced it."""
    running.canary(fake("2"), 0.5)
    store(database, 7)
    running.rollback("2")
    running.canary(fake("3"), 0.5)
    store(database, 2)
    assert [running.scored_by(version) for version in ("2", "3", "4")] == [7, 2, 0]


def test_a_replacement_must_have_been_champion(on_trial, database):
    on_trial.promote("2")
    for never in ("2", "3"):
        with pytest.raises(RefusedError, match="has not been champion"):
            on_trial.rollback("2", to=never)


def test_the_only_champion_cannot_be_rolled_back(running):
    with pytest.raises(RefusedError, match="no earlier champion"):
        running.rollback("1")
    assert state(running) == ("1", None)


def test_a_rolled_back_version_returns_only_by_name_and_can_be_stopped_again(on_trial):
    on_trial.rollback("2")
    with pytest.raises(RefusedError):
        on_trial.canary(fake("2"), 0.1)
    on_trial.canary(fake("2"), 0.1, by_name=True)
    assert state(on_trial) == ("1", "2")
    on_trial.rollback("2")
    assert state(on_trial) == ("1", None)


# ---- what is refused -------------------------------------------------------------------------


@pytest.mark.parametrize("bundle, share, reason", [
    (fake("1"), 0.1, "already the champion"),
    (fake("3"), 0.1, "is on trial"),
    (fake("2", run_id="another"), 0.1, "another training run"),
    (fake("2"), 0.6, "share"),
])
def test_a_trial_that_makes_no_sense_is_refused(on_trial, bundle, share, reason):
    before = on_trial.newest()
    with pytest.raises(RefusedError, match=reason):
        on_trial.canary(bundle, share)
    assert on_trial.newest() == before


def test_a_model_for_other_data_is_refused(running):
    with pytest.raises(RefusedError, match="fraud-unit, not fraud-real"):
        running.canary(fake("2", model="fraud-real"), 0.1)


def test_a_trial_is_refused_if_something_else_was_released_meanwhile(on_trial):
    prepared_at = on_trial.newest().id
    on_trial.rollback("2")
    with pytest.raises(RefusedError, match="another release meanwhile"):
        on_trial.canary(fake("3"), 0.1, after=prepared_at)


def test_nothing_can_be_released_before_the_platform_has_started(releases):
    for change in (lambda: releases.canary(fake("2"), 0.1), lambda: releases.rollback("2")):
        with pytest.raises(RefusedError, match="not started"):
            change()


def test_only_a_version_that_proved_itself_can_be_promoted(running, database):
    with pytest.raises(RefusedError, match="not on trial"):
        running.promote("2")
    running.canary(fake("2"), 0.1)
    with pytest.raises(RefusedError, match="not scored a single"):
        running.promote("2")
    store(database, 3)
    store(database, 2, failed=True)
    with pytest.raises(RefusedError, match="failed to score 2"):
        running.promote("2")


def test_failures_of_an_earlier_trial_do_not_count_against_the_next_one(running, database):
    running.canary(fake("2"), 0.1)
    store(database, failed=True)
    running.rollback("2")
    running.canary(fake("2"), 0.1, by_name=True)
    store(database)
    running.promote("2")


# ---- the moment of change --------------------------------------------------------------------


def test_a_release_waits_for_the_batch_that_is_being_stored(running, database):
    in_batch, order = threading.Event(), []

    def slow_worker():
        with database.batch():
            in_batch.set()
            time.sleep(0.5)
            order.append("batch stored")

    worker = threading.Thread(target=slow_worker)
    worker.start()
    in_batch.wait()
    running.canary(fake("2"), 0.1)
    order.append("released")
    worker.join()
    assert order == ["batch stored", "released"]


def test_after_a_rollback_no_answer_of_the_old_release_can_be_stored(on_trial, database_url, monkeypatch):
    """Not even by a worker that froze in the middle of a batch and wakes up later."""
    frozen = Database(database_url, limit="1s")
    with pytest.raises(psycopg.Error), frozen.batch():
        started = time.monotonic()
        on_trial.rollback("2")  # must not wait for this worker for ever
        assert 0.5 < time.monotonic() - started < 5
        frozen.find(["anything"])


def test_every_answer_belongs_to_the_release_under_which_it_was_stored(running, database_url, query):
    """Two busy workers, and many releases at the same time."""
    stop = threading.Event()

    def busy(partition):
        database, offset = Database(database_url), 0
        while not stop.is_set():
            with database.batch() as release:
                offset += 1
                database.save([Prediction(
                    f"{partition}-{offset}", "card", datetime(2020, 11, 1), {}, 0.1, False,
                    release.canary or release.champion, None, None, None, release.id, partition, offset,
                )], [])

    workers = [threading.Thread(target=busy, args=[p]) for p in range(2)]
    for worker in workers:
        worker.start()
    for _ in range(20):
        running.canary(fake("2"), 0.1, by_name=True)
        time.sleep(0.01)
        running.rollback("2")
        time.sleep(0.01)
    stop.set()
    for worker in workers:
        worker.join()
    outside = """
        SELECT count(*) FROM predictions JOIN releases ON releases.id = release_id
        LEFT JOIN releases AS next ON next.id = release_id + 1
        WHERE scored_at < releases.made_at OR scored_at > next.made_at
           OR model_version <> coalesce(releases.canary, releases.champion)
    """
    assert query(outside) == [(0,)]
    assert query("SELECT count(DISTINCT release_id) > 5 FROM predictions") == [(True,)]

