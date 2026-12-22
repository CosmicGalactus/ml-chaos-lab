"""Faults that are injected on purpose. Each one must be exactly repeatable, or no result would count."""

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from confluent_kafka import Producer
from conftest import as_version
from mlflow import MlflowClient
from pydantic import ValidationError
from test_stream import FAST, SERVERS, work

from chaoslab.chaos.faults import Active, Fault, FaultFile, load_fault, stream_id
from chaoslab.chaos.inject import Chaos, InjectionError
from chaoslab.replay.transactions import replay
from chaoslab.serving.schema import Transaction
from chaoslab.stream import replay_headers

FOLDER = Path(__file__).parents[1] / "experiments/faults"
START = datetime(2020, 10, 10)


def fault(kind="broken_schema", severity="medium", **options):
    settings = {"start_day": 1, "duration_days": 1, "seed": 1, **options}
    return Fault(type=kind, severity=severity, **settings)


def active(kind="broken_schema", severity="medium", start=START, end=START + timedelta(days=1), stream="s", **options):
    return Active(id="x", fault=fault(kind, severity, **options), start=start, end=end, stream=stream)


def purchases(count=4_000):
    return [
        {"txn_id": f"t{i}", "ts": START.isoformat(), "card": "A", "amount": 10.0, "category": "home",
         "home_lat": 1.0, "home_long": 1.0, "merch_lat": 1.0, "merch_long": 1.0, "dob": "1990-01-01"}
        for i in range(count)
    ]


def changed(active_fault, events, at=START):
    return [active_fault.change(dict(event), at) for event in events]


# ---- the config files --------------------------------------------------------------------------


def test_every_fault_has_a_config_file_that_works():
    assert {load_fault(path).type for path in FOLDER.glob("*.yaml")} == {"bad_model", "broken_schema", "data_drift"}


@pytest.mark.parametrize("wrong", [
    {"type": "earthquake"}, {"severity": "huge"}, {"duration_days": 0}, {"start_day": -1},
    {"typo": 1}, {"seed": None},
])
def test_a_config_with_a_mistake_is_refused(tmp_path, wrong):
    config = {"type": "data_drift", "severity": "low", "start_day": 1, "duration_days": 1, "seed": 1}
    (tmp_path / "fault.yaml").write_text(json.dumps({**config, **wrong}))
    with pytest.raises(ValidationError):
        load_fault(tmp_path / "fault.yaml")


# ---- what a fault does -------------------------------------------------------------------------


@pytest.mark.parametrize("severity, share", [("low", 0.05), ("medium", 0.25), ("high", 1)])
@pytest.mark.parametrize("seed", [1, 2])
def test_a_broken_schema_hits_the_right_share_and_nothing_else(severity, share, seed):
    events, valid = purchases(), 0
    for before, after in zip(events, changed(active(severity=severity, seed=seed), events)):
        if after == before:
            valid += 1
            continue
        with pytest.raises(ValidationError, match="amount"):
            Transaction(**after)
        assert {k: v for k, v in after.items() if k != "amt"} == {k: v for k, v in before.items() if k != "amount"}
    assert 1 - valid / len(events) == pytest.approx(share, abs=0.02)


def test_drift_raises_amounts_and_moves_purchases_but_they_stay_valid():
    events = purchases()
    after = changed(active("data_drift", "high"), events)
    assert {event["amount"] for event in after} == {20.0}
    moved = [event for event in after if event["category"] != "home"]
    assert len(moved) / len(after) == pytest.approx(0.3, abs=0.03) and len({e["category"] for e in moved}) == 1
    for event in (*after[:50], *changed(active("data_drift", "high"), [{**events[0], "amount": 900_000.0}])):
        Transaction(**event)


@pytest.mark.parametrize("kind", ["broken_schema", "data_drift"])
def test_the_same_config_hits_the_same_purchases_and_another_seed_others(kind):
    events = purchases(500)
    assert changed(active(kind), events) == changed(active(kind), events)
    assert changed(active(kind), events) != changed(active(kind, seed=3), events)


def test_a_fault_only_acts_between_its_start_and_its_end():
    [event] = purchases(1)
    for hours, hit in ((-1, False), (0, True), (23, True), (24, False)):
        assert (changed(active(severity="high"), [event], START + timedelta(hours=hours)) != [event]) == hit


def test_a_bad_model_does_not_touch_the_purchases():
    events = purchases(50)
    assert changed(active("bad_model", "high"), events) == events


# ---- in the replay -----------------------------------------------------------------------------


@pytest.fixture
def stream(run):
    return run["root"] / "processed" / "stream.parquet"


@pytest.fixture
def window(stream):
    """The middle of the stream."""
    times = pd.read_parquet(stream)["ts"]
    return {"start": times.iloc[200].to_pydatetime(), "end": times.iloc[500].to_pydatetime()}


def test_the_replay_sends_the_fault_and_the_platform_sets_the_broken_purchases_aside(
    worker, topics, stream, window, tmp_path, query, caplog
):
    caplog.set_level(logging.INFO)
    now = active(severity="medium", stream=stream_id(SERVERS), **window)
    now.write(tmp_path / "faults.json")
    replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")
    rows = pd.read_parquet(stream)
    work(worker, topics, len(rows))
    hit = {r.txn_id for r in rows.itertuples() if "amount" not in now.change({"txn_id": r.txn_id, "amount": 1}, r.ts)}
    assert 40 < len(hit) < 110
    assert {i for [i] in query("SELECT txn_id FROM predictions")} == set(rows["txn_id"]) - hit
    assert set(query("SELECT reason, detail FROM rejected_events")) == {("invalid", "amount: missing")}
    assert "simulated day" in caplog.text
    assert not any(word in caplog.text.lower() for word in ("fault", "broken", "chaos"))  # it must not tell


def test_a_restarted_replay_goes_on_with_the_same_fault(worker, topics, stream, window, tmp_path, query):
    now = active(severity="medium", stream=stream_id(SERVERS), **window)
    now.write(tmp_path / "faults.json")
    pd.read_parquet(stream).head(350).to_parquet(tmp_path / "part.parquet")
    replay(tmp_path / "part.parquet", SERVERS, topics, FAST, tmp_path / "faults.json")
    work(worker, topics, 350)
    sent = replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")[topics.transactions]
    work(worker, topics, sent)
    rows = pd.read_parquet(stream)
    hit = sum("amount" not in now.change({"txn_id": r.txn_id, "amount": 1}, r.ts) for r in rows.itertuples())
    assert query("SELECT count(*) FROM predictions") == [(len(rows) - hit,)]


def test_a_fault_of_an_earlier_stream_does_not_strike_again(worker, topics, stream, window, tmp_path, query):
    """After "docker compose down -v", the same simulated days come again."""
    active(severity="high", stream="an older one", **window).write(tmp_path / "faults.json")
    work(worker, topics, replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")[topics.transactions])
    assert query("SELECT count(*) FROM rejected_events") == [(0,)]


@pytest.mark.parametrize("content", [None, "", "{", '{"fault": 1}'])
def test_a_missing_or_damaged_fault_file_changes_nothing(tmp_path, content):
    if content is not None:
        (tmp_path / "faults.json").write_text(content)
    [event] = purchases(1)
    assert FaultFile(tmp_path / "faults.json", "s").change(dict(event), START) == event


def test_a_fault_file_that_cannot_be_opened_does_not_stop_the_replay(tmp_path):
    active(severity="high").write(tmp_path / "faults.json")
    os.chmod(tmp_path / "faults.json", 0)
    [event] = purchases(1)
    assert FaultFile(tmp_path / "faults.json", "s").change(dict(event), START) == event


def test_a_new_fault_is_noticed_while_the_replay_runs(tmp_path):
    file, [event] = FaultFile(tmp_path / "faults.json", "s", every=0), purchases(1)
    assert file.change(dict(event), START) == event
    active(severity="high").write(tmp_path / "faults.json")
    assert file.change(dict(event), START) != event


# ---- the command -------------------------------------------------------------------------------


@pytest.fixture
def first(stream):
    return pd.read_parquet(stream)["ts"].min().to_pydatetime()


@pytest.fixture
def new_chaos(topics, worker, releases, lab, tmp_path, monkeypatch):
    """Starts the program, as often as needed."""
    monkeypatch.setattr("chaoslab.chaos.inject.time.sleep", lambda _: None)
    return lambda: Chaos(SERVERS, topics, releases, lab, tmp_path / "faults.json", tmp_path / "log.jsonl",
                         tmp_path / "champion.zip")


@pytest.fixture
def chaos(new_chaos):
    return new_chaos()


def tick(topics, time, **options):
    """The replay sends something at this simulated time."""
    producer = Producer({"bootstrap.servers": SERVERS})
    producer.produce(topics.labels, b"{}", headers=replay_headers(time), **options)
    producer.flush(10)


def events(chaos):
    return [json.loads(line)["event"] for line in chaos.log.read_text().split("\n") if line]


def day(first, number):
    return first + timedelta(days=number)


def test_a_fault_begins_on_the_same_purchase_whenever_the_command_is_typed(chaos, topics, first):
    windows = []
    for number in (0.1, 0.7):
        tick(topics, day(first, number))
        now = chaos.plan(fault("data_drift", start_day=2, duration_days=3))
        windows.append((now.start, now.end))
        chaos.stop()
    assert windows == [(day(first, 2), day(first, 5))] * 2


def test_the_log_says_exactly_what_was_injected(chaos, topics, first):
    tick(topics, first)
    now = chaos.plan(fault("data_drift"))
    assert Active.read(chaos.file) == now
    entry = json.loads(chaos.log.read_text())
    assert entry["fault"] == {"type": "data_drift", "severity": "medium", "start_day": 1, "duration_days": 1, "seed": 1}
    assert entry["event"] == "planned" and entry["start"] == now.start.isoformat() and entry["repeatable"]


@pytest.mark.parametrize("options, reason", [({"start_day": 1}, "past that"), ({"start_day": 5, "duration_days": 99}, "last purchase")])
def test_a_fault_that_does_not_fit_into_the_stream_is_refused(chaos, topics, first, options, reason):
    tick(topics, day(first, 3))
    with pytest.raises(InjectionError, match=reason):
        chaos.plan(fault(**options))
    assert not chaos.file.exists()
    assert chaos.plan(fault(start_day=1), now=True).start >= day(first, 3)


def test_only_one_fault_at_a_time(chaos, topics, first):
    tick(topics, first)
    now = chaos.plan(fault())
    with pytest.raises(InjectionError, match="already"):
        chaos.plan(fault("data_drift"))
    tick(topics, now.end)
    assert chaos.advance(now)
    chaos.plan(fault("data_drift", start_day=3))


def test_a_log_line_that_was_cut_off_by_a_crash_does_no_harm(chaos, topics, first):
    chaos.log.write_text('{"event": "planned"}\n{"event": "pla')
    tick(topics, first)
    now = chaos.plan(fault())
    tick(topics, now.end)
    assert chaos.advance(now) and chaos.current() is None


def test_nothing_is_planned_while_the_replay_does_not_run(chaos, topics, first):
    with pytest.raises(InjectionError, match="replay"):
        chaos.plan(fault())
    tick(topics, first, timestamp=1_000)
    with pytest.raises(InjectionError, match="replay"):
        chaos.plan(fault())


def test_a_bad_model_is_released_and_withdrawn_even_if_the_program_is_killed_in_between(
    new_chaos, topics, releases, lab, first
):
    candidate = MlflowClient(lab["tracking_uri"]).get_registered_model("fraud-unit").aliases["candidate"]
    tick(topics, first)
    now = new_chaos().plan(fault("bad_model", "high"))
    assert not new_chaos().advance(now) and releases.newest().canary is None  # not before its time
    tick(topics, now.start)
    chaos = new_chaos()  # a new process each time
    assert not chaos.advance(chaos.current())
    bad = releases.newest().canary
    assert bad and not new_chaos().advance(now) and len(releases.history()) == 2
    tick(topics, now.end)
    assert new_chaos().advance(now) and releases.newest().canary is None and bad in releases.withdrawn()
    assert events(chaos) == ["planned", "began", "ended"]
    aliases = MlflowClient(lab["tracking_uri"]).get_registered_model("fraud-unit").aliases
    assert str(aliases["candidate"]) == str(candidate)  # nobody should try it by accident

    again = chaos.plan(fault("bad_model", "high", start_day=3))  # the same config gives the very same model
    tick(topics, again.start)
    chaos.advance(again)
    assert releases.newest().canary == bad


def test_if_it_dies_right_after_the_release_it_does_not_release_again(chaos, topics, releases, first, monkeypatch):
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(chaos, "_write", lambda *_, **__: (_ for _ in ()).throw(OSError("killed")))
        chaos.advance(now)
    chaos.advance(now)
    assert len(releases.history()) == 2 and events(chaos) == ["planned", "began"]


def test_a_stopped_fault_is_left_alone_by_the_program_that_still_runs(new_chaos, topics, releases, first):
    tick(topics, first)
    running = new_chaos()
    now = running.plan(fault("bad_model", "high"))
    new_chaos().stop()  # in another terminal
    tick(topics, now.start)
    assert running.advance(now) and releases.newest().canary is None

    other = new_chaos()
    second = other.plan(fault("bad_model", "high", start_day=2, seed=2))
    tick(topics, second.start)
    other.advance(second)
    bad = releases.newest().canary
    assert running.advance(now) and releases.newest().canary == bad  # it is not its own


def test_a_bad_model_that_was_left_behind_blocks_the_next_fault_until_it_is_removed(
    chaos, topics, releases, first
):
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    chaos.file.unlink()
    with pytest.raises(InjectionError, match="still runs"):
        chaos.plan(fault("data_drift", start_day=3))
    chaos.stop()
    assert releases.newest().canary is None
    chaos.plan(fault("data_drift", start_day=3))


def test_if_the_replay_stops_the_bad_model_does_not_stay(chaos, topics, releases, first, monkeypatch):
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    monkeypatch.setattr("chaoslab.chaos.inject.SILENT_AFTER", -1)
    with pytest.raises(InjectionError, match="ended early"):
        chaos.advance(now)
    assert releases.newest().canary is None and events(chaos)[-1] == "stopped"


def test_if_the_platform_already_rolled_back_the_end_changes_nothing(chaos, topics, releases, first):
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    before = releases.rollback(releases.newest().canary)
    tick(topics, now.end)
    assert chaos.advance(now) and releases.newest() == before


def test_a_bad_model_waits_for_the_trial_of_another_version(chaos, bundle, topics, releases, first):
    tick(topics, first)
    releases.canary(as_version(bundle, "9"), 0.1)
    with pytest.raises(InjectionError, match="Version 9 is on trial"):
        chaos.plan(fault("bad_model"))


def test_purchases_hit_before_a_stop_stay_hit(chaos, topics, first):
    tick(topics, first)
    chaos.plan(fault(duration_days=4))
    tick(topics, day(first, 2))
    chaos.stop()
    assert Active.read(chaos.file).end == day(first, 2)
    with pytest.raises(InjectionError, match="no fault"):
        chaos.stop()


def test_a_replay_that_looks_for_faults_sends_the_same_as_ever_if_there_is_none(topics, stream, tmp_path):
    sent = replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")
    assert sent[topics.transactions] == len(pd.read_parquet(stream))
