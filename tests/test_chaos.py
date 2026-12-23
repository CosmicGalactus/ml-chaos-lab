"""Faults that are injected on purpose. Each one must be exactly repeatable, or no result would count."""

import json
import logging
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from confluent_kafka import Producer
from conftest import as_version
from mlflow import MlflowClient
from pydantic import ValidationError
from test_stream import FAST, SERVERS, work
from test_worker import event as make_event

from chaoslab.chaos import verify
from chaoslab.chaos.faults import MISCALCULATED, Active, Fault, FaultFile, load_fault, stream_id
from chaoslab.chaos.inject import NOTICE, Chaos, InjectionError
from chaoslab.monitoring.clock import Moment
from chaoslab.monitoring.monitor import LabelCollector
from chaoslab.replay.transactions import replay
from chaoslab.serving.export import build
from chaoslab.serving.schema import Transaction
from chaoslab.stream import LABEL_DELAY, PARTITIONS, replay_headers
from chaoslab.training import train
from chaoslab.training.train import fault_version

FOLDER = Path(__file__).parents[1] / "experiments/faults"
START = datetime(2020, 10, 10)


def fault(kind="broken_schema", severity="medium", **options):
    settings = {"start_day": 1, "duration_days": 1, "seed": 1, **options}
    return Fault(type=kind, severity=severity, **settings)


HITS_NOTHING = {"severity": "low", "start_day": 1.001, "duration_days": 0.0001}  # over without a worker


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
    for folder in (FOLDER, FOLDER.with_name("first-signs")):
        found = {load_fault(path).type for path in folder.glob("*.yaml")}
        assert found >= {"bad_model", "broken_schema", "data_drift"}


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


def test_a_config_hits_the_same_purchases_for_ever():
    """In every process, and after every change of the code. Otherwise old experiments could not be
    repeated. If this fails on purpose, the experiments so far have to run again."""
    broken = [e["txn_id"] for e in changed(active(), purchases(40)) if "amount" not in e]
    moved = [e["txn_id"] for e in changed(active("data_drift"), purchases(40)) if e["category"] == "misc_net"]
    assert " ".join(broken) == "t0 t2 t4 t7 t12 t13 t16 t23 t30 t36 t37"
    assert " ".join(moved) == "t1 t11 t18 t19 t21 t26 t28 t31 t32 t35 t37 t39"


def test_a_fault_only_acts_between_its_start_and_its_end():
    [event] = purchases(1)
    for hours, hit in ((-1, False), (0, True), (23, True), (24, False)):
        assert (changed(active(severity="high"), [event], START + timedelta(hours=hours)) != [event]) == hit


@pytest.mark.parametrize("kind", ["bad_model", "feature_skew"])
def test_a_bad_model_does_not_touch_the_purchases(kind):
    events = purchases(50)
    assert changed(active(kind, "high"), events) == events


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


def test_wrong_labels_arrive_as_planned_and_no_purchase_changes(
    database, database_url, topics, stream, window, tmp_path, query
):
    shifted = {name: at + LABEL_DELAY for name, at in window.items()}
    now = active("corrupted_labels", "high", stream=stream_id(SERVERS), **shifted)
    now.write(tmp_path / "faults.json")
    replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")
    collector = LabelCollector(SERVERS, topics.labels, database)
    rows = pd.read_parquet(stream).set_index("txn_id")
    while len(stored := dict(query("SELECT txn_id, is_fraud FROM labels"))) < len(rows):
        collector.collect()
    collector.consumer.close()
    planned = verify.planned_changes(now, stream)
    assert {name for name, fraud in stored.items() if fraud != bool(rows.loc[name, "is_fraud"])} == set(planned)
    assert 5 < len(planned) < 30 and verify.count_arrived(planned, database_url) == (len(planned), 0)
    events = purchases(50)
    assert changed(now, events, shifted["start"]) == events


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


WITH_ZONE = Active(
    id="x", fault=fault(severity="high"), start=START, end=START + timedelta(days=1), stream="s"
).model_dump_json().replace("T00:00:00", "T00:00:00Z").encode()


@pytest.mark.parametrize("content", [None, b"", b"{", b'{"fault": 1}', b"\xff\xfe", WITH_ZONE])
def test_a_missing_or_damaged_fault_file_changes_nothing(tmp_path, content):
    if content is not None:
        (tmp_path / "faults.json").write_bytes(content)
    [event] = purchases(1)
    assert FaultFile(tmp_path / "faults.json", "s").change(dict(event), START) == event


def test_a_fault_file_that_cannot_be_opened_does_not_stop_the_replay(tmp_path):
    active(severity="high").write(tmp_path / "faults.json")
    os.chmod(tmp_path / "faults.json", 0)
    [event] = purchases(1)
    assert FaultFile(tmp_path / "faults.json", "s").change(dict(event), START) == event


def test_a_fault_also_hits_a_purchase_that_was_already_waiting(worker, topics, stream, tmp_path, query, monkeypatch):
    """At night, seconds can pass until the next purchase is due. Only then it is changed, or not."""
    pd.read_parquet(stream).head(2).to_parquet(tmp_path / "part.parquet")
    window = {"start": datetime(2019, 1, 1), "end": datetime(2030, 1, 1)}

    def slowly(messages, *_):
        for number, message in enumerate(messages):
            if number == 1:
                active(severity="high", stream=stream_id(SERVERS), **window).write(tmp_path / "faults.json")
                time.sleep(0.6)
            yield message

    monkeypatch.setattr("chaoslab.replay.transactions.paced", slowly)
    replay(tmp_path / "part.parquet", SERVERS, topics, FAST, tmp_path / "faults.json")
    work(worker, topics, 2)
    assert query("SELECT count(*) FROM predictions") == query("SELECT count(*) FROM rejected_events") == [(1,)]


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
    monkeypatch.setattr("chaoslab.chaos.inject.PATIENCE", 0)  # no worker runs unless a test starts one
    return lambda: Chaos(SERVERS, topics, releases, lab, tmp_path / "faults.json", tmp_path / "log.jsonl",
                         tmp_path / "champion.zip")


@pytest.fixture
def chaos(new_chaos):
    return new_chaos()


def tick(topics, time, **options):
    """The replay sends something at this simulated time, to every partition as always."""
    producer = Producer({"bootstrap.servers": SERVERS})
    for partition in range(PARTITIONS):
        producer.produce(topics.labels, b"{}", partition=partition, headers=replay_headers(time), **options)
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
    assert (entry["data"], entry["champion"], entry["release"]) == ("unit", "1", 1)  # they shape the result too


@pytest.mark.parametrize("options, reason", [({"start_day": 1}, "past that"), ({"start_day": 5, "duration_days": 99}, "last purchase")])
def test_a_fault_that_does_not_fit_into_the_stream_is_refused(chaos, topics, first, options, reason):
    tick(topics, day(first, 3))
    with pytest.raises(InjectionError, match=reason):
        chaos.plan(fault(**options))
    assert not chaos.file.exists()
    now = chaos.plan(fault(start_day=1), now=True)
    assert now.start >= day(first, 3) and json.loads(chaos.log.read_text())["repeatable"] is False


def test_only_one_fault_at_a_time(chaos, topics, first):
    tick(topics, first)
    now = chaos.plan(fault(**HITS_NOTHING))
    with pytest.raises(InjectionError, match="already"):
        chaos.plan(fault("data_drift"))
    tick(topics, now.end)
    assert chaos.advance(now)
    chaos.plan(fault("data_drift", start_day=3))


def test_a_log_line_that_was_cut_off_by_a_crash_does_no_harm(chaos, topics, first):
    chaos.log.write_text('{"event": "planned"}\n{"event": "pla')
    tick(topics, first)
    now = chaos.plan(fault(**HITS_NOTHING))
    with chaos.log.open("a") as log:
        log.write("\n" + json.dumps({"event": "began", "id": now.id, "fault": {"seed": 1}})[:-1])  # still ends in }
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
    assert {release.reason for release in releases.history()} == {""}  # it would give the answer away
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


def test_a_release_that_was_never_written_down_still_counts(new_chaos, topics, releases, first, monkeypatch):
    """The program died right after the release, and nobody went on until the window was over."""
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(chaos, "_write", lambda *_, **__: (_ for _ in ()).throw(OSError("killed")))
        chaos.advance(now)
    assert releases.newest().canary
    tick(topics, now.end)
    monkeypatch.setattr(train, "fault_version", lambda *_: "another one by now")  # trained twice at once
    assert new_chaos().advance(now) and releases.newest().canary is None
    assert events(chaos) == ["planned", "began", "ended"]
    versions = {json.loads(line).get("version") for line in chaos.log.read_text().split("\n")[1:3]}
    assert versions == {releases.newest().version}  # who reads the log must know which model it was


def test_a_bad_model_that_the_platform_has_rolled_back_does_not_come_again(
    new_chaos, topics, releases, first, monkeypatch
):
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(chaos, "_write", lambda *_, **__: (_ for _ in ()).throw(OSError("killed")))
        chaos.advance(now)
    releases.rollback(releases.newest().canary)
    assert not new_chaos().advance(now) and releases.newest().canary is None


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


def test_a_stop_withdraws_the_model_before_it_says_so(new_chaos, topics, releases, first, monkeypatch):
    """If it dies in between, the fault must not count as over while the bad model still answers."""
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    dying = new_chaos()
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(dying, "_write", lambda *_, **__: (_ for _ in ()).throw(OSError("killed")))
        dying.stop()
    assert releases.newest().canary is None and chaos.current()  # so it can be typed again
    new_chaos().stop()
    assert events(chaos) == ["planned", "began", "stopped"]


@pytest.mark.parametrize("released", [True, False])
def test_the_log_of_a_stopped_fault_says_whether_it_ever_acted(
    new_chaos, topics, releases, worker, first, monkeypatch, released
):
    """In both cases the program had died before it could write that the fault began."""
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start + timedelta(hours=1))
    with monkeypatch.context() as patch, pytest.raises(OSError):
        patch.setattr(chaos, "_write" if released else "_begin", lambda *_, **__: (_ for _ in ()).throw(OSError("killed")))
        chaos.advance(now)
    worker.process([make_event(i, ts=f"2030-01-01T12:{i:02}:00") for i in range(7)])
    new_chaos().stop()
    assert events(chaos) == (["planned", "began", "stopped"] if released else ["planned", "stopped"])
    assert json.loads(chaos.log.read_text().split("\n")[-1])["scored"] == (7 if released else 0)


def test_a_fault_whose_log_was_deleted_can_still_be_cleaned_up(new_chaos, topics, releases, first):
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    chaos.log.unlink()
    assert chaos.advance(now)
    with pytest.raises(InjectionError, match="gone"):
        chaos.result(now)
    new_chaos().stop()
    assert releases.newest().canary is None


def test_a_stop_while_the_bad_model_is_being_prepared_wins(new_chaos, topics, releases, first, monkeypatch):
    """Preparing takes seconds. Someone who types --stop meanwhile must not find it running later."""
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    prepare = chaos._build

    def slowly(version):
        new_chaos().stop()
        return prepare(version)

    monkeypatch.setattr(chaos, "_build", slowly)
    assert chaos.advance(now)
    assert releases.newest().canary is None and events(chaos) == ["planned", "stopped"]


def test_a_program_that_still_waits_does_not_strike_in_a_new_stream(chaos, topics, releases, first, monkeypatch):
    """After "docker compose down -v", the same simulated days come again."""
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    monkeypatch.setattr("chaoslab.chaos.inject.stream_id", lambda _: "a new one")
    with pytest.raises(InjectionError, match="erased"):
        chaos.advance(now)
    assert releases.newest().canary is None and events(chaos) == ["planned"]
    # The next fault is already planned there. It must not send anyone to --stop, which would end that one.
    active("data_drift", stream="a new one").write(chaos.file)
    with pytest.raises(InjectionError, match="erased"):
        chaos.advance(now)


def test_a_fault_that_was_missed_is_not_made_up_for(new_chaos, topics, releases, first):
    """The program was closed during the whole window. The log must not claim that it took place."""
    tick(topics, first)
    now = new_chaos().plan(fault("bad_model", "high"))
    tick(topics, now.end + timedelta(hours=1))
    chaos = new_chaos()
    assert chaos.advance(chaos.current())
    assert len(releases.history()) == 1 and events(chaos) == ["planned", "missed"]


def test_the_log_says_how_much_the_bad_model_scored(chaos, worker, topics, first):
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    worker.process([make_event(i, ts=f"2030-01-01T12:{i:02}:00") for i in range(7)])
    tick(topics, now.end)
    chaos.advance(now)
    assert "scored 7 purchases" in chaos.result(now)
    with pytest.raises(InjectionError, match="no fault"):
        chaos.stop()


@pytest.mark.parametrize("kind, seed", [("broken_schema", 1), ("broken_schema", 2), ("data_drift", 1)])
def test_at_the_end_it_counts_what_really_arrived(chaos, topics, stream, first, worker, query, kind, seed):
    tick(topics, first)
    now = chaos.plan(fault(kind, seed=seed))
    sent = replay(stream, SERVERS, topics, FAST, chaos.file)
    # Someone else sends one without an amount as well. PostgreSQL could not read this as JSON.
    producer = Producer({"bootstrap.servers": SERVERS})
    strange = {k: v for k, v in purchases(1)[0].items() if k != "amount"}
    producer.produce(topics.transactions, json.dumps({**strange, "more": "\0"}))
    producer.flush(10)
    work(worker, topics, sent[topics.transactions] + 1)
    assert ("amount: missing",) in query("SELECT detail FROM rejected_events")
    assert chaos.advance(now)
    found, planned = re.search(r"(\d+) of (\d+) planned", chaos.result(now)).groups()
    assert planned == found and int(planned) > 5


def test_a_fault_that_hits_nothing_by_its_config_is_no_failure(chaos, topics, first):
    """A weak fault in a short window can miss every purchase."""
    tick(topics, first)
    now = chaos.plan(fault(**HITS_NOTHING))
    tick(topics, now.end)
    assert chaos.advance(now) and "0 of 0 planned" in chaos.result(now)


def test_it_says_so_if_the_fault_never_reached_the_platform(chaos, topics, stream, first, tmp_path, worker):
    """For example because the replay looks into another folder. The log must not hide that."""
    tick(topics, first)
    now = chaos.plan(fault())
    sent = replay(stream, SERVERS, topics, FAST, tmp_path / "another file")
    work(worker, topics, sent[topics.transactions])
    assert chaos.advance(now)
    with pytest.raises(InjectionError, match="Does the replay see"):
        chaos.result(now)


def test_it_waits_for_a_worker_that_is_behind(chaos, topics, stream, first, worker, monkeypatch):
    """For example while everything moves to Kubernetes. The log must not say that nothing was hit."""
    tick(topics, first)
    now = chaos.plan(fault())
    sent = replay(stream, SERVERS, topics, FAST, chaos.file)[topics.transactions]
    looks = []

    def meanwhile(*arguments):
        looks.append(verify.count_arrived(*arguments))
        if len(looks) == 2:
            work(worker, topics, sent)
        return looks[-1]

    monkeypatch.setattr("chaoslab.chaos.inject.PATIENCE", 30)
    monkeypatch.setattr("chaoslab.chaos.inject.count_arrived", meanwhile)
    assert chaos.advance(now)
    found, planned = re.search(r"(\d+) of (\d+) planned", chaos.result(now)).groups()
    assert planned == found and int(planned) > 5


def test_nothing_is_logged_until_the_worker_has_caught_up(new_chaos, topics, stream, first, worker):
    """A count that comes too early could never be corrected."""
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault())
    sent = replay(stream, SERVERS, topics, FAST, chaos.file)
    with pytest.raises(InjectionError, match="Does the worker run.*--continue"):
        chaos.advance(now)
    assert "ended" not in events(chaos)
    with pytest.raises(InjectionError, match="--continue"):
        chaos.plan(fault("data_drift", start_day=3))
    work(worker, topics, sent[topics.transactions])
    assert new_chaos().advance(now) and events(chaos) == ["planned", "began", "ended"]
    found, planned = re.search(r"(\d+) of (\d+) planned", chaos.result(now)).groups()
    assert planned == found and int(planned) > 5


def test_it_says_so_if_the_bad_model_scored_nothing(chaos, topics, first):
    """For example because the worker stood still the whole time."""
    tick(topics, first)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    tick(topics, now.end)
    assert chaos.advance(now)
    with pytest.raises(InjectionError, match="worker"):
        chaos.result(now)


def test_a_stop_during_the_count_keeps_one_ending(new_chaos, topics, first, monkeypatch):
    """Counting can take a while. The log must say only once how a fault ended."""
    tick(topics, first)
    chaos = new_chaos()
    now = chaos.plan(fault())
    tick(topics, now.end)

    def counting(planned, _):
        new_chaos().stop()
        return len(planned), 0

    monkeypatch.setattr("chaoslab.chaos.inject.count_arrived", counting)
    assert chaos.advance(now) and events(chaos) == ["planned", "began", "stopped"]
    assert "stopped" in chaos.result(now)


def test_a_stop_never_overwrites_the_next_fault(new_chaos, topics, first, monkeypatch):
    """Two people type --stop, and one of them plans the next fault while the other command still runs."""
    tick(topics, first)
    slow, quick = new_chaos(), new_chaos()
    quick.plan(fault())
    measure = slow._speed

    def meanwhile():
        monkeypatch.setattr(slow, "_speed", measure)
        quick.stop()
        planned.append(quick.plan(fault("data_drift", start_day=2)))
        return measure()

    planned = []
    monkeypatch.setattr(slow, "_speed", meanwhile)
    slow.stop()
    assert quick.current() == planned[0]


def test_a_replay_that_stands_still_for_a_minute_is_noticed(chaos, first, monkeypatch):
    clock, moved = [0.0], []
    monkeypatch.setattr("chaoslab.chaos.inject.time.monotonic", lambda: clock[0])
    for second in range(200):  # it moves for 100 seconds, and never again
        clock[0] += 1
        moved.append(chaos._stands_still(first + timedelta(hours=min(second, 100))))
    assert moved.index(True) == 100 + 61
    clock[0] += 3600  # a nap, or Kafka was away
    assert not chaos._stands_still(first + timedelta(hours=101)) and not chaos._stands_still(first + timedelta(hours=101))


def test_a_nap_of_the_computer_does_not_end_the_fault(chaos, topics, first, monkeypatch):
    """After waking up, the last message looks old, although the replay goes on in a moment."""
    tick(topics, first)
    now = chaos.plan(fault())
    tick(topics, now.start)
    assert not chaos.advance(now)
    an_hour_later, much_later = time.time() + 3600, time.monotonic() + 3600
    monkeypatch.setattr("chaoslab.monitoring.clock.time.time", lambda: an_hour_later)
    monkeypatch.setattr("chaoslab.chaos.inject.time.monotonic", lambda: much_later)
    assert not chaos.advance(now)
    assert events(chaos) == ["planned", "began"]


def test_a_model_is_not_released_for_a_fault_that_was_replaced(new_chaos, topics, releases, first, monkeypatch):
    """Someone stops it and plans the next one, just when it was about to begin."""
    tick(topics, first)
    chaos, other = new_chaos(), new_chaos()
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    begin, planned = chaos._begin, []

    def too_late(*arguments):
        other.stop()
        planned.append(other.plan(fault("data_drift", start_day=2)))
        begin(*arguments)

    monkeypatch.setattr(chaos, "_begin", too_late)
    chaos.advance(now)
    assert len(releases.history()) == 1 and chaos.current() == planned[0]
    assert events(chaos) == ["planned", "stopped", "planned"]


def test_two_commands_at_the_same_time_give_one_fault(new_chaos, topics, first):
    tick(topics, first)

    def plan(chaos):
        try:
            return chaos.plan(fault("data_drift"))
        except InjectionError:
            return None

    with ThreadPoolExecutor(4) as pool:
        accepted = [active for active in pool.map(plan, [new_chaos() for _ in range(4)]) if active]
    assert len(accepted) == 1 and Active.read(new_chaos().file) == accepted[0]
    assert events(new_chaos()) == ["planned"]


def test_a_config_for_other_data_is_refused(topics, worker, releases, lab, first, tmp_path):
    """Its days would not exist in this stream, and its versions could have the same numbers."""
    tick(topics, first)
    files = tmp_path / "faults.json", tmp_path / "log.jsonl", tmp_path / "champion.zip"
    with pytest.raises(InjectionError, match="runs fraud-unit"):  # whatever the command was
        Chaos(SERVERS, topics, releases, {**lab, "name": "real"}, *files)


def test_a_bad_model_with_which_the_platform_started_is_noticed(topics, database, releases, lab, first, tmp_path):
    """It was promoted by mistake, and then all data was erased."""
    version = fault_version(lab, 1.0, 1)
    releases.start(build(lab, version))
    tick(topics, first)
    files = tmp_path / "faults.json", tmp_path / "log.jsonl", tmp_path / "champion.zip"
    with pytest.raises(InjectionError, match="still runs"):
        Chaos(SERVERS, topics, releases, lab, *files).plan(fault())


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


def test_the_replay_gets_time_to_notice_although_measuring_its_speed_takes_long(chaos, topics, first, monkeypatch):
    """Otherwise the start would be in the past already, and the first purchases would go out unharmed."""

    an_hour = 3600  # in one second

    def measure():  # the last message is a while old, as at night
        tick(topics, day(first, 1), timestamp=int((time.time() - 5) * 1000))
        return an_hour

    tick(topics, first)
    monkeypatch.setattr(chaos, "_speed", measure)
    hours = (chaos.plan(fault(), now=True).start - day(first, 1)).total_seconds() / an_hour
    assert 5 + NOTICE <= hours < 5 + NOTICE + 1


def test_the_speed_is_right_even_if_messages_are_rare(chaos, first, monkeypatch):
    """Between two looks, nothing may have come, or everything at once. So two messages are compared."""
    looks = iter([Moment(first, 100.0, {}), Moment(first, 100.0, {}), Moment(first + timedelta(hours=3), 107.5, {})])
    monkeypatch.setattr(chaos._clock, "look", lambda: next(looks))
    assert chaos._speed() == 1440


def test_a_stop_counts_from_when_the_replay_has_noticed_it(chaos, topics, first, monkeypatch):
    tick(topics, first)
    chaos.plan(fault(duration_days=4))
    tick(topics, day(first, 2))
    monkeypatch.setattr(chaos, "_speed", lambda: 3600)
    chaos.stop()
    assert 1 <= (Active.read(chaos.file).end - day(first, 2)) / timedelta(hours=1) < 2


def test_a_replay_that_looks_for_faults_sends_the_same_as_ever_if_there_is_none(topics, stream, tmp_path):
    sent = replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")
    assert sent[topics.transactions] == len(pd.read_parquet(stream))


@pytest.mark.parametrize(("seed", "column"), [(1, "amount"), (2, "hour")])
def test_a_model_with_a_mistake_in_its_training_takes_the_way_of_any_release(chaos, topics, releases, first, seed, column):
    tick(topics, first)
    now = chaos.plan(fault("feature_skew", "high", seed=seed))
    tick(topics, now.start)
    assert not chaos.advance(now)
    known, strange = (releases.model(v).reference["columns"] for v in (releases.newest().champion, releases.newest().canary))
    assert [name for name in known if name != "score" and known[name] != strange[name]] == [column]
    tick(topics, now.end)
    assert chaos.advance(now) and releases.newest().canary is None
    assert "feature_skew" not in str(releases.history()) + str(releases.info(releases.history()[1].canary))  # nothing gives it away


def test_the_five_seeds_give_five_different_mistakes():
    """Otherwise seeds that nobody has seen would only repeat known ones."""
    for mistakes in MISCALCULATED.values():
        assert len({(name, by % 24 if name == "hour" else by) for name, by in mistakes}) == 5
    known = [MISCALCULATED[severity][seed] for severity in ("low", "medium", "high") for seed in (0, 1)]
    assert known == [("amount", 1.3), ("hour", 3), ("amount", 2), ("hour", 6), ("amount", 100), ("hour", 12)]  # in the docs


def test_a_rescue_before_the_first_purchase_is_no_failed_experiment(chaos, topics, releases, first):
    tick(topics, first)
    now = chaos.plan(fault("feature_skew", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    releases.rollback(releases.newest().canary, "incident 1")
    tick(topics, now.end)
    chaos.advance(now)
    assert "took the bad model back" in chaos.result(now)
