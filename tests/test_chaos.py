"""Faults that are injected on purpose. Each one must be exactly repeatable, or no result would count."""

import json
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
from confluent_kafka import Producer
from pydantic import ValidationError
from test_stream import FAST, SERVERS, send, work

from chaoslab.chaos.faults import Active, Fault, FaultFile, load_fault, stream_id
from chaoslab.chaos.inject import Chaos, InjectionError
from chaoslab.replay.transactions import replay
from chaoslab.serving.schema import Transaction
from chaoslab.stream import replay_headers

FOLDER = Path(__file__).parents[1] / "experiments/faults"
START = datetime(2020, 10, 10)


def fault(kind="broken_schema", severity="medium", **options):
    settings = {"start_after_hours": 1, "duration_hours": 24, "seed": 1, **options}
    return Fault(type=kind, severity=severity, **settings)


def active(kind="broken_schema", severity="medium", start=START, end=START + timedelta(days=1), stream="s", **options):
    return Active(fault=fault(kind, severity, **options), start=start, end=end, stream=stream)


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
    {"type": "earthquake"}, {"severity": "huge"}, {"duration_hours": 0}, {"start_after_hours": -1},
    {"typo": 1}, {"seed": None},
])
def test_a_config_with_a_mistake_is_refused(tmp_path, wrong):
    config = {"type": "data_drift", "severity": "low", "start_after_hours": 1, "duration_hours": 1, "seed": 1}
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
    now = active(severity="medium", stream=stream_id(SERVERS), **window)
    now.write(tmp_path / "faults.json")
    replay(stream, SERVERS, topics, FAST, tmp_path / "faults.json")
    rows = pd.read_parquet(stream)
    work(worker, topics, len(rows))
    hit = {r.txn_id for r in rows.itertuples() if "amount" not in now.change({"txn_id": r.txn_id, "amount": 1}, r.ts)}
    assert 40 < len(hit) < 110
    assert {i for [i] in query("SELECT txn_id FROM predictions")} == set(rows["txn_id"]) - hit
    assert set(query("SELECT reason, detail FROM rejected_events")) == {("invalid", "amount: missing")}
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


def test_a_new_fault_is_noticed_while_the_replay_runs(tmp_path):
    file, [event] = FaultFile(tmp_path / "faults.json", "s", every=0), purchases(1)
    assert file.change(dict(event), START) == event
    active(severity="high").write(tmp_path / "faults.json")
    assert file.change(dict(event), START) != event


# ---- the command -------------------------------------------------------------------------------


@pytest.fixture
def chaos(topics, releases, lab, tmp_path):
    return Chaos(SERVERS, topics, releases, lab, tmp_path / "faults.json", tmp_path / "log.jsonl",
                 tmp_path / "champion.zip")


def tick(topics, time):
    """The replay sends something at this simulated time."""
    producer = Producer({"bootstrap.servers": SERVERS})
    producer.produce(topics.labels, b"{}", headers=replay_headers(time))
    producer.flush(10)


def log_of(chaos):
    return [json.loads(line) for line in chaos.log.read_text().splitlines()]


def test_a_fault_is_planned_for_the_future_and_written_down(chaos, topics):
    tick(topics, START)
    now = chaos.plan(fault("data_drift", start_after_hours=6, duration_hours=48))
    assert (now.start, now.end) == (START + timedelta(hours=6), START + timedelta(hours=54))
    assert Active.read(chaos.file) == now
    [entry] = log_of(chaos)
    assert entry["fault"] == {"type": "data_drift", "severity": "medium", "start_after_hours": 6,
                              "duration_hours": 48, "seed": 1}
    assert entry["event"] == "planned" and entry["start"] == "2020-10-10T06:00:00"


def test_only_one_fault_at_a_time(chaos, topics):
    """Two at once would have two causes, and no answer would be right."""
    tick(topics, START)
    chaos.plan(fault())
    with pytest.raises(InjectionError, match="already"):
        chaos.plan(fault("data_drift"))
    tick(topics, START + timedelta(days=3))  # the first one is over by now
    chaos.plan(fault("data_drift"))


def test_nothing_is_planned_while_the_replay_does_not_run(chaos, topics):
    with pytest.raises(InjectionError, match="replay"):
        chaos.plan(fault())


def test_a_bad_model_is_trained_released_and_withdrawn_at_the_end(chaos, worker, topics, releases):
    tick(topics, START)
    now = chaos.plan(fault("bad_model", "high"))
    assert releases.newest().canary is None  # not before its time
    assert not chaos.advance(now)
    tick(topics, now.start)
    assert not chaos.advance(now)
    bad = releases.newest().canary
    assert bad and chaos.advance(now) is False and len(releases.history()) == 2
    tick(topics, now.end)
    assert chaos.advance(now) and releases.newest().canary is None and bad in releases.withdrawn()
    assert [entry["event"] for entry in log_of(chaos)] == ["planned", "began", "ended"]
    assert log_of(chaos)[1]["version"] == bad

    again = chaos.plan(fault("bad_model", "high"))  # the same config gives the very same model
    tick(topics, again.start)
    chaos.advance(again)
    assert releases.newest().canary == bad


def test_if_the_platform_already_rolled_back_the_end_changes_nothing(chaos, worker, topics, releases):
    tick(topics, START)
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    releases.rollback(releases.newest().canary)
    before = releases.newest()
    tick(topics, now.end)
    assert chaos.advance(now) and releases.newest() == before


def test_stopping_early_ends_the_fault_now(chaos, worker, topics, releases):
    tick(topics, START)
    chaos.plan(fault(duration_hours=100, start_after_hours=0.01))
    tick(topics, START + timedelta(hours=5))
    chaos.stop()
    assert Active.read(chaos.file).end == START + timedelta(hours=5)  # what was hit before stays hit
    now = chaos.plan(fault("bad_model", "high"))
    tick(topics, now.start)
    chaos.advance(now)
    chaos.stop()
    assert releases.newest().canary is None


def test_send_still_works_without_any_fault(topics, stream):
    assert send(stream, topics) == len(pd.read_parquet(stream))
