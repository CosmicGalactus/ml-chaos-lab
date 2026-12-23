"""What the platform made of each fault. The injector's log knows the truth."""

import json
from datetime import UTC, datetime, timedelta

import pytest

from chaoslab.chaos.results import as_table, false_alarms, injected, keep, results
from chaoslab.recovery.incidents import Incident

START, REAL = datetime(2020, 10, 14), datetime(2026, 12, 23, tzinfo=UTC)
HOUR, DAY = timedelta(hours=1), timedelta(days=1)


def entry(event="ended", kind="bad_model", number="f1", days=4, stream="s", after=0, **more):
    return {
        "event": event, "id": number, "stream": stream, "start": (START + after * DAY).isoformat(),
        "end": (START + (after + days) * DAY).isoformat(), "data": "real", "speed": 1440, "version": "4",
        "fault": {"type": kind, "severity": "high", "start_day": 10, "duration_days": days, "seed": 1}, **more,
    }


def result(fault, incidents):
    [found] = results([fault], incidents)
    return found


def incident(hours, alarm="trial_looks_bad", subject="4", cause="bad_model", action="roll back", eased=2,
             outcome="repaired", number=1, **more):
    opened = START + hours * HOUR
    known = dict.fromkeys(Incident._fields) | {
        "id": number, "alarm": alarm, "subject": subject, "round_id": 1, "opened_at": opened, "cause": cause,
        "action": action, "decided_by": "rules", "eased_at": eased and opened + eased * HOUR, "outcome": outcome,
        "note": "", "retraining": {}, "opened_really": REAL, "decided_really": REAL + timedelta(milliseconds=20),
    }
    return Incident(**(known | more))


@pytest.fixture
def log(tmp_path):
    def _write(*entries):
        file = tmp_path / "log.jsonl"
        file.write_text("\n".join(map(json.dumps, entries)))
        return file

    return _write


def test_it_reads_every_fault_that_really_began_in_this_stream(log):
    file = log(
        entry("planned"), entry("began"), entry("stopped", days=1),  # ended early: the last line counts
        entry("planned", number="f2"),  # never began
        entry("planned", number="f3", stream="old"), entry("began", number="f3", stream="old"),
    )
    [found] = injected(file, "s")
    assert found["id"] == "f1" and found["end"] == START + DAY


def test_a_fault_that_was_found_and_repaired(log):
    [fault] = injected(log(entry("began"), entry()), "s")
    found = result(fault, [incident(hours=8)])
    assert (found["type"], found["severity"], found["seed"]) == ("bad_model", "high", 1)
    assert (found["noticed_after_hours"], found["eased_after_hours"]) == (8, 10)
    assert (found["cause"], found["right_cause"], found["action"]) == ("bad_model", True, "roll back")
    assert (found["outcome"], found["decided_by"]) == ("repaired", "rules")
    assert found["decided_after_seconds"] == pytest.approx(0.02)


def test_a_fault_that_nobody_noticed(log):
    [fault] = injected(log(entry("began"), entry()), "s")
    found = result(fault, [incident(hours=-5, closed_at=START - HOUR), incident(hours=24 * 7)])
    assert found["noticed_after_hours"] is None and not found["right_cause"] and found["outcome"] == "not noticed"


def test_a_fault_that_goes_on_may_still_be_noticed(log):
    [fault] = injected(log(entry("began")), "s")
    assert result(fault, [])["outcome"] == "not noticed yet"


@pytest.mark.parametrize("pause, first_is_open, clear", [(1, False, False), (3, True, False), (3, False, True)])
def test_faults_too_close_to_each_other_are_not_compared(log, pause, first_is_open, clear):
    """The aftermath of the first could be taken for the second. And while an incident is open, the same alarm
    does not open another one."""
    first, second = injected(log(
        entry("began"), entry(), entry("began", number="f2", after=4 + pause), entry(number="f2", after=4 + pause),
    ), "s")
    known = [
        incident(8, closed_at=None if first_is_open else START + 4 * DAY),
        incident(24 * (4 + pause) + 5, number=2),
    ]
    one, two = results([first, second], known)
    assert one["outcome"] == "repaired" and one["noticed_after_hours"] == 8
    assert one["other_incidents"] == 0
    assert (two["outcome"] == "repaired") == clear
    if not clear:
        assert two["outcome"] == "too close to another fault" and two["cause"] is None


def test_a_wrong_cause_is_not_a_right_one(log):
    [fault] = injected(log(entry("began"), entry()), "s")
    found = result(fault, [incident(hours=8, cause="data_drift", action="retrain", outcome=None, eased=None)])
    assert not found["right_cause"] and found["eased_after_hours"] is None and found["outcome"] == "still open"


def test_what_a_fault_leaves_behind_is_no_false_alarm(log):
    """When a long drift ends, the inputs move again, away from what is normal for the new model."""
    faults = injected(log(entry("began", kind="data_drift"), entry(kind="data_drift")), "s")
    first = incident(8, "inputs_moved", "", "data_drift", "retrain")
    after = incident(24 * 4 + 20, "inputs_moved", "", "data_drift", "retrain", number=2)
    wrong = incident(24 * 9, "inputs_moved", "", "data_drift", "retrain", number=3)
    assert false_alarms(faults, [first, after, wrong]) == [wrong]
    assert result(faults[0], [first, after, wrong])["other_incidents"] == 1
    assert false_alarms([], [first]) == [first]


def test_a_second_look_replaces_the_first_one(tmp_path):
    """The incident may still have been open then."""
    file = tmp_path / "results.jsonl"
    keep(file, [{"id": "f1", "outcome": "still open"}, {"id": "f2", "outcome": "repaired"}])
    keep(file, [{"id": "f1", "outcome": "repaired"}, {"id": "f3", "outcome": "bridged"}])
    lines = [json.loads(line) for line in file.read_text().splitlines()]
    assert lines == [{"id": "f2", "outcome": "repaired"}, {"id": "f1", "outcome": "repaired"},
                     {"id": "f3", "outcome": "bridged"}]


def test_a_cut_off_line_does_not_stop_it(tmp_path):
    file = tmp_path / "results.jsonl"
    file.write_text('{"id": "f1", "outcome": "repaired"}\n{"id": "f2", "outc')
    keep(file, [{"id": "f3", "outcome": "bridged"}])
    assert [json.loads(line)["id"] for line in file.read_text().splitlines()] == ["f1", "f3"]


def test_the_table_is_readable(log):
    faults = injected(log(entry("began"), entry()), "s")
    lines = as_table([result(faults[0], [incident(hours=8)]), result(faults[0], [])])
    assert lines[0].split("  ")[0] == "fault"
    assert "bad_model high 1" in lines[1] and "8 h" in lines[1] and "repaired" in lines[1]
    assert "not noticed" in lines[2]
    assert len({len(line.rstrip()) > 0 for line in lines}) == 1


def test_an_alarm_that_is_faster_than_the_clock_counts(log):
    """At a day in twelve seconds, a single second is two hours."""
    [fault] = injected(log(entry("began", speed=7200), entry(speed=7200)), "s")
    found = result(fault, [incident(-1)])
    assert (found["outcome"], found["noticed_after_hours"], found["other_incidents"]) == ("repaired", 0, 0)
    assert result(fault, [incident(-6)])["outcome"] == "too close to another fault"  # that one was something else
    [slow] = injected(log(entry("began"), entry()), "s")
    assert result(slow, [incident(-1)])["outcome"] == "too close to another fault"


def test_an_alarm_before_changed_purchases_is_a_false_one(log):
    """They carry their own time, so nothing about them can be noticed too early."""
    [fault] = injected(log(entry("began", kind="data_drift", speed=7200), entry(kind="data_drift", speed=7200)), "s")
    assert not result(fault, [incident(-1, alarm="inputs_moved", subject="", cause="data_drift")])["right_cause"]
