"""What the investigator may look at. Its tools are plain functions of a case, so they cannot change anything."""

from datetime import datetime, timedelta

import pytest
from conftest import as_version
from test_recovery import BAD_TRIAL, MODEL, Platform, set_aside
from test_rules import HEALTHY

from chaoslab.investigator.case import Case, load
from chaoslab.investigator.tools import TOOLS, call, facts
from chaoslab.recovery.recover import Recovery

NOW = datetime(2020, 11, 10)
HOUR, DAY = timedelta(hours=1), timedelta(days=1)


def case(**more):
    """Ten days, one round every two hours. The amounts begin to move half a day before the end."""
    rounds = [
        (NOW - i * 2 * HOUR, {**HEALTHY, "drift_psi[amount, 1d]": 0.4 if i < 6 else 0.01 + i / 100_000})
        for i in reversed(range(120))
    ]
    known = {
        "alarm": "inputs_moved", "subject": "", "at": NOW, "rounds": rounds, "releases": [], "set_aside": [], "earlier": [],
    }
    return Case(**(known | more))


def test_a_case_can_be_stored_and_read_again():
    one = case(releases=[{"release": 1, "at": None, "action": "start"}], set_aside=[{"at": NOW, "message": "x", "count": 2}])
    assert Case.model_validate_json(one.model_dump_json()) == one


# ---- the tools -------------------------------------------------------------------------------------


def test_metrics_over_time():
    found = call(case(), "get_metrics", {"name": "drift_psi", "hours": 24})
    assert found["rows"][-1]["at"] == "2020-11-10 00:00" and len(found["rows"]) == 13
    assert found["rows"][-1]["drift_psi[amount, 1d]"] == 0.4
    assert found["rows"][0]["drift_psi[amount, 1d]"] == pytest.approx(0.01012)
    assert not any(name.startswith("trial") for name in found["rows"][0])


def test_a_long_look_back_is_thinned_out_but_keeps_the_newest():
    found = call(case(), "get_metrics", {"name": "drift_psi", "hours": 240})
    assert len(found["rows"]) <= 25 and found["rows"][-1]["at"] == "2020-11-10 00:00"


def test_the_drift_report_compares_now_with_before():
    found = call(case(), "get_drift_report", {})
    assert found["now"]["drift_psi[amount, 1d]"] == 0.4
    assert found["a day ago"]["drift_psi[amount, 1d]"] < 0.02
    assert found["highest in the days before that"]["drift_psi[amount, 1d]"] < 0.02


def test_models_can_only_be_compared_during_a_trial():
    found = call(case(), "compare_models", {})
    assert (found["champion"], found["on trial"]) == ("1", "2") and found["now"]["trial_agreement"] == 0.8
    without = case(rounds=[(NOW, {**HEALTHY, "canary": None})])
    assert call(without, "compare_models", {}) == {"champion": "1", "on trial": None}


def test_recent_changes_are_releases_and_earlier_incidents():
    one = case(
        releases=[{"release": 1, "at": None, "action": "start"}, {"release": 2, "at": NOW - 3 * DAY, "action": "canary"}],
        earlier=[{"incident": 1, "at": NOW - 9 * DAY, "alarm": "inputs_moved"}],
    )
    found = call(one, "get_recent_changes", {"days": 5})
    assert [r["release"] for r in found["releases"]] == [2] and found["earlier incidents"] == []
    found = call(one, "get_recent_changes", {"days": 10})
    assert [r["release"] for r in found["releases"]] == [1, 2] and len(found["earlier incidents"]) == 1


def test_logs_are_searched_and_summed_up():
    one = case(set_aside=[
        {"at": NOW - 30 * HOUR, "message": "amount: missing", "count": 5},
        {"at": NOW - 3 * HOUR, "message": "amount: missing", "count": 7},
        {"at": NOW - 2 * HOUR, "message": "ts: in the future", "count": 1},
    ])
    found = call(one, "search_logs", {"query": "AMOUNT", "hours": 24})
    assert found["messages"] == [{"message": "amount: missing", "count": 7, "first": "2020-11-09 21:00", "last": "2020-11-09 21:00"}]
    assert len(call(one, "search_logs", {"query": "", "hours": 240})["messages"]) == 2


@pytest.mark.parametrize("name, arguments", [
    ("drop_table", {}), ("get_metrics", {"name": "passwords", "hours": 5}), ("get_metrics", {"name": "drift_psi", "hours": -1}),
    ("get_metrics", {"name": "drift_psi", "hours": 10_000}), ("search_logs", {"query": 5, "hours": 5}),
    ("get_drift_report", {"extra": 1}), ("get_metrics", None),
])
def test_a_call_that_makes_no_sense_is_refused(name, arguments):
    with pytest.raises(ValueError):
        call(case(), name, arguments)


def test_every_tool_is_described_strictly():
    assert [tool["name"] for tool in TOOLS] == [
        "get_metrics", "get_drift_report", "compare_models", "get_recent_changes", "search_logs"
    ]
    for tool in TOOLS:
        assert tool["strict"] and tool["description"]
        assert tool["input_schema"]["additionalProperties"] is False
        assert set(tool["input_schema"]["required"]) == set(tool["input_schema"]["properties"])


def test_facts_are_all_numbers_with_their_names():
    found = facts({"now": {"a": 1, "b": "text", "c": None}, "rows": [{"a": 2.5}], "d": True})
    assert found == {("a", 1), ("a", 2.5)}


# ---- a case from the running platform -------------------------------------------------------------


@pytest.fixture
def platform(database_url, database, releases):
    releases.start(MODEL)
    return Platform(database_url, database, releases)


def test_a_case_ends_at_the_moment_of_the_alarm(platform):
    """What happened later, what the rules said and what a version scored in its test must not be in there."""
    platform.look_for(days=1)
    set_aside(platform, 3, platform.now - 5 * HOUR, answered=0)
    platform.releases.canary(as_version(MODEL, "2", test_pr_auc=0.004), 0.1)
    platform.look(**BAD_TRIAL)
    platform.look()
    set_aside(platform, 4, platform.now - HOUR, answered=0, start=100)
    found = load(platform.url, 1)
    assert (found.alarm, found.subject, found.at) == ("trial_looks_bad", "2", platform.now - 2 * HOUR)
    assert found.rounds[-1][1]["trial_agreement"] == 0.05 and len(found.rounds) == 13
    assert [(r["release"], r["action"], r["on trial"]) for r in found.releases] == [(1, "start", None), (2, "canary", "2")]
    assert sum(entry["count"] for entry in found.set_aside) == 3
    text = found.model_dump_json()
    for secret in ("rollback", "bad_model", "roll back", "0.004", "test_pr_auc"):
        assert secret not in text


def test_a_case_goes_back_ten_days_and_knows_earlier_incidents_without_their_causes(platform):
    platform.look(**{"drift_psi[amount, 1d]": 0.4})
    platform.look_for(days=12)
    platform.look(**{"processed_recently[nobody]": 300})
    found = load(platform.url, 2)
    assert found.at - found.rounds[0][0] <= 10 * DAY
    [earlier] = found.earlier
    assert earlier["alarm"] == "inputs_moved" and "cause" not in earlier


def test_what_was_only_known_later_is_not_in_a_case(platform, database):
    """The replay stops, so the simulated time stands still, but the monitor and the worker go on."""
    platform.releases.canary(as_version(MODEL, "2"), 0.1)
    platform.look(**BAD_TRIAL)
    platform.measure(hours=0)
    set_aside(platform, 5, platform.now - HOUR, answered=0)  # sent before the alarm, but handled after it
    found = load(platform.url, 1)
    assert found.rounds[-1][1]["trial_agreement"] == 0.05 and found.set_aside == []


def test_whole_numbers_stay_exact():
    [row] = call(case(rounds=[(NOW, {"purchases_last_day[1]": 24_481.0})]), "get_metrics", {"name": "purchases_last_day", "hours": 1})["rows"]
    assert row["purchases_last_day[1]"] == 24_481


def test_loading_a_case_cannot_write(platform):
    import psycopg

    from chaoslab.investigator.case import read_only
    with read_only(platform.url) as connection, pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        connection.execute("DELETE FROM incidents")


def test_the_recovery_program_needs_no_ai_library():
    """It must stay small and must not break when that library does."""
    import subprocess
    import sys
    code = "import sys, chaoslab.recovery.recover; print('anthropic' in sys.modules, 'pandas' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout.split() == ["False"] * 2
    assert Recovery
