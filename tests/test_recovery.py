"""Recovery with real PostgreSQL. The rounds of the monitor are made up here, one every two hours."""

import time
from datetime import datetime, timedelta

import pytest
from conftest import as_version
from prometheus_client import CollectorRegistry
from test_rules import HEALTHY

from chaoslab.recovery.incidents import Incidents, decide, describe
from chaoslab.recovery.policy import CALL_A_HUMAN
from chaoslab.recovery.recover import Overview, Recovery
from chaoslab.recovery.rules import Diagnosis, Evidence, diagnose
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.database import Rejection

START = datetime(2020, 11, 1)
HOUR, DAY = timedelta(hours=1), timedelta(days=1)
MODEL = Bundle({"model": "fraud-unit", "version": "1", "run_id": "a"}, {}, b"")

BAD_TRIAL = {"trial_agreement": 0.05}
BROKEN = {"processed_recently[nobody]": 300}
DRIFT = {"drift_psi[amount, 1d]": 0.4}
NORMAL = {**HEALTHY, "canary": None, "alert_share[1]": 0.009, "expected_alert_share[1]": 0.008}


class Platform:
    """A platform without a worker and a monitor. It says itself what they would have measured."""

    def __init__(self, url, database, releases):
        self.url, self.database, self.releases = url, database, releases
        self.incidents, self.now = Incidents(url), START
        self.restart()

    def restart(self, **options):
        self.recovery = Recovery(self.url, **options)

    def measure(self, hours=2.0, without=(), **more):
        """One more round, that recovery has not seen yet. What runs is taken from the release log."""
        self.now += timedelta(hours=hours)
        release = self.releases.newest()
        numbers = {**NORMAL, "champion": release.champion, "canary": release.canary, **more}
        self.database.save_round(self.now, {k: v for k, v in numbers.items() if k not in without})
        return self.now

    def look(self, hours=2.0, **more):
        now = self.measure(hours, **more)
        self.recovery.step()
        return now

    def look_for(self, days, **more):
        for _ in range(round(days * 12)):
            self.look(**more)

    def newest(self):
        return self.incidents.all()[-1]

    def is_quiet(self):
        return not self.incidents.all(only_open=True)

    def log(self):
        return [(r.action, r.version, r.reason) for r in self.releases.history()]


@pytest.fixture
def platform(database_url, database, releases):
    releases.start(MODEL)
    return Platform(database_url, database, releases)


@pytest.fixture
def trial(platform):
    platform.releases.canary(as_version(MODEL, "2"), 0.1)
    return platform


def set_aside(platform, count, first, *, answered, start=0):
    """Broken purchases, one a minute. Simple rules answered the last ones."""
    platform.database.save([], [
        Rejection(0, start + i, "invalid", "amount: missing", b"{}", first + timedelta(minutes=i), f"b{start + i}",
                  *((False, "no rule") if i >= count - answered else (None, None)))
        for i in range(count)
    ])


def test_healthy_numbers_open_nothing(platform):
    platform.look_for(days=2)
    assert platform.incidents.all() == []


# ---- a bad model on trial ------------------------------------------------------------------------


def test_a_bad_version_is_rolled_back_at_once(trial):
    trial.look()
    noticed = trial.look(**BAD_TRIAL)
    assert trial.log()[-1] == ("rollback", "2", "incident 1")
    found = trial.newest()
    assert (found.alarm, found.subject, found.opened_at) == ("trial_looks_bad", "2", noticed)
    assert (found.cause, found.action, found.decided_by) == ("bad_model", "roll back", "rules")
    assert found.evidence == [["trial_agreement", 0.05, "at least 0.55"]]
    assert found.acted_at == noticed and found.outcome is None  # nobody has checked yet

    checked = trial.look()
    assert (trial.newest().outcome, trial.newest().eased_at) == ("repaired", checked)


def test_an_incident_stays_open_until_all_was_quiet_for_a_day(trial):
    trial.look(**BAD_TRIAL)
    first_quiet = trial.look()
    trial.look_for(days=1 - 2 / 24)
    assert trial.newest().closed_at is None
    trial.look()
    assert trial.newest().closed_at == first_quiet + DAY


def test_nothing_is_done_twice(trial):
    trial.look(**BAD_TRIAL)
    before = trial.log()
    for _ in range(3):
        trial.recovery.step()  # the same round again
        trial.restart()  # and by a program that has forgotten it
        trial.recovery.step()
    trial.look()
    assert trial.log() == before and len(trial.incidents.all()) == 1


def test_another_bad_version_is_stopped_even_during_the_cooldown(trial):
    trial.look(**BAD_TRIAL)
    trial.releases.canary(as_version(MODEL, "3"), 0.1)
    trial.look(**BAD_TRIAL)
    assert trial.log()[-1] == ("rollback", "3", "incident 2")


def test_a_version_that_was_let_in_again_is_judged_again(trial):
    trial.look(**BAD_TRIAL)
    trial.look_for(days=1.2)
    trial.releases.canary(as_version(MODEL, "2"), 0.1, by_name=True)
    trial.look(**BAD_TRIAL)
    assert trial.log()[-1] == ("rollback", "2", "incident 2")


def test_a_bad_version_that_returns_at_once_is_a_case_for_a_human(trial):
    """Only a human can let it in again. If two disagree with the platform, it must not go back and forth."""
    trial.look(**BAD_TRIAL)
    trial.look()
    trial.releases.canary(as_version(MODEL, "2"), 0.1, by_name=True)
    trial.look(**BAD_TRIAL)
    assert trial.newest().outcome == "human" and "came back" in trial.newest().note
    assert trial.newest().eased_at is None  # the harm goes on
    assert trial.releases.newest().canary == "2" and len(trial.incidents.all()) == 1


def test_it_also_notices_that_when_it_has_not_checked_yet(trial):
    trial.look(**BAD_TRIAL)
    trial.releases.canary(as_version(MODEL, "2"), 0.1, by_name=True)
    trial.look(**BAD_TRIAL)
    assert trial.newest().outcome == "human" and "came back" in trial.newest().note


def test_when_a_human_promotes_the_version_its_trial_is_over(trial):
    """They know better, and the alarm is only about trials. So the incident must close some day."""
    trial.restart(automatic=False)
    trial.look(**BAD_TRIAL)
    trial.database._connection.execute(
        "INSERT INTO releases (id, action, version, champion, share, reason) VALUES (3, 'promote', '2', '2', 0, '')"
    )
    trial.look_for(days=1.2)
    assert trial.is_quiet() and trial.newest().outcome == "human"


def test_it_takes_no_credit_for_what_someone_else_did(trial):
    trial.measure(**BAD_TRIAL)
    trial.releases.rollback("2", "by hand")
    trial.recovery.step()
    trial.look()
    assert trial.log()[-1] == ("rollback", "2", "by hand")
    assert trial.newest().outcome == "over by itself"


def test_if_the_rollback_does_not_help_a_human_is_called(trial, monkeypatch):
    monkeypatch.setattr(trial.recovery.releases, "rollback", lambda *_, **__: None)
    trial.look(**BAD_TRIAL)
    trial.look(**BAD_TRIAL)
    assert trial.newest().outcome is None
    trial.look(hours=12, **BAD_TRIAL)
    assert trial.newest().outcome == "human" and "still runs" in trial.newest().note


def test_a_rollback_that_is_refused_is_a_case_for_a_human(trial):
    """Someone promoted the version after the monitor had measured."""
    trial.measure(**BAD_TRIAL)
    with trial.database._connection.transaction():
        trial.database._connection.execute(
            "INSERT INTO releases (id, action, version, champion, share, reason) VALUES"
            " (3, 'promote', '2', '2', 0, '')"
        )
    trial.recovery.step()
    assert trial.newest().outcome == "human" and "is the champion" in trial.newest().note
    assert trial.releases.newest().champion == "2"  # a human wanted it, and only a human may remove it


# ---- broken purchases ----------------------------------------------------------------------------


def test_simple_rules_answer_until_the_sender_is_repaired(platform):
    platform.look(**BROKEN)
    assert platform.newest().action == "use simple rules" and platform.database.emergency()
    set_aside(platform, 100, platform.now + HOUR, answered=60)
    platform.look(hours=4, **BROKEN)
    found = platform.newest()
    assert found.outcome == "bridged"
    assert found.eased_at == START + 3 * HOUR + timedelta(minutes=40)  # the first one that got an answer

    platform.look_for(days=2, **{"processed_recently[simple rules]": 300})
    assert platform.database.emergency()
    platform.look_for(days=1)
    assert platform.database.emergency()
    platform.look()
    assert not platform.database.emergency() and platform.is_quiet()


def test_missing_numbers_do_not_switch_the_simple_rules_off(platform):
    platform.look(**BROKEN)
    platform.look_for(days=3, without=["processed_recently[nobody]"])
    assert platform.database.emergency()
    platform.look_for(days=1)  # the day begins with the first number, not before
    assert platform.database.emergency()
    platform.look()
    assert not platform.database.emergency()


def test_what_happened_while_it_was_not_looking_counts_too(platform):
    """The sender breaks purchases on and off, and the recovery program was down in between."""
    platform.look(**BROKEN)
    platform.look()
    platform.measure(hours=12, **BROKEN)  # nobody has seen this round
    platform.look(hours=13)
    assert platform.database.emergency() and not platform.newest().closed_at
    platform.look_for(days=1)
    assert platform.is_quiet()


def test_if_too_little_is_left_for_the_rules_a_human_is_called(platform):
    platform.look(**BROKEN)
    set_aside(platform, 100, platform.now, answered=0)
    platform.look(**BROKEN)
    assert platform.newest().outcome is None
    platform.look(hours=12, **BROKEN)
    assert platform.newest().outcome == "human"
    assert platform.database.emergency()  # a few answers are better than none


def test_a_human_is_also_called_if_the_rules_stop_helping_later(platform):
    """First only the amount is missing, and later the card as well."""
    platform.look(**BROKEN)
    set_aside(platform, 100, platform.now, answered=100)
    platform.look(**BROKEN)
    assert platform.newest().outcome == "bridged"
    platform.look(hours=12, **BROKEN)
    assert platform.newest().outcome == "bridged"  # nothing new came
    set_aside(platform, 100, platform.now, answered=0, start=1_000)
    platform.look(**BROKEN)
    assert platform.newest().outcome == "human" and platform.database.emergency()


def test_a_fault_that_ends_before_anything_was_answered_is_over_by_itself(platform):
    platform.look(**BROKEN)
    platform.look_for(days=1.2)
    assert platform.newest().outcome == "over by itself" and platform.is_quiet()


# ---- drift ---------------------------------------------------------------------------------------


def test_drift_that_ends_soon_changes_nothing(platform):
    platform.look_for(days=4, **DRIFT)
    assert platform.newest().action == "retrain" and platform.newest().acted_at is None
    quiet = platform.look()
    platform.look_for(days=1)
    found = platform.newest()
    assert (found.outcome, found.eased_at, found.closed_at) == ("over by itself", quiet, quiet + DAY)
    assert len(platform.log()) == 1


def test_without_a_new_model_a_human_is_called_in_the_end(platform):
    platform.look_for(days=18, **DRIFT)
    assert platform.newest().outcome is None
    platform.look_for(days=0.5, **DRIFT)
    assert platform.newest().outcome == "human" and "no new model" in platform.newest().note


def releasing(platform):
    return {"state": "releasing", "version": "2", "since": platform.now.isoformat()}


def release_retrained(platform):
    """What the training program does when the gate is passed."""
    info = {"gate": {"passed": True}}
    platform.releases.canary(as_version(MODEL, "2", **info), 0.5)
    platform.database._connection.execute(
        "INSERT INTO releases (id, action, version, champion, share, reason) VALUES (3, 'promote', '2', '2', 0, '')"
    )
    platform.incidents.change(
        platform.newest().id, acted_at=platform.now, retraining={"state": "released", "version": "2"}
    )


def test_a_new_model_counts_as_a_repair_once_the_alerts_are_back_to_normal(platform):
    platform.look_for(days=2, **DRIFT)
    release_retrained(platform)
    new = {"alert_share[2]": 0.028, "expected_alert_share[2]": 0.008}  # a busy, but healthy day
    platform.look(**new)
    assert platform.newest().outcome is None  # not yet a whole day
    platform.look_for(days=1, **new)
    assert platform.newest().outcome == "repaired"
    platform.look_for(days=0.2, **new)
    assert platform.is_quiet()


def test_when_the_inputs_move_again_right_after_a_repair_a_new_incident_takes_over(platform):
    """The drift ends. What was normal before is now strange for the new model. The first incident is still
    open then, and must not stand in the way."""
    platform.look_for(days=2, **DRIFT)
    release_retrained(platform)
    new = {"alert_share[2]": 0.01, "expected_alert_share[2]": 0.008}
    platform.look_for(days=0.8, **new)
    platform.look_for(days=0.4, **new, **DRIFT)
    first, second = platform.incidents.all()
    assert first.outcome == "repaired" and first.closed_at
    assert second.action == "retrain" and not second.acted_at


def test_a_new_model_that_floods_everyone_with_alerts_is_taken_back(platform):
    platform.look_for(days=2, **DRIFT)
    release_retrained(platform)
    platform.look_for(days=1, **{"alert_share[2]": 0.04, "expected_alert_share[2]": 0.008})
    assert platform.log()[-1] == ("rollback", "2", "incident 1")
    assert platform.newest().outcome == "human"


def test_a_new_model_whose_undoing_is_refused_does_not_stop_everything_else(platform):
    """Someone has withdrawn the old champion, so there is nothing to go back to."""
    platform.look_for(days=2, **DRIFT)
    release_retrained(platform)
    platform.releases.rollback("1", "by hand")
    platform.look_for(days=1, **BROKEN, **{"alert_share[2]": 0.04, "expected_alert_share[2]": 0.008})
    drift, broken = platform.incidents.all()
    assert drift.outcome == "human" and "5.0 times" in drift.note and "no earlier champion" in drift.note
    assert broken.action == "use simple rules" and platform.database.emergency()


@pytest.mark.parametrize("numbers", [{}, {"alert_share[2]": 0.0, "expected_alert_share[2]": 0.008}])
def test_a_new_model_that_nobody_can_judge_is_a_case_for_a_human(platform, numbers):
    """Either there are no numbers about it, or it never raises an alert. That can happen on a good day, but
    it proves nothing."""
    platform.look_for(days=2, **DRIFT)
    release_retrained(platform)
    platform.look_for(days=2.9, **numbers)  # the incident may not close either
    assert platform.newest().outcome is None and not platform.is_quiet()
    platform.look_for(days=0.3, **numbers)
    assert platform.newest().outcome == "human"


def test_the_time_does_not_run_out_while_a_new_model_is_being_released(platform):
    """Otherwise nobody would check that model."""
    platform.look_for(days=17.9, **DRIFT)
    platform.incidents.change(1, retraining=releasing(platform))
    platform.look_for(days=0.5, **DRIFT)
    assert platform.newest().outcome is None
    release_retrained(platform)
    platform.look_for(days=1.1, **{"alert_share[2]": 0.04, "expected_alert_share[2]": 0.008})
    assert platform.log()[-1] == ("rollback", "2", "incident 1")


@pytest.mark.parametrize("by_human", [False, True])
def test_but_not_for_ever(platform, by_human):
    platform.look(**DRIFT)
    if by_human:
        decide(platform.incidents, 1, "retrain")
    platform.releases.canary(as_version(MODEL, "2", gate={}), 0.5, reason="incident 1")
    platform.incidents.change(1, retraining=releasing(platform))
    platform.look_for(days=2.9, **DRIFT)
    assert platform.newest().outcome is None
    platform.look_for(days=0.3, **DRIFT)
    assert platform.newest().outcome == "human"
    assert platform.releases.newest().canary is None  # it must not stay on trial, where nobody judges it


def test_a_trial_that_the_training_left_behind_ends_with_its_incident(platform):
    """The training program was stopped just after it had put its version on trial, and then the drift ended."""
    platform.look(**DRIFT)
    platform.releases.canary(as_version(MODEL, "2", gate={}), 0.5, reason="incident 1")
    platform.incidents.change(1, retraining={"state": "waiting for its release", "version": "2"})
    platform.look_for(days=1.2)
    assert platform.is_quiet() and platform.log()[-1] == ("rollback", "2", "incident 1")


def test_a_trial_that_a_human_has_started_does_not_end_with_the_incident(platform):
    platform.look(**DRIFT)
    platform.releases.canary(as_version(MODEL, "2", gate={}), 0.5, reason="incident 1")
    platform.releases.rollback("2")
    platform.releases.canary(as_version(MODEL, "2", gate={}), 0.1, by_name=True)
    platform.incidents.change(1, retraining={"state": "refused", "version": "2"})
    platform.look_for(days=1.2)
    assert platform.is_quiet() and platform.releases.newest().canary == "2"


def test_an_odd_note_of_the_training_program_does_not_stop_everything_else(platform):
    platform.look(**DRIFT)
    platform.incidents.change(1, acted_at=platform.now, retraining={"state": "released"})
    platform.look(**DRIFT, **BROKEN)
    assert platform.incidents.all()[0].outcome == "human" and platform.database.emergency()


@pytest.mark.parametrize("share, outcome", [(0.0, "nothing to do"), (0.015, "nothing to do"), (0.02, "human")])
def test_when_the_gate_refuses_the_alerts_decide_whether_that_is_fine(platform, share, outcome):
    platform.look_for(days=2, **DRIFT)
    platform.incidents.change(platform.newest().id, retraining={"state": "refused"})
    platform.look(**DRIFT, without=["alert_share[1]"])
    assert platform.newest().outcome is None
    platform.look(**DRIFT, **{"alert_share[1]": share})
    assert platform.newest().outcome == outcome


def test_nothing_to_do_does_not_hold_when_it_gets_worse(platform):
    platform.look_for(days=2, **DRIFT)
    platform.incidents.change(1, retraining={"state": "refused"})
    platform.look(**DRIFT)
    platform.look_for(days=1, **DRIFT, **{"alert_share[1]": 0.025})  # as on some healthy days
    assert platform.newest().outcome == "nothing to do"
    platform.look(**DRIFT, **{"alert_share[1]": 0.05})
    assert platform.newest().outcome == "human"


def test_a_better_model_that_does_not_work_is_not_the_same_as_no_better_model(platform):
    platform.look_for(days=2, **DRIFT)
    platform.incidents.change(1, retraining={"state": "refused", "passed": True, "reason": "it cannot score"})
    platform.look(**DRIFT)
    assert platform.newest().outcome == "human" and platform.newest().note == "it cannot score"


# ---- unknown causes, and who may act ---------------------------------------------------------------


def test_missed_frauds_call_a_human(platform):
    platform.look(**{"live_recall[1]": 0.7})
    found = platform.newest()
    assert (found.cause, found.action, found.outcome) == ("unknown", CALL_A_HUMAN, "human")


def test_missed_frauds_are_no_news_during_and_after_another_incident(platform):
    """Labels are a week late and cover a week. So they still tell of an incident that is long over."""
    platform.look(**DRIFT)
    platform.look_for(days=14, **{"live_recall[1]": 0.7})
    assert [i.alarm for i in platform.incidents.all()] == ["inputs_moved"]
    platform.look_for(days=2, **{"live_recall[1]": 0.7})
    assert [i.alarm for i in platform.incidents.all()] == ["inputs_moved", "frauds_missed"]


def test_a_bad_version_on_trial_does_not_explain_missed_frauds(trial):
    """The champion scores every purchase during a trial, so its accuracy is its own."""
    trial.look(**BAD_TRIAL)
    trial.look(**{"live_recall[1]": 0.7})
    assert [i.alarm for i in trial.incidents.all()] == ["trial_looks_bad", "frauds_missed"]


# ---- a human decides -----------------------------------------------------------------------------


def test_a_human_can_decide_and_the_platform_does_it_and_checks_it(platform):
    platform.restart(automatic=False)
    platform.look(**BROKEN)
    platform.look(**BROKEN)
    assert platform.newest().outcome == "human" and not platform.database.emergency()
    time.sleep(0.2)
    decide(platform.incidents, 1, "use simple rules")
    found = platform.newest()
    assert found.decided_really > found.opened_really + timedelta(seconds=0.2)  # the time of the human
    platform.look(**BROKEN)
    assert platform.database.emergency() and platform.newest().decided_by == "a human"
    set_aside(platform, 50, platform.now, answered=50)
    platform.look(**BROKEN)
    assert platform.newest().outcome == "bridged"


def test_a_human_can_still_ask_for_a_new_model_when_the_time_for_it_is_over(platform):
    platform.look_for(days=18.5, **DRIFT)
    assert platform.newest().outcome == "human"
    decide(platform.incidents, 1, "retrain")
    platform.look_for(days=1, **DRIFT)
    assert platform.newest().state == "waiting for labels"


def test_a_human_can_only_choose_known_actions_for_open_incidents(platform):
    platform.look(**BROKEN)
    with pytest.raises(ValueError, match="roll back"):
        decide(platform.incidents, 1, "switch it off and on again")
    with pytest.raises(ValueError, match="no open incident 7"):
        decide(platform.incidents, 7, "retrain")
    with pytest.raises(ValueError, match="not about a version"):
        decide(platform.incidents, 1, "roll back")


def test_a_human_has_to_wait_while_a_new_model_is_being_released(platform):
    """Otherwise nobody would know any more which version is on trial, and why."""
    platform.look(**DRIFT)
    platform.incidents.change(1, retraining=releasing(platform))
    with pytest.raises(ValueError, match="being released"):
        decide(platform.incidents, 1, "use simple rules")
    assert platform.newest().action == "retrain"


def test_the_training_cannot_release_for_an_incident_that_wants_something_else_now(platform):
    platform.look(**DRIFT)
    decide(platform.incidents, 1, "use simple rules")
    assert not platform.incidents.claim(1, releasing(platform))


def test_a_human_may_remove_a_champion(platform):
    platform.releases.canary(as_version(MODEL, "2"), 0.1)
    platform.database._connection.execute(
        "INSERT INTO releases (id, action, version, champion, share, reason) VALUES (3, 'promote', '2', '2', 0, '')"
    )
    platform.look(**{"live_recall[2]": 0.5, "expected_recall[2]": 0.9})
    decide(platform.incidents, 1, "roll back")
    platform.look()
    assert platform.log()[-1] == ("rollback", "2", "incident 1")


def test_with_automatic_recovery_off_it_only_says_what_it_would_have_done(trial):
    trial.restart(automatic=False)
    trial.look(**BAD_TRIAL)
    trial.look(**BAD_TRIAL)
    found = trial.newest()
    assert (found.cause, found.action, found.outcome) == ("bad_model", CALL_A_HUMAN, "human")
    assert "switched off" in found.note and trial.releases.newest().canary == "2"


def test_a_diagnosis_with_invented_evidence_changes_nothing(trial):
    def invents(numbers, alarm, subject):
        return Diagnosis("bad_model", "roll back", [Evidence("trial_agreement", 0.9, "")])

    trial.restart(diagnose=invents, name="someone")
    trial.look(**BAD_TRIAL)
    assert trial.newest().decided_by == "someone" and trial.newest().outcome == "human"
    assert trial.releases.newest().canary == "2"


def test_the_cause_comes_from_the_round_that_raised_the_alarm(trial):
    """If it crashes before it has decided, the next round may look different."""
    seen = []

    def crashes(numbers, alarm, subject):
        seen.append(numbers["trial_agreement"])
        if len(seen) == 1:
            raise OSError("crash")
        return diagnose(numbers, alarm, subject)

    trial.restart(diagnose=crashes)
    with pytest.raises(OSError):
        trial.look(**BAD_TRIAL)
    trial.look(trial_agreement=0.8)
    assert seen == [0.05, 0.05] and trial.log()[-1] == ("rollback", "2", "incident 1")


@pytest.mark.parametrize("number", range(1, 4))
def test_it_finishes_its_work_after_a_crash_at_any_point(trial, monkeypatch, number):
    """It dies just after it has decided, just after the rollback, and just after it has noted that."""
    calls, change = [], trial.recovery.incidents.change
    rollback = trial.recovery.releases.rollback

    def dies(what):
        def _call(*args, **kwargs):
            result = what(*args, **kwargs)
            calls.append(what)
            if len(calls) == number:
                raise OSError("crash")
            return result
        return _call

    monkeypatch.setattr(trial.recovery.incidents, "change", dies(change))
    monkeypatch.setattr(trial.recovery.releases, "rollback", dies(rollback))
    with pytest.raises(OSError):
        trial.look(**BAD_TRIAL)
    trial.restart()
    trial.look()
    trial.look()
    assert trial.newest().outcome == "repaired"
    assert [action for action, *_ in trial.log()] == ["start", "canary", "rollback"]


# ---- what it looks at ----------------------------------------------------------------------------


def test_old_rounds_are_not_acted_upon(trial, query):
    """The platform was stopped for the night. The last numbers may no longer be true."""
    trial.measure(**BAD_TRIAL)
    trial.database._connection.execute("UPDATE measurements SET measured_at = now() - interval '2 minutes'")
    assert not trial.recovery.step()
    assert trial.incidents.all() == []


def test_before_the_platform_has_started_it_waits(database_url):
    recovery = Recovery(database_url)  # creates the tables if nobody has yet
    assert not recovery.step()


def test_two_copies_do_not_get_in_each_others_way(trial):
    other = Recovery(trial.url)
    trial.measure(**BAD_TRIAL)
    trial.recovery.step()
    other.step()
    trial.look()
    other.step()
    assert [action for action, *_ in trial.log()] == ["start", "canary", "rollback"]
    assert len(trial.incidents.all()) == 1 and trial.newest().outcome == "repaired"


# ---- what people see -----------------------------------------------------------------------------


def test_the_dashboard_shows_every_incident(trial):
    registry, overview = CollectorRegistry(), Overview()
    registry.register(overview)
    overview.update(trial.incidents.all())
    assert registry.get_sample_value("chaoslab_open_incidents") == 0
    trial.look(**BAD_TRIAL)
    overview.update(trial.incidents.all())
    assert registry.get_sample_value("chaoslab_open_incidents") == 1
    labels = {"alarm": "trial_looks_bad", "subject": "2", "cause": "bad_model", "action": "roll back",
              "state": "checking whether it helped", "opened": "2020-11-01 02:00"}
    assert registry.get_sample_value("chaoslab_incident", labels) == 1


def test_it_shows_as_down_when_it_hangs(monkeypatch):
    overview = Overview()
    overview.update([])
    overview.collect()
    monkeypatch.setattr("chaoslab.recovery.recover.time.monotonic", lambda: overview._looked + 61)
    with pytest.raises(RuntimeError):
        overview.collect()


def test_an_incident_can_be_read_in_one_line(trial):
    trial.look(**BAD_TRIAL)
    trial.look()
    line = describe(trial.newest())
    for part in ("1", "2020-11-01 02:00", "trial_looks_bad 2", "bad_model", "roll back", "repaired after 2 h"):
        assert part in line
