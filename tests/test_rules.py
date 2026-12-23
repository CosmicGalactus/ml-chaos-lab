"""The rules that find a cause, and the policy that says what may be done about it. Both are plain functions."""

import pytest

from chaoslab.recovery.policy import AUTOMATIC, CALL_A_HUMAN, objection
from chaoslab.recovery.rules import Diagnosis, Evidence, diagnose, judge

HEALTHY = {
    "champion": "1", "canary": "2",
    "processed_recently[a model]": 1_200, "processed_recently[simple rules]": 0, "processed_recently[nobody]": 0,
    "trial_failures": 0, "trial_gated": 0, "trial_agreement": 0.8,
    "trial_alerts[both]": 80, "trial_alerts[champion]": 10, "trial_alerts[canary]": 10,
    "drift_psi[amount, 1d]": 0.01, "drift_psi[category, 1d]": 0.01,
    "drift_psi[distance_from_home_km, 1d]": 0.01, "drift_psi[amount_vs_card_avg, 1d]": 0.01,
    "live_recall[1]": 0.95, "expected_recall[1]": 0.97,
}
BROKEN, TRIAL, INPUTS, MISSED = (
    ("purchases_broken", ""), ("trial_looks_bad", "2"), ("inputs_moved", ""), ("frauds_missed", "1"),
)


def with_numbers(**changes):
    return {**HEALTHY, **changes}


def test_a_healthy_round_raises_nothing():
    assert judge(HEALTHY) == {BROKEN: [], TRIAL: [], INPUTS: [], MISSED: []}


def test_nothing_known_is_not_the_same_as_healthy():
    assert judge({"champion": "1", "canary": "2"}) == {}
    assert judge({"champion": "1", "canary": None}) == {}


@pytest.mark.parametrize("scored, by_rules, nobody, raised", [
    (1_200, 0, 9, False),     # too few to be sure
    (1_200, 0, 20, False),    # 1.6%
    (1_200, 0, 30, True),     # 2.4%
    (1_200, 30, 0, True),     # still broken, though the simple rules answer them
    (0, 0, 40, True),         # all of them
    (30, 0, 10, True),        # a small shop
])
def test_broken_purchases(scored, by_rules, nobody, raised):
    numbers = with_numbers(**{
        "processed_recently[a model]": scored, "processed_recently[simple rules]": by_rules,
        "processed_recently[nobody]": nobody,
    })
    assert bool(judge(numbers)[BROKEN]) == raised


def test_without_any_purchase_nobody_knows_whether_they_are_broken():
    numbers = with_numbers(**{"processed_recently[a model]": 0})
    assert BROKEN not in judge(numbers)


@pytest.mark.parametrize("flagged, agreement, raised", [
    (30, 0.31, False), (30, 0.29, True),    # a healthy version can disagree a lot at first
    (59, 0.31, False), (60, 0.54, True), (60, 0.56, False),
])
def test_agreement_is_judged_more_strictly_with_more_alerts(flagged, agreement, raised):
    numbers = with_numbers(**{
        "trial_agreement": agreement, "trial_alerts[both]": flagged, "trial_alerts[champion]": 0,
        "trial_alerts[canary]": 0,
    })
    assert bool(judge(numbers)[TRIAL]) == raised


def test_a_version_that_fails_to_score_is_bad_at_once():
    numbers = {name: value for name, value in HEALTHY.items() if name != "trial_agreement"}
    assert TRIAL not in judge(numbers)  # too few alerts to compare
    assert [e.name for e in judge({**numbers, "trial_failures": 1})[TRIAL]] == ["trial_failures"]


def test_when_labels_arrive_they_can_show_a_bad_version_too():
    worse = with_numbers(**{"trial_pr_auc[champion, 1]": 0.90, "trial_pr_auc[canary, 2]": 0.84})
    assert [e.name for e in judge(worse)[TRIAL]] == ["trial_pr_auc[canary, 2]"]
    assert judge({**worse, "trial_pr_auc[canary, 2]": 0.86})[TRIAL] == []


def test_a_version_that_won_against_the_champion_on_labels_may_disagree_with_it():
    """After drift, the champion is the one that is wrong."""
    numbers = with_numbers(trial_agreement=0.1, trial_gated=1)
    assert judge(numbers)[TRIAL] == []
    assert judge({**numbers, "trial_failures": 3})[TRIAL]


def test_without_a_trial_there_is_nothing_to_judge():
    assert not any(alarm == "trial_looks_bad" for alarm, _ in judge({**HEALTHY, "canary": None}))


@pytest.mark.parametrize("name", ["amount", "category", "distance_from_home_km", "amount_vs_card_avg"])
def test_each_of_the_four_steady_inputs_can_raise_the_alarm(name):
    moved = with_numbers(**{f"drift_psi[{name}, 1d]": 0.061})
    assert [e.name for e in judge(moved)[INPUTS]] == [f"drift_psi[{name}, 1d]"]
    missing = {key: value for key, value in HEALTHY.items() if key != f"drift_psi[{name}, 1d]"}
    assert INPUTS not in judge(missing)


def test_inputs_that_move_on_their_own_raise_nothing():
    """How often cards are used rises before Christmas, and age and scores wander."""
    numbers = with_numbers(**{"drift_psi[count_24h, 7d]": 0.65, "drift_psi[age, 1d]": 0.09,
                              "drift_psi[score, 1d, 1]": 0.09, "purchases_last_day[1]": 90_000})
    assert not any(judge(numbers).values())


def test_missed_frauds():
    assert judge(with_numbers(**{"live_recall[1]": 0.88}))[MISSED] == []
    assert [e.name for e in judge(with_numbers(**{"live_recall[1]": 0.86}))[MISSED]] == ["live_recall[1]"]


# ---- the diagnosis -----------------------------------------------------------------------------


@pytest.mark.parametrize("alarm, change, cause, action", [
    (BROKEN, {"processed_recently[nobody]": 300}, "broken_schema", "use simple rules"),
    (TRIAL, {"trial_agreement": 0.05}, "bad_model", "roll back"),
    (TRIAL, {"trial_agreement": 0.05, "trial_input_gap[amount]": 0.5, "trial_input_gap[age]": 0.01}, "feature_skew", "roll back"),
    (TRIAL, {"trial_input_gap[hour]": 0.041}, "feature_skew", "roll back"),  # agreement may still be fine
    (INPUTS, {"drift_psi[amount, 1d]": 0.4}, "data_drift", "retrain"),
    (MISSED, {"live_recall[1]": 0.5}, "unknown", CALL_A_HUMAN),
])
def test_each_alarm_leads_to_a_cause_and_an_action(alarm, change, cause, action):
    numbers = with_numbers(**change)
    found = diagnose(numbers, *alarm)
    assert (found.cause, found.action) == (cause, action)
    assert found.evidence == judge(numbers)[alarm]
    assert objection(found, numbers, alarm[1]) is None


def test_an_input_that_is_strange_to_both_versions_is_no_mistake_of_the_new_one():
    drift = {"drift_psi[amount, 1d]": 0.5, "trial_input_gap[amount]": 0.005}
    assert judge(with_numbers(**drift))[TRIAL] == []
    assert judge(with_numbers(**{"trial_input_gap[amount]": 0.5, "trial_gated": 1}))[TRIAL] == []  # it knows newer days


# ---- the policy ----------------------------------------------------------------------------------

GOOD = Diagnosis("bad_model", "roll back", [Evidence("trial_agreement", 0.05, "at least 0.55")])
NUMBERS = {"trial_agreement": 0.05, "champion": "1", "canary": "2"}


def test_a_known_remedy_with_real_evidence_passes():
    assert objection(GOOD, NUMBERS, "2") is None


@pytest.mark.parametrize("subject", ["", "1", "3"])
def test_only_a_version_on_trial_may_be_rolled_back_without_asking(subject):
    """A wrong diagnosis must never remove the champion."""
    assert "not on trial" in objection(GOOD, NUMBERS, subject)


@pytest.mark.parametrize("wrong, says", [
    ({"action": "drop the database"}, "no remedy"),
    ({"action": "retrain"}, "no remedy"),    # a real action, but not for this cause
    ({"cause": "unknown"}, "no remedy"),
    ({"cause": "sabotage"}, "no remedy"),
    ({"evidence": []}, "no evidence"),
    ({"evidence": [Evidence("trial_agreement", 0.04, "")]}, "trial_agreement"),    # another value
    ({"evidence": [Evidence("made_up", 1, "")]}, "made_up"),
    ({"evidence": [*GOOD.evidence, Evidence("made_up", 1, "")]}, "made_up"),
])
def test_everything_else_needs_a_human(wrong, says):
    assert says in objection(GOOD._replace(**wrong), NUMBERS, "2")


def test_automatic_recovery_can_be_switched_off():
    assert "switched off" in objection(GOOD, NUMBERS, "2", automatic=False)


def test_a_human_can_always_be_called():
    call = Diagnosis("unknown", CALL_A_HUMAN, [])
    assert objection(call, {}, "") is None and objection(call, {}, "", automatic=False) is None


def test_the_causes_have_the_names_of_the_faults():
    """Otherwise the results could not compare what was found with what was injected."""
    from typing import get_args

    from chaoslab.chaos.faults import Fault

    assert set(AUTOMATIC) == set(get_args(Fault.model_fields["type"].annotation))
