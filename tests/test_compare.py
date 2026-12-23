"""The comparison of the AI with the simple rules, on stored incidents."""

import json

import pytest
from test_investigator import GOOD, MODEL_NAME, Script, look, looks, says
from test_results import entry, incident
from test_tools import case

from chaoslab.investigator.compare import RULES, as_table, collect, judge_one, name_of, read, run
from chaoslab.investigator.standin import StandIn

DRIFT = {"type": "data_drift", "severity": "low", "seed": 1}


def stored(folder, truth=DRIFT, name="one", **more):
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"name": name, "truth": truth, "case": case(**more).model_dump(mode="json")}))


def test_both_judge_the_same_incident(tmp_path):
    stored(tmp_path)
    wrong = {**GOOD, "cause": "unknown", "action": "call a human", "confidence": 0.2}
    [rules, right, unsure] = [
        *run(read(tmp_path), Script(looks(look()), says(GOOD)), MODEL_NAME),
        run(read(tmp_path), Script(looks(look()), says(wrong)), MODEL_NAME)[1],
    ]
    assert (rules["who"], rules["right_cause"], rules["did"]) == (RULES, True, "right")
    assert (right["who"], right["right_cause"], right["did"]) == (MODEL_NAME, True, "right")
    assert (unsure["right_cause"], unsure["did"]) == (False, "human")
    assert right["steps"][0]["source"] == "get_drift_report:1" and "steps" not in rules


@pytest.mark.parametrize("cause, action, problem, did", [
    ("data_drift", "retrain", None, "right"), ("data_drift", "retrain", "unsure", "human"),
    ("broken_schema", "use simple rules", None, "wrong"), (None, None, "no answer", "human"),
    ("unknown", "call a human", None, "human"),
])
def test_what_would_have_been_done_counts(cause, action, problem, did):
    assert judge_one(DRIFT, cause, action, problem)["did"] == did


def test_several_tries_are_counted_one_by_one(tmp_path):
    stored(tmp_path)
    found = run(read(tmp_path), StandIn(), StandIn.NAME, times=3)
    assert [r["who"] for r in found] == [RULES] + [StandIn.NAME] * 3


def test_it_stops_when_the_money_is_gone(tmp_path):
    from chaoslab.investigator.purse import Purse
    for name in ("a", "b", "c"):
        stored(tmp_path, name=name)
    purse = Purse(MODEL_NAME, 0.2, tmp_path / "costs.jsonl")
    kept = []
    found = run(read(tmp_path), Script(looks(look()), says(GOOD), ConnectionError()), MODEL_NAME, purse, keep=kept.append)
    assert [r["who"] for r in found] == [RULES] * 3 + [MODEL_NAME] * 2
    assert kept == found  # each one as it came, because it was paid for
    lines = as_table(found)
    assert "2 of 2" in lines[1] and "1 of 2" in lines[2]  # only what both have judged


def test_the_table_says_who_did_what(tmp_path):
    stored(tmp_path)
    lines = as_table(run(read(tmp_path), StandIn(), StandIn.NAME))
    assert "right cause" in lines[0] and len(lines) == 3
    assert "1 of 1" in lines[1] and lines[2].startswith("stand-in")


def test_only_incidents_with_one_clear_fault_are_collected():
    """The truth comes from the injector. Without it, nobody could say who was right."""
    faults = [{**entry(number="f1"), "start": incident(0).opened_at, "end": incident(96).opened_at}]
    kept = collect(faults, [incident(8), incident(20, number=2), incident(24 * 30, number=3)])
    assert [(number, fault["fault"]["type"]) for number, fault in kept] == [(1, "bad_model")]
    assert name_of(kept[0][1]) == "bad_model_high_1_f1"  # two faults can have the same settings


def test_an_incident_never_gets_the_truth_of_another_fault():
    """Nobody noticed the first fault, and the second one begins soon after it."""
    faults = [
        {**entry(number="f1", kind="data_drift"), "start": incident(0).opened_at, "end": incident(48).opened_at},
        {**entry(number="f2"), "start": incident(72).opened_at, "end": incident(96).opened_at},
    ]
    assert collect(faults, [incident(75)]) == []  # too close to be sure


def test_against_wrong_labels_only_a_human_helps():
    wrong = {"type": "corrupted_labels"}
    assert judge_one(wrong, "unknown", "call a human", None)["did"] == "right"
    assert judge_one(wrong, "data_drift", "retrain", None)["did"] == "wrong"
