"""The control room: the words, the numbers behind the graphs, and the page itself."""

import re

import psycopg
import pytest
from conftest import NORMAL
from fastapi.testclient import TestClient
from test_recovery import BAD_TRIAL, BROKEN, DRIFT

from chaoslab.control_room import story
from chaoslab.recovery.incidents import decide
from chaoslab.recovery.policy import AUTOMATIC, CALL_A_HUMAN
from chaoslab.recovery.rules import MEANING, judge
from chaoslab.serving.app import PAGE, create_app
from chaoslab.serving.releases import connect
from chaoslab.serving.tables import SCHEMA


def tell(platform) -> dict:
    with connect(platform.url, "5s") as connection:
        return story.tell(connection)


def steps_with_a_time(incident: dict) -> list[str]:
    return [step["name"] for step in incident["steps"] if step["at"]]


# ---- the words -----------------------------------------------------------------------------------


def test_there_are_words_for_everything_that_can_happen():
    outcomes = re.search(r"outcome\s+text CHECK \(outcome IN\s+\(([^)]+)\)", SCHEMA)[1]
    assert set(story.RESULTS) == set(re.findall(r"'([^']+)'", outcomes))
    assert set(story.ALARMS) == set(MEANING)
    assert set(story.CAUSES) == {*AUTOMATIC, "corrupted_labels", "unknown"}
    assert {*story.ACTIONS, "retrain"} == {*AUTOMATIC.values(), CALL_A_HUMAN}
    assert set(story.RELEASES) == {"start", "canary", "promote", "rollback"}


def test_it_waits_for_the_first_numbers(platform):
    told = tell(platform)
    assert (told["state"], told["headline"]) == ("unknown", "Waiting for the first purchases")
    assert told["times"] == [] and told["clock"] is None


def test_a_healthy_platform_is_well(platform):
    platform.look(**{"purchases_last_day[1]": 3000.0, "alerts_last_day[1]": 1.0})
    told = tell(platform)
    assert (told["state"], told["headline"], told["incidents"]) == ("well", "All is well", [])
    assert told["text"] == ("Version 1 answers every purchase. In the last day there were 3,000 purchases and 1 alert."
                            " Nothing has gone wrong so far.")


def test_the_way_of_a_bad_model(trial):
    trial.look(**BAD_TRIAL)
    told = tell(trial)
    assert (told["state"], told["headline"]) == ("wrong", "The new version 2 looks bad")
    assert steps_with_a_time(told["incidents"][0]) == ["Noticed", "Cause", "Remedy"]
    assert told["incidents"][0]["evidence"] == [
        {"name": "Share of the alerts that both versions raise", "value": "0.050", "limit": "at least 0.55"}
    ]

    trial.look()
    told = tell(trial)
    assert (told["state"], told["headline"]) == ("watched", "Repaired after 2 h")
    assert "Version 2 is taken back." in told["text"]

    trial.look_for(days=1)
    told = tell(trial)
    assert (told["state"], told["text"]) == (
        "well", "Version 1 answers every purchase. In the last day there were no purchases. 1 incident so far, and it is over."
    )
    assert steps_with_a_time(told["incidents"][0]) == ["Noticed", "Cause", "Remedy", "Did it help?", "Over"]


def test_drift_says_how_far_the_new_model_is(platform):
    platform.look(**DRIFT)
    assert "Now: waiting for labels." in tell(platform)["text"]
    platform.incidents.change(1, retraining={"state": "waiting for labels", "frauds": 12, "needed": 80})
    assert "Now: waiting for labels, 12 of 80 frauds so far." in tell(platform)["text"]
    platform.incidents.change(1, retraining={"state": "refused", "passed": False, "reason": "better by 0.008 and not by 0.02"})
    assert "it is not used: better by 0.008 and not by 0.02." in tell(platform)["text"]
    platform.incidents.change(1, acted_at=platform.now, retraining={"state": "released", "version": "3"})
    assert "Version 3 has learned from the newest purchases and has taken over." in tell(platform)["text"]


def test_a_human_gets_the_commands_and_the_fitting_one_first(platform):
    platform.restart(automatic=False)
    platform.look(**BROKEN)
    told = tell(platform)
    assert (told["state"], told["headline"]) == ("human", "This needs a human")
    assert told["incidents"][0]["commands"] == [  # nothing is on trial, so nothing can be rolled back
        'python -m chaoslab.recovery.incidents decide 1 "use simple rules"',
        'python -m chaoslab.recovery.incidents decide 1 "retrain"',
    ]


def test_what_needs_a_human_comes_first(trial):
    trial.look(**BAD_TRIAL)
    trial.look(**DRIFT)
    trial.incidents.change(2, outcome="human", acted_at=trial.now, note="no new model after 18 days")
    told = tell(trial)
    assert told["about"] == 2 and told["text"].endswith("No new model after 18 days.")


def test_missed_frauds_say_that_nobody_knows_why(platform):
    platform.look(**{"live_recall[1]": 0.5})
    assert tell(platform)["text"] == "Too many frauds are missed. The cause is not known."


def test_old_numbers_are_not_good_news(platform):
    platform.look()
    with psycopg.connect(platform.url) as connection:
        connection.execute("UPDATE measurements SET measured_at = now() - interval '2 minutes'")
    told = tell(platform)
    assert (told["state"], told["headline"]) == ("unknown", "No new purchases")


def test_the_clock_knows_how_fast_simulated_time_passes(platform):
    for _ in range(3):
        platform.look(hours=2)
    with psycopg.connect(platform.url) as connection:  # one round every five seconds
        connection.execute("UPDATE measurements SET measured_at = now() - (3 - id) * interval '5 seconds'")
    assert tell(platform)["clock"]["speed"] == pytest.approx(1440, rel=0.01)


def test_the_answer_of_an_ai_stands_next_to_that_of_the_rules(platform):
    platform.look(**DRIFT)
    with psycopg.connect(platform.url) as connection:
        connection.execute(
            "INSERT INTO investigations (incident_id, investigator, answer, problem, steps, tokens, dollars, seconds)"
            """ VALUES (1, 'some-ai', '{"summary": "<b>Hm</b>", "cause": "bad_model", "action": "roll back", "confidence": 0.8}',"""
            " '', '[{}, {}]', '{}', 0.05, 41)"
        )
    [incident] = tell(platform)["incidents"]
    assert incident["ai"] == {
        "name": "some-ai", "looks": 2, "seconds": 41, "dollars": 0.05, "text": "<b>Hm</b>",
        "says": "bad model, roll back (80% sure)", "rules_say": "data drift, retrain",
    }


@pytest.mark.parametrize(("name", "words"), [
    ("processed_recently[nobody]", "Purchases of the last 12 hours, answered by nobody"),
    ("trial_pr_auc[canary, 3]", "PR-AUC of version 3 on the same purchases"),
    ("get_drift_report:1 drift_psi[distance_from_home_km, 1d]", "Change in distance from home km (PSI)"),
    ("compare_models:2 trial_agreement", "Share of the alerts that both versions raise"),
    ("trial_pr_auc", "trial_pr_auc"),  # one that needs more than its name
    ("compare_models:1 trial_pr_auc[champion]", "compare_models:1 trial_pr_auc[champion]"),
    ("search_logs:1 something else", "search_logs:1 something else"),  # an AI may write anything
])
def test_numbers_have_names_for_people(name, words):
    assert story._in_words(name) == words


def test_an_answer_that_never_came_is_said_plainly(platform):
    platform.look(**DRIFT)
    with psycopg.connect(platform.url) as connection:
        connection.execute(
            "INSERT INTO investigations (incident_id, investigator, answer, problem, steps, tokens, dollars, seconds)"
            " VALUES (1, 'some-ai', NULL, 'no answer within 120 seconds', '[]', '{}', 0, 120)"
        )
    found = tell(platform)["incidents"][0]["ai"]
    assert (found["text"], found["says"]) == ("No answer: no answer within 120 seconds.", None)


def test_an_incident_that_is_over_is_not_told_as_if_it_went_on(platform):
    platform.restart(ask_ai=True)  # and nobody answers
    platform.look(**DRIFT)
    platform.look_for(days=1.5)
    [incident] = tell(platform)["incidents"]
    assert incident["state"] == "over" and incident["steps"][1]["text"] == "It was over before the cause was found."


def test_a_training_that_was_given_up_is_not_told_as_if_it_went_on(platform):
    platform.look(**DRIFT)
    platform.incidents.change(1, outcome="human", acted_at=platform.now, note="no new model after 18 days",
                              retraining={"state": "waiting for labels", "frauds": 40, "needed": 80})
    remedy = tell(platform)["incidents"][0]["steps"][2]["text"]
    assert "Now:" not in remedy and "none in time" in remedy


def test_the_numbers_are_not_those_of_the_human_who_decided(platform):
    platform.look(**DRIFT)
    assert tell(platform)["incidents"][0]["decided_by"] == "simple rules"
    decide(platform.incidents, 1, "use simple rules")
    assert tell(platform)["incidents"][0]["decided_by"] is None


def test_the_commands_name_the_data_that_the_platform_runs_on(platform):
    assert tell(platform)["config"] == "configs/unit.yaml"


# ---- the graphs ----------------------------------------------------------------------------------


@pytest.mark.parametrize(("sign", "numbers"), [
    ("Broken purchases", BROKEN),
    ("Change in the purchases", DRIFT),
    (story.ON_TRIAL, {**BAD_TRIAL, "canary": "2"}),
    (story.LEARNED, {"trial_input_gap[age]": 0.001, "trial_input_gap[amount]": 0.021, "canary": "2"}),
])
def test_a_line_leaves_the_allowed_area_when_the_rules_raise_an_alarm(sign, numbers):
    [line] = [line for line in story.SIGNS if line.name == sign]
    for more, alarm in (({}, False), (numbers, True)):
        now = {"champion": "1", **NORMAL, "trial_input_gap[amount]": 0.019, **more}
        value, limit = line.look(now)
        assert (value < limit if line.good == "high" else value > limit) == alarm
        assert any(judge(now).values()) == alarm


def test_every_line_has_a_point_for_every_round(trial):
    trial.look()
    trial.look(without=["drift_psi[amount, 1d]"])
    told = tell(trial)
    assert all(len(sign["values"]) == len(sign["limits"]) == len(told["times"]) == 2 for sign in told["signs"])
    [moved] = [sign for sign in told["signs"] if sign["name"] == "Change in the purchases"]
    assert moved["values"][0] is not None and moved["values"][1] is None  # a gap, and not a zero


def test_without_a_trial_there_is_no_line_for_it(platform):
    platform.look(without=["trial_agreement"])
    assert not {story.ON_TRIAL, story.LEARNED} & {sign["name"] for sign in tell(platform)["signs"]}


# ---- the page ------------------------------------------------------------------------------------


@pytest.fixture
def browser(platform):
    platform.look()
    return TestClient(create_app(database_url=platform.url), base_url="http://localhost:8000")


def test_the_page_and_its_files_are_there(browser):
    assert "<title>ML Chaos Lab</title>" in browser.get("/").text
    for name in re.findall(r'(?:src|href)="([\w.-]+\.\w+)"', (PAGE / "index.html").read_text()):
        assert browser.get(f"/{name}").status_code == 200, name
    assert browser.get("/status").json()["headline"] == "All is well"
    assert browser.get("/../app.py").status_code == 404


def test_nothing_on_the_page_can_change_the_platform(browser):
    for method in ("post", "put", "patch", "delete"):
        assert getattr(browser, method)("/status").status_code == 405


def test_the_page_runs_only_its_own_code(browser):
    rules = browser.get("/").headers["content-security-policy"]
    assert "default-src 'self'" in rules and "frame-ancestors 'none'" in rules and "unsafe" not in rules
    code = {path.name: path.read_text() for path in PAGE.iterdir()}
    # Texts of an AI and of other people end up on this page, so none of them may ever count as HTML.
    assert not re.search(r"innerHTML|outerHTML|insertAdjacentHTML|document\.write|eval\(", code["page.js"])
    # The rules would silently block these.
    assert not re.search(r"<style|<script>|\sstyle=|\son\w+=", code["index.html"])
    links = set(re.findall(r"https?://[^\s\"'<>)]+", "".join(code.values())))
    assert links == {"http://localhost:3000", "http://www.w3.org/2000/svg"}  # the second one is only a name


def test_without_postgresql_the_page_still_opens():
    lost = TestClient(create_app(database_url="postgresql://127.0.0.1:1/none"), base_url="http://localhost:8000")
    assert lost.get("/").status_code == 200
    assert lost.get("/status").status_code == 503


def test_it_only_reads(platform):
    platform.look()
    with connect(platform.url, "5s") as connection:
        story.tell(connection)
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
            connection.execute("DELETE FROM incidents")
