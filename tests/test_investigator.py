"""The investigator with a model that says what each test wants. Nothing here is sent anywhere."""

import json
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from types import SimpleNamespace

import psycopg
import pytest
from conftest import MODEL, as_version
from test_recovery import BAD_TRIAL, BROKEN, DRIFT
from test_rules import HEALTHY
from test_tools import case

from chaoslab.investigator import investigate as module
from chaoslab.investigator.answer import WAITS_FOR, Answer, Step, check
from chaoslab.investigator.investigate import (
    MAX_TURNS,
    Investigation,
    describe,
    investigate,
    save,
    waiting,
)
from chaoslab.investigator.purse import LEDGER, NoMoneyError, Purse
from chaoslab.investigator.standin import StandIn

MODEL_NAME = "claude-opus-5-6"
USAGE = SimpleNamespace(input_tokens=1_000, output_tokens=100, cache_creation_input_tokens=400, cache_read_input_tokens=2_000)
GOOD = {
    "summary": "The amounts have moved.", "cause": "data_drift", "action": "retrain", "confidence": 0.9, "against": [],
    "evidence": [{"source": "get_drift_report:1", "name": "drift_psi[amount, 1d]", "value": 0.4}],
}


def look(tool="get_drift_report", number=1, /, **arguments):
    return SimpleNamespace(type="tool_use", id=f"id{number}", name=tool, input=arguments)


def says(answer, stop_reason="end_turn"):
    text = answer if isinstance(answer, str) else json.dumps(answer)
    return SimpleNamespace(stop_reason=stop_reason, content=[SimpleNamespace(type="text", text=text)], usage=USAGE)


def looks(*blocks, stop_reason="tool_use"):
    return SimpleNamespace(stop_reason=stop_reason, content=list(blocks), usage=USAGE)


class Script:
    """A model that gives these answers one after the other, and remembers what it was sent."""

    def __init__(self, *answers):
        self.answers, self.requests, self.messages = list(answers), [], self

    def create(self, **request):
        self.requests.append(request)
        answer = self.answers.pop(0)
        if isinstance(answer, BaseException):
            raise answer
        return answer


# ---- the loop --------------------------------------------------------------------------------------


def test_it_looks_and_then_answers():
    model = Script(looks(look(), look("compare_models", 2)), says(GOOD))
    found = investigate(case(), model, MODEL_NAME)
    assert found.answer.cause == "data_drift" and found.problem == ""
    assert [step.source for step in found.steps] == ["get_drift_report:1", "compare_models:2"]
    assert found.tokens == {"input": 2_800, "cached": 4_000, "output": 200}
    first, second = model.requests
    assert "inputs_moved" in first["messages"][0]["content"] and "2020-11-10" in first["messages"][0]["content"]
    assert second["messages"][:1] == first["messages"]  # only ever added to
    results = second["messages"][-1]["content"]
    assert [r["tool_use_id"] for r in results] == ["id1", "id2"]
    assert json.loads(results[0]["content"])["source"] == "get_drift_report:1"
    assert "tool_choice" not in first and "thinking" not in first and "temperature" not in first  # all refused by this model


def test_a_wrong_call_goes_back_to_the_model():
    model = Script(looks(look("read_secrets")), looks(look("get_metrics", 2, name="drift_psi", hours=-5)), looks(look()), says(GOOD))
    found = investigate(case(), model, MODEL_NAME)
    assert [bool(step.error) for step in found.steps] == [True, True, False]
    assert model.requests[1]["messages"][-1]["content"][0]["is_error"]


@pytest.mark.parametrize("answer, problem", [
    (says("not json"), "could not be read"), (says({**GOOD, "action": "drop everything"}), "could not be read"),
    (says(""), "could not be read"), (says(GOOD, "max_tokens"), "max_tokens"), (looks(stop_reason="refusal"), "refusal"),
    (looks(look(), stop_reason="schema_enforcement_failed"), "schema_enforcement_failed"),
    (ConnectionError("no network"), "ConnectionError"),
])
def test_without_a_usable_answer_it_says_why(answer, problem):
    found = investigate(case(), Script(answer), MODEL_NAME)
    assert found.answer is None and problem in found.problem and found.steps == []


def test_it_does_not_go_on_for_ever():
    found = investigate(case(), Script(*[looks(look()) for _ in range(50)]), MODEL_NAME)
    assert found.answer is None and f"after {MAX_TURNS} requests" in found.problem
    found = investigate(case(), Script(says(GOOD)), MODEL_NAME, within=0)
    assert found.answer is None and "seconds" in found.problem


def test_the_model_is_never_told_what_the_rules_or_the_injector_know():
    model = Script(*[looks(look(name, 1, **arguments)) for name, arguments in (
        ("get_recent_changes", {"days": 100}), ("search_logs", {"query": "", "hours": 240}))], says(GOOD))
    investigate(case(), model, MODEL_NAME)
    sent = json.dumps(model.requests, default=str)
    assert "inject" not in sent and "seed" not in sent and "test_pr_auc" not in sent


# ---- the money --------------------------------------------------------------------------------------


@pytest.fixture
def purse(tmp_path):
    return Purse(MODEL_NAME, 1.0, tmp_path / "costs.jsonl")


def test_every_request_is_counted_for_ever(purse):
    found = investigate(case(), Script(looks(look()), says(GOOD)), MODEL_NAME, purse)
    one = (1_000 * 4 + 400 * 5 + 2_000 * 0.2 + 100 * 20) / 1e6
    assert found.dollars == pytest.approx(2 * one)
    assert Purse(MODEL_NAME, 1.0, purse.ledger).spent() == pytest.approx(2 * one)


def test_nothing_is_sent_that_could_cost_more_than_is_left(tmp_path):
    purse, model = Purse(MODEL_NAME, 0.05, tmp_path / "costs.jsonl"), Script(says(GOOD))
    found = investigate(case(), model, MODEL_NAME, purse)
    assert found.answer is None and "AI_LIMIT_DOLLARS" in found.problem
    assert model.requests == [] and purse.spent() == 0
    with pytest.raises(NoMoneyError):
        purse.reserve(1_000, 6_000)


@pytest.mark.parametrize("error", [TimeoutError(), ConnectionError(), KeyboardInterrupt()])
def test_a_request_without_an_answer_counts_with_the_most_it_could_cost(purse, error):
    """It may be on the bill all the same, also if someone stops the program in the middle."""
    try:
        investigate(case(), Script(error), MODEL_NAME, purse)
    except KeyboardInterrupt:
        pass
    assert purse.spent() > 0.12


class Refused(Exception):
    def __init__(self, status_code):
        self.status_code = status_code


def test_a_refused_request_costs_nothing_and_a_busy_server_is_asked_again(purse, monkeypatch):
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    found = investigate(case(), Script(Refused(401)), MODEL_NAME, purse)
    assert found.answer is None and purse.spent() == 0
    found = investigate(case(), Script(Refused(529), looks(look()), says(GOOD)), MODEL_NAME, purse)
    assert found.answer and purse.spent() == pytest.approx(found.dollars) and found.dollars < 0.02


def test_several_programs_together_keep_the_limit(tmp_path):
    class Slow(Purse):  # so that they would surely get in each other's way
        def spent(self):
            spent = super().spent()
            time.sleep(0.02)
            return spent

    purses = [Slow(MODEL_NAME, 0.30, tmp_path / "costs.jsonl") for _ in range(8)]

    def try_it(purse):
        try:
            purse.reserve(1_000, 6_000)
        except NoMoneyError:
            pass

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(try_it, purses))
    assert 0.2 < purses[0].spent() <= 0.30


@pytest.mark.parametrize("limit", [float("nan"), float("inf")])
def test_a_limit_must_be_a_real_number(tmp_path, limit):
    with pytest.raises(ValueError, match="limit"):
        Purse(MODEL_NAME, limit, tmp_path / "x")


def test_with_a_damaged_ledger_nothing_is_sent(purse):
    purse.ledger.write_text('{"dollars": 0.1}\n{"doll')
    model = Script(says(GOOD))
    assert "cannot be read" in investigate(case(), model, MODEL_NAME, purse).problem and model.requests == []


def test_the_ledger_is_the_same_from_every_folder():
    assert LEDGER.is_absolute() and LEDGER.parent.name == "experiments"


def test_an_unknown_price_is_no_price(tmp_path):
    with pytest.raises(ValueError, match="price"):
        Purse("some-new-model", 1.0, tmp_path / "x")


def test_without_a_limit_nothing_is_ever_sent(database_url):
    env = {"PATH": "/usr/bin:/bin", "DATABASE_URL": database_url, "ANTHROPIC_API_KEY": "x"}
    done = subprocess.run([sys.executable, "-m", module.__name__], env=env, capture_output=True, text=True, check=False)
    assert done.returncode == 1 and "nothing was sent" in done.stderr


# ---- the real library, with a server of our own ---------------------------------------------------------


def test_the_real_library_understands_these_requests():
    anthropic, httpx2 = pytest.importorskip("anthropic"), pytest.importorskip("httpx2")
    received = []
    usage = {"input_tokens": 10, "output_tokens": 5}
    replies = [
        {"stop_reason": "tool_use", "content": [
            {"type": "thinking", "thinking": "", "signature": "abc"},
            {"type": "tool_use", "id": "id1", "name": "get_drift_report", "input": {}}]},
        {"stop_reason": "end_turn", "content": [{"type": "text", "text": json.dumps(GOOD)}]},
    ]

    def answer(request):
        received.append(json.loads(request.content))
        body = {"id": "m", "type": "message", "role": "assistant", "model": MODEL_NAME, "usage": usage, **replies.pop(0)}
        return httpx2.Response(200, json=body)

    client = anthropic.Anthropic(
        api_key="test", http_client=anthropic.DefaultHttpxClient(transport=httpx2.MockTransport(answer))
    )
    found = investigate(case(), client, MODEL_NAME)
    assert found.answer.cause == "data_drift" and found.tokens["input"] == 20
    first, second = received
    assert first["model"] == MODEL_NAME and first["output_config"]["effort"] == "medium"
    thoughts, _ = second["messages"][1]["content"]
    assert (thoughts["type"], thoughts["signature"]) == ("thinking", "abc")  # must come back unchanged


@pytest.fixture
def server(monkeypatch, tmp_path):
    """Plays the maker of the model. It knows nobody at first, and never answers a real question."""
    class Server(BaseHTTPRequestHandler):
        asked, knows_you = [], False

        def do_GET(self):
            body = json.dumps({"id": MODEL_NAME, "type": "model"} if Server.knows_you else {"error": {}}).encode()
            self.send_response(200 if Server.knows_you else 401)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            Server.asked.append(self.path)
            over.wait(10)

        def log_message(self, *_):
            pass

    pytest.importorskip("anthropic")
    over, http = threading.Event(), ThreadingHTTPServer(("127.0.0.1", 0), Server)
    http.daemon_threads = True
    threading.Thread(target=http.serve_forever, daemon=True).start()
    monkeypatch.setenv("ANTHROPIC_BASE_URL", f"http://127.0.0.1:{http.server_port}")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "made-up")
    monkeypatch.setattr(module.settings, "AI_LIMIT_DOLLARS", 5.0)
    monkeypatch.setattr(module, "Purse", lambda model, limit: Purse(model, limit, tmp_path / "costs.jsonl"))
    yield Server
    over.set()
    http.shutdown()


def test_without_a_valid_login_nothing_is_asked_and_nothing_counts_as_spent(server, tmp_path):
    """Otherwise every open incident would count as investigated, and nobody would ever look at it again."""
    with pytest.raises(SystemExit, match="nothing was spent"):
        module.open_client(stand_in=False)
    assert server.asked == [] and not (tmp_path / "costs.jsonl").exists()


def test_a_request_is_sent_once_and_ends_in_time(server):
    """The library would try again by itself, and nobody would have reserved the money for that."""
    server.knows_you = True
    client, model, purse = module.open_client(stand_in=False)
    began = time.monotonic()
    found = investigate(case(), client, model, purse, within=0.5)
    assert found.answer is None and time.monotonic() - began < 5
    assert len(server.asked) == 1 and purse.spent() == found.dollars > 0.12


def test_the_worst_case_counts_two_characters_as_a_token(purse):
    assert purse.reserve(100_000, 0) == pytest.approx(50_000 / 1e6 * 4.0 * 1.25)


# ---- the check of an answer -----------------------------------------------------------------------------

NUMBERS = {**HEALTHY, "drift_psi[amount, 1d]": 0.4}
STEPS = [Step("get_drift_report:1", {}, {"now": {"drift_psi[amount, 1d]": 0.4}, "a day ago": {"drift_psi[amount, 1d]": 0.01}})]


def verdict(**changes):
    return check(Answer(**{**GOOD, **changes}), STEPS, NUMBERS, "")


def evidence(**changes):
    return [{**GOOD["evidence"][0], **changes}]


def test_a_good_answer_passes():
    assert verdict() is None


@pytest.mark.parametrize("changes, says", [
    ({"confidence": 0.69}, "69% sure"), ({"confidence": 90}, "no confidence"), ({"evidence": []}, "no evidence"),
    ({"evidence": evidence(value=0.41)}, "evidence is wrong"), ({"evidence": evidence(source="get_drift_report:2")}, "wrong"),
    ({"evidence": evidence(name="made_up")}, "wrong"), ({"against": evidence()}, "speak against"),
    ({"action": "roll back"}, "no remedy"), ({"cause": "bad_model", "action": "roll back"}, "not on trial"),
    ({"cause": "broken_schema", "action": "use simple rules"}, "too few purchases are broken"),
])
def test_everything_else_goes_to_a_human(changes, says):
    assert says in verdict(**changes)


@pytest.mark.parametrize("value", ["1e999", "NaN"])
def test_a_number_must_be_a_number(value):
    text = json.dumps(GOOD).replace("0.4", value)
    assert investigate(case(), Script(says(text)), MODEL_NAME).problem == "the answer could not be read"


def test_a_bad_version_does_not_stay_on_trial_because_something_else_is_wrong_too():
    numbers = {**NUMBERS, "trial_agreement": 0.05}
    assert "still be on trial" in check(Answer(**GOOD), STEPS, numbers, "2")


def test_a_human_may_be_called_with_any_confidence():
    assert verdict(cause="unknown", action="call a human", confidence=0.1, evidence=[]) is None


# ---- together with recovery ---------------------------------------------------------------------------------


def answered(platform, client=None, name="stand-in"):
    for incident in waiting(platform.url, name):
        save(platform.url, incident, name, investigate(module.load(platform.url, incident), client or StandIn(), name))


@pytest.mark.parametrize("numbers, cause, action", [
    (BAD_TRIAL, "bad_model", "roll back"), (BROKEN, "broken_schema", "use simple rules"), (DRIFT, "data_drift", "retrain"),
])
def test_recovery_waits_for_the_answer_and_acts_on_it(platform, numbers, cause, action):
    platform.releases.canary(as_version(MODEL, "2"), 0.1)
    platform.restart(ask_ai=True)
    platform.look(**numbers)
    assert platform.newest().action is None and platform.newest().state == "deciding"
    answered(platform)
    platform.look(**numbers)
    found = platform.newest()
    assert (found.cause, found.action, found.decided_by) == (cause, action, "stand-in")
    assert (platform.log()[-1][0] == "rollback") == (action == "roll back")


def test_it_does_not_wait_for_new_numbers_once_the_answer_is_there(platform):
    """Every real second is 24 simulated minutes."""
    platform.restart(ask_ai=True)
    platform.look(**BROKEN)
    assert not platform.database.emergency()
    answered(platform)
    platform.recovery.step()  # the same round again
    assert platform.database.emergency()
    assert not platform.recovery.step()


def test_by_default_the_rules_decide_and_the_answer_is_only_stored(platform):
    platform.look(**DRIFT)
    answered(platform, Script(says({**GOOD, "cause": "unknown", "action": "call a human"})))
    platform.look(**DRIFT)
    assert (platform.newest().decided_by, platform.newest().action) == ("rules", "retrain")
    assert platform.incidents.investigation(1)["answer"]["cause"] == "unknown"
    assert waiting(platform.url, "stand-in") == [] and waiting(platform.url, "another") == [1]


def test_if_no_answer_comes_a_human_is_called(platform):
    platform.restart(ask_ai=True)
    platform.look(**DRIFT)
    platform.database._connection.execute(
        "UPDATE incidents SET opened_really = now() - %s * interval '1 second'", [WAITS_FOR + 1]
    )
    platform.look(**DRIFT)
    assert platform.newest().outcome == "human" and "not answered within" in platform.newest().note


@pytest.mark.parametrize("answer, note", [
    (ConnectionError(), "did not answer"), (says({**GOOD, "evidence": evidence(value=0.7)}), "evidence is wrong"),
])
def test_an_answer_that_cannot_be_trusted_calls_a_human(platform, answer, note):
    platform.restart(ask_ai=True)
    platform.look(**DRIFT)
    answered(platform, Script(answer))
    platform.look(**DRIFT)
    assert platform.newest().outcome == "human" and note in platform.newest().note and len(platform.log()) == 1


def test_an_answer_that_helps_with_something_else_ends_with_a_human(platform):
    """Both alarms are raised. The simple rules answer, but that does not make the drift go away."""
    platform.restart(ask_ai=True)
    platform.look(**DRIFT, **BROKEN)
    wrong = {**GOOD, "cause": "broken_schema", "action": "use simple rules"}
    save(platform.url, 1, "stand-in", investigate(module.load(platform.url, 1), Script(looks(look()), says(wrong)), "x"))
    platform.look(**DRIFT)
    both = platform.incidents.all()
    drift = next(i for i in both if i.alarm == "inputs_moved")
    if drift.action is None:  # the other incident came first
        save(platform.url, drift.id, "stand-in", investigate(module.load(platform.url, drift.id), Script(looks(look()), says(wrong)), "x"))
        platform.look(**DRIFT)
    platform.look_for(days=1, **DRIFT)
    drift = next(i for i in platform.incidents.all() if i.alarm == "inputs_moved")
    assert drift.action == "use simple rules" and drift.outcome == "human"


def test_a_damaged_answer_calls_a_human_instead_of_stopping_recovery(platform):
    platform.restart(ask_ai=True)
    platform.look(**DRIFT)
    answered(platform)
    platform.database._connection.execute("UPDATE investigations SET answer = '{\"cause\": 5}'")
    platform.look(**DRIFT)
    assert platform.newest().outcome == "human" and "cannot be read" in platform.newest().note


def test_what_cannot_be_stored_is_stored_as_no_answer(platform):
    """Otherwise the same incident would be paid for again and again."""
    platform.look(**DRIFT)
    answered(platform, Script(says({**GOOD, "summary": "a\0b"})))
    assert waiting(platform.url, "stand-in") == []
    assert "cannot be stored" in platform.incidents.investigation(1)["problem"]


def test_only_one_investigator_at_a_time(platform):
    with module.only_one(platform.url), pytest.raises(SystemExit), module.only_one(platform.url):
        pass


def test_an_incident_that_ends_before_the_answer_just_closes(platform):
    platform.restart(ask_ai=True)
    platform.look(**DRIFT)
    platform.look_for(days=1.2)
    assert platform.is_quiet() and platform.newest().outcome == "over by itself"


def test_an_answer_can_be_read_by_people():
    answer = Answer(**GOOD)
    text = describe(3, Investigation(answer, "", STEPS, {}, 0.12, 14))
    for part in ("incident 3", "data_drift", "retrain", "90% sure", "$0.120", "The amounts have moved."):
        assert part in text


def test_when_the_money_is_gone_the_incidents_wait(platform, tmp_path):
    platform.look(**DRIFT)
    model = Script(says(GOOD))
    with pytest.raises(SystemExit, match="AI_LIMIT_DOLLARS"):
        module._work(platform.url, model, "some-ai", Purse(MODEL_NAME, 0.05, tmp_path / "costs.jsonl"), watch=False)
    assert model.requests == [] and waiting(platform.url, "some-ai") == [1]


def test_an_answer_that_was_paid_for_waits_until_postgresql_is_back(platform, monkeypatch):
    platform.look(**DRIFT)
    insert, failures = module._insert, [psycopg.OperationalError("away")] * 4

    def flaky(*args):
        if failures:
            raise failures.pop()
        return insert(*args)

    monkeypatch.setattr(module, "_insert", flaky)
    monkeypatch.setattr(module.time, "sleep", lambda _: None)
    save(platform.url, 1, "some-ai", investigate(case(), Script(looks(look()), says(GOOD)), MODEL_NAME))
    assert platform.incidents.investigation(1)["answer"]["cause"] == "data_drift"


def test_nobody_pays_for_an_incident_that_is_over(platform):
    platform.look(**DRIFT)
    platform.incidents.change(1, closed_at=platform.now)
    assert waiting(platform.url, "some-ai") == []


def test_the_one_that_was_there_first_stays(platform, monkeypatch):
    """It keeps the lock between two looks, so a second one is refused at once."""
    class Enough(Exception):
        pass

    def in_between(_):
        with pytest.raises(SystemExit, match="Another investigator"):
            module._work(platform.url, StandIn(), "second", None, watch=False)
        raise Enough

    monkeypatch.setattr(module.time, "sleep", in_between)
    with pytest.raises(Enough):
        module._work(platform.url, StandIn(), "first", None, watch=True)
