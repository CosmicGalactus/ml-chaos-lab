"""The investigator: an AI that finds the cause of an incident by looking at it, step by step.

    AI_LIMIT_DOLLARS=5 python -m chaoslab.investigator.investigate --watch      with a paid model
    python -m chaoslab.investigator.investigate --watch --stand-in              for free, but with no AI

It runs on this computer and not in the platform, so the platform never holds a key. It only gives advice. The
recovery program decides whether to listen, see DIAGNOSIS in deploy/platform.env. By default it does not,
and the answers are only stored, to compare them with the simple rules.
"""

import argparse
import json
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from typing import NamedTuple

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from chaoslab import settings
from chaoslab.investigator.answer import ANSWERS_WITHIN, Answer, Step
from chaoslab.investigator.case import Case, load
from chaoslab.investigator.purse import NoMoneyError, Purse
from chaoslab.investigator.standin import StandIn
from chaoslab.investigator.tools import TOOLS, call
from chaoslab.recovery.incidents import Incidents
from chaoslab.serving.releases import RELEASE_LIMIT, connect

MAX_TURNS = 8  # requests for one incident. A person would have found the cause by then, or not at all.
MAX_TOKENS = 6_000  # for one of them, thoughts included
BUSY = (429, 500, 502, 503, 504, 529)  # the server says: not now. It is worth asking again.
LOOK_EVERY = 2

SYSTEM = """You are the investigator of a platform that scores credit card purchases for fraud. An alarm was \
raised. Find its cause with your tools, and recommend one action. You can only look. A program checks your \
answer and decides whether to do it.

How the platform works
- A champion model scores every purchase. While a new version is on trial, both score every purchase, but the \
new one only answers a part of them.
- Purchases that cannot be read are set aside, and no model sees them.
- The true labels arrive 7 days after the purchase. So live accuracy is always at least a week old, while \
drift and agreement need no labels.
- All times are simulated, and the data ends at the moment of the alarm.

What was normal in 90 days without a fault
- Broken purchases: none at all.
- Drift over one day (PSI): amount, category, distance and amount against the card's average up to 0.03, age up \
to 0.05, scores up to 0.08. Card activity over 7 days up to 0.65 around holidays.
- Agreement on alerts between two healthy versions: at least 0.37 after 30 flagged purchases, and 0.57 after 60.
- trial_input_gap, how differently the version on trial and the champion have learned an input: up to 0.014.
- Share of alerts: up to 2.9 times the expected one. Recall in a week: at most 0.08 below the expected one.

Causes and what helps
- bad_model: a new version on trial is useless or fails. Action: roll back. Only a version on trial can be \
rolled back.
- feature_skew: a new version on trial had an input computed otherwise in its training than here, for example in \
another unit or time zone. In its own test it looked fine. Action: roll back.
- broken_schema: the sender changed the format, so purchases cannot be read. Action: use simple rules.
- data_drift: the purchases themselves have changed, so the champion fits them less. Action: retrain.
- corrupted_labels: a part of the labels is wrong, so a good model only looks bad. Action: call a human.
- unknown: none of these fits, or the numbers contradict each other. Action: call a human.

Rules for the answer
- Look before you answer, and look for what could prove your first idea wrong. An alarm says that something is \
unusual, not why.
- Every number that you give as evidence must come from a result of your tools. Copy its source, its name and its \
value exactly. A wrong copy makes the whole answer void.
- Put numbers that do not fit your cause into "against". Then a human will decide.
- Calling a human is a good answer when you are not sure. A wrong action is worse than none."""


class Investigation(NamedTuple):
    answer: Answer | None
    problem: str  # why there is no answer
    steps: list[Step]
    tokens: dict[str, int]
    dollars: float
    seconds: float
    out_of_money: bool = False


def _schema() -> dict:
    """The interface wants every object closed, and no titles or limits."""
    schema = Answer.model_json_schema()
    evidence = schema["$defs"]["Evidence"]
    items = {"type": "array", "items": _bare(evidence)}
    properties = _bare(schema)["properties"]
    for name in ("evidence", "against"):
        properties[name] = {**items, "description": schema["properties"][name]["description"]}
    return {**_bare(schema), "properties": properties}


def _bare(schema: dict) -> dict:
    keep = ("type", "enum", "description")
    return {
        "type": "object", "additionalProperties": False, "required": list(schema["properties"]),
        "properties": {n: {k: v for k, v in p.items() if k in keep} for n, p in schema["properties"].items()},
    }


def investigate(case: Case, client, model: str, purse: Purse | None = None, within: float = ANSWERS_WITHIN) -> Investigation:
    """Ask the model, let it look, and ask again, until it answers or something runs out."""
    began, steps, dollars = time.monotonic(), [], 0.0
    tokens = {"input": 0, "cached": 0, "output": 0}
    request = {
        "model": model, "max_tokens": MAX_TOKENS, "system": SYSTEM, "tools": TOOLS,
        "cache_control": {"type": "ephemeral"},
        "output_config": {"effort": "medium", "format": {"type": "json_schema", "schema": _schema()}},
        "messages": [{"role": "user", "content": _question(case)}],
    }

    def end(answer: Answer | None = None, problem: str = "", out_of_money: bool = False) -> Investigation:
        return Investigation(answer, problem, steps, tokens, dollars, time.monotonic() - began, out_of_money)

    for _ in range(MAX_TURNS):
        left = within - (time.monotonic() - began)
        if left <= 0:
            return end(problem=f"no answer within {within:.0f} seconds")
        try:
            reserved = purse.reserve(len(json.dumps(request, default=str)), MAX_TOKENS) if purse else 0
        except NoMoneyError as error:
            return end(problem=str(error), out_of_money=True)
        try:
            response = client.messages.create(**request, timeout=left)
        except Exception as error:  # noqa: BLE001 - whatever it is, a human has to take over
            status = getattr(error, "status_code", None)
            if status is None:
                dollars += reserved  # nobody knows what became of it, so it may still be on the bill
            elif purse:
                purse.settle(reserved)
            if status in BUSY:
                time.sleep(2)
                continue
            return end(problem=f"the model did not answer: {type(error).__name__}")
        dollars += purse.settle(reserved, response.usage) if purse else 0
        tokens["input"] += response.usage.input_tokens + (response.usage.cache_creation_input_tokens or 0)
        tokens["cached"] += response.usage.cache_read_input_tokens or 0
        tokens["output"] += response.usage.output_tokens
        if response.stop_reason == "end_turn":
            return end(*_read(response))
        if response.stop_reason != "tool_use":  # refused, cut off, or never fitted the format
            return end(problem=f"the model stopped early: {response.stop_reason}")
        results = [_look(case, block, steps) for block in response.content if block.type == "tool_use"]
        # Only ever added to, because the model's own thoughts belong to exactly this conversation.
        request["messages"] = [
            *request["messages"], {"role": "assistant", "content": response.content},
            {"role": "user", "content": results},
        ]
    return end(problem=f"no answer after {MAX_TURNS} requests")


def _question(case: Case) -> str:
    about = f" It is about version {case.subject}." if case.subject else ""
    return f"The alarm '{case.alarm}' was raised at {case.at:%Y-%m-%d %H:%M}.{about} What is the cause?"


def _look(case: Case, block, steps: list[Step]) -> dict:
    """Run one tool. A mistake goes back to the model, so that it can try again."""
    source = f"{block.name}:{len(steps) + 1}"
    try:
        step = Step(source, block.input, call(case, block.name, block.input))
    except ValueError as error:
        step = Step(source, block.input, None, str(error))
    steps.append(step)
    content = {"error": step.error} if step.error else {"source": source, **step.result}
    return {
        "type": "tool_result", "tool_use_id": block.id, "content": json.dumps(content), "is_error": bool(step.error),
    }


def _read(response) -> tuple[Answer | None, str]:
    text = next((block.text for block in reversed(response.content) if block.type == "text"), "")
    try:
        return Answer.model_validate_json(text), ""
    except ValidationError:
        return None, "the answer could not be read"


def save(url: str, incident: int, name: str, found: Investigation) -> None:
    """It has been paid for, so it must not be lost, and nobody may pay for it twice."""
    while True:
        try:
            return _insert(url, incident, name, found)
        except psycopg.DataError:
            found = found._replace(answer=None, problem="the answer cannot be stored", steps=[])
        except psycopg.OperationalError as error:
            print(f"The answer about incident {incident} waits until PostgreSQL is back: {error}", flush=True)
            time.sleep(5)


def _insert(url: str, incident: int, name: str, found: Investigation) -> None:
    with connect(url, RELEASE_LIMIT) as connection:
        connection.execute(
            "INSERT INTO investigations (incident_id, investigator, answer, problem, steps, tokens, dollars, seconds)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT DO NOTHING",
            [incident, name, found.answer and Jsonb(found.answer.model_dump()), found.problem,
             Jsonb([step._asdict() for step in found.steps]), Jsonb(found.tokens), found.dollars, found.seconds],
        )


@contextmanager
def only_one(url: str) -> Iterator[psycopg.Connection]:
    """Two of them would both pay for the same incident. PostgreSQL ends the lock if this connection is lost."""
    with connect(url, RELEASE_LIMIT) as connection:
        connection.autocommit = True
        if not connection.execute("SELECT pg_try_advisory_lock(3)").fetchone()[0]:
            sys.exit("Another investigator is running already")
        yield connection


def waiting(url: str, name: str) -> list[int]:
    """Open incidents that this investigator has not looked at yet."""
    with connect(url, RELEASE_LIMIT) as connection:
        return [number for [number] in connection.execute(
            "SELECT id FROM incidents WHERE closed_at IS NULL AND NOT EXISTS"
            " (SELECT FROM investigations WHERE incident_id = id AND investigator = %s) ORDER BY id", [name],
        )]


def describe(incident: int, found: Investigation) -> str:
    cost = f"{len(found.steps)} looks, {found.seconds:.0f} s, ${found.dollars:.3f}"
    if found.answer is None:
        return f"incident {incident}: {found.problem} ({cost})"
    answer = found.answer
    return (f"incident {incident}: {answer.cause}, so {answer.action} ({answer.confidence:.0%} sure; {cost})\n"
            f"  {answer.summary}")


def open_client(stand_in: bool):
    """The model, its name, and the purse that pays for it."""
    if stand_in:
        return StandIn(), StandIn.NAME, None
    if settings.AI_LIMIT_DOLLARS <= 0:
        sys.exit("Requests to the model cost money, and AI_LIMIT_DOLLARS is not set. So nothing was sent.\n"
                 "To try it for free, but without an AI: --stand-in")
    import anthropic  # only here, because nothing else needs it

    purse = Purse(settings.AI_MODEL, settings.AI_LIMIT_DOLLARS)
    print(f"${purse.spent():.2f} of ${purse.limit:.2f} spent so far", flush=True)
    # It must not try again by itself, because every try has to fit into the limit.
    client = anthropic.Anthropic(max_retries=0)
    try:
        client.models.retrieve(settings.AI_MODEL, timeout=20)  # costs nothing
    except Exception as error:  # noqa: BLE001 - without a login, it is not even an error of the library
        # Otherwise every open incident would count as investigated, although nobody was asked.
        sys.exit(f"The model cannot be reached, so nothing was asked and nothing was spent. {type(error).__name__}: {error}")
    return client, settings.AI_MODEL, purse


def main() -> None:
    parser = argparse.ArgumentParser(description="Let an AI find the cause of every open incident.")
    parser.add_argument("--watch", action="store_true", help="go on until stopped")
    parser.add_argument("--stand-in", action="store_true", help="for free: a few fixed rules play the AI")
    args = parser.parse_args()
    client, name, purse = open_client(args.stand_in)
    try:
        Incidents(settings.DATABASE_URL).close()  # creates the tables if nobody has yet
        _work(settings.DATABASE_URL, client, name, purse, args.watch)
    except psycopg.OperationalError as error:
        sys.exit(f"PostgreSQL is not reachable: {error}")


def _work(url: str, client, name: str, purse: Purse | None, watch: bool) -> None:
    said = ""
    while True:
        try:
            with only_one(url) as lock:
                while True:
                    for incident in waiting(url, name):
                        lock.execute("SELECT 1")  # fails if the lock was lost, before anything is paid
                        found = investigate(load(url, incident), client, name, purse)
                        if found.out_of_money and not found.steps:
                            sys.exit(f"incident {incident} was not investigated: {found.problem}")  # it can wait
                        save(url, incident, name, found)
                        print(describe(incident, found), flush=True)
                    if not watch:
                        return
                    said = ""
                    time.sleep(LOOK_EVERY)
        except psycopg.Error as error:
            says = f"Trying again: {error}"
            if says != said:
                print(says, flush=True)
            said = says
        if not watch:
            return
        time.sleep(LOOK_EVERY)


if __name__ == "__main__":
    main()
