"""Who finds the cause more often, the simple rules or the AI? Both judge the same stored incidents.

    python -m chaoslab.investigator.compare save                              store what the platform had so far
    python -m chaoslab.investigator.compare run --stand-in                    for free, but with no AI
    AI_LIMIT_DOLLARS=5 python -m chaoslab.investigator.compare run            with a paid model

An incident is stored as it looked at its alarm, together with the truth from the injector's log. Only this
program reads the truth, and the investigator never gets it.
"""

import argparse
import json
import sys
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path

import psycopg

from chaoslab import settings
from chaoslab.investigator.answer import check
from chaoslab.investigator.case import Case, load
from chaoslab.investigator.investigate import investigate, open_client
from chaoslab.recovery.incidents import Incident, Incidents
from chaoslab.recovery.policy import AUTOMATIC, CALL_A_HUMAN, objection
from chaoslab.recovery.rules import diagnose

FOLDER, RESULTS = Path("experiments/incidents"), Path("experiments/investigations.jsonl")
RULES = "simple rules"


def collect(faults: list[dict], incidents: list[Incident]) -> list[tuple[int, dict]]:
    """The first incident of every fault, with the truth about it."""
    from chaoslab.chaos.results import caused_by, is_too_close

    kept = []
    for fault in faults:
        caused = caused_by(fault, faults, incidents)
        if caused and not is_too_close(fault, faults, incidents):
            kept.append((caused[0].id, fault))
    return kept


def name_of(fault: dict) -> str:
    """With the number of the fault, because two of them can have the same settings."""
    what = fault["fault"]
    return f"{what['type']}_{what['severity']}_{what['seed']}_{fault['id']}"


def read(folder: Path) -> list[tuple[str, dict, Case]]:
    found = [json.loads(file.read_text()) for file in sorted(folder.glob("*.json"))]
    return [(entry["name"], entry["truth"], Case.model_validate(entry["case"])) for entry in found]


def judge_one(truth: dict, cause: str | None, action: str | None, problem: str | None) -> dict:
    """What would have been done, and was that right?"""
    done = CALL_A_HUMAN if problem or action is None else action
    # Nothing that the platform can do helps against wrong labels, so there a human is the right answer.
    right = AUTOMATIC.get(truth["type"], CALL_A_HUMAN)
    did = "right" if done == right else "human" if done == CALL_A_HUMAN else "wrong"
    return {"cause": cause, "right_cause": cause == truth["type"], "did": did, "problem": problem or ""}


def run(
    cases: list[tuple[str, dict, Case]], client, model: str, purse=None, times: int = 1,
    keep: Callable[[dict], object] = lambda result: None,
) -> list[dict]:
    """One line for each incident and investigator. `keep` gets each one as soon as it is there, because the
    answers of the AI are paid for."""
    results = []

    def add(result: dict) -> None:
        results.append(result)
        keep(result)

    for name, truth, case in cases:
        numbers = case.rounds[-1][1]
        said = diagnose(numbers, case.alarm, case.subject)
        problem = objection(said, numbers, case.subject)
        add({"who": RULES, "incident": name, **judge_one(truth, said.cause, said.action, problem)})
    for name, truth, case in cases:
        for _ in range(times):
            found = investigate(case, client, model, purse)
            if found.out_of_money:
                print(f"Stopped at {name}: {found.problem}", file=sys.stderr)
                return results
            answer = found.answer
            problem = check(answer, found.steps, case.rounds[-1][1], case.subject) if answer else found.problem
            add({
                "who": model, "incident": name,
                **judge_one(truth, answer and answer.cause, answer and answer.action, problem),
                "answer": answer and answer.model_dump(), "steps": [step._asdict() for step in found.steps],
                "tokens": found.tokens, "dollars": found.dollars, "seconds": round(found.seconds, 1),
            })
    return results


def as_table(results: list[dict]) -> list[str]:
    """Only incidents that both have judged count, in case the money ran out."""
    rows = [["", "right cause", "right action", "wrong action", "human called", "looks", "seconds", "dollars"]]
    judged = {result["incident"] for result in results if result["who"] != RULES}
    for who in dict.fromkeys(result["who"] for result in results):
        own = [r for r in results if r["who"] == who and r["incident"] in judged]
        if not own:
            continue
        did, count = Counter(result["did"] for result in own), len(own)
        mean = [f"{sum(r.get(key, 0) for r in own) / count:.{digits}f}" for key, digits in (("seconds", 0), ("dollars", 3))]
        rows.append([
            who, f"{sum(r['right_cause'] for r in own)} of {count}", 
            *(f"{did[what]} of {count}" for what in ("right", "wrong", "human")),
            f"{sum(len(r.get('steps', [])) for r in own) / count:.1f}", *mean,
        ])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)).rstrip() for row in rows]


def _save(folder: Path) -> None:
    # Only here, because it reads the truth.
    from chaoslab.chaos.faults import stream_id
    from chaoslab.chaos.inject import LOG
    from chaoslab.chaos.results import injected

    try:
        faults, url = injected(LOG, stream_id(settings.KAFKA_SERVERS)), settings.DATABASE_URL
        kept = collect(faults, Incidents(url).all())
        folder.mkdir(parents=True, exist_ok=True)
        for number, fault in kept:
            name = name_of(fault)
            case = load(url, number).model_dump(mode="json")
            text = json.dumps({"name": name, "truth": fault["fault"], "case": case})
            (folder / f"{name}.json").write_text(text + "\n")
    except (psycopg.Error, TimeoutError) as error:
        sys.exit(f"The platform does not run: {error}")
    print(f"{len(kept)} incidents stored in {folder}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare the AI with the simple rules on stored incidents.")
    parser.add_argument("command", choices=["save", "run"])
    parser.add_argument("--folder", type=Path, default=FOLDER)
    parser.add_argument("--times", type=int, default=1, help="how often the AI investigates each incident")
    parser.add_argument("--stand-in", action="store_true", help="for free: a few fixed rules play the AI")
    args = parser.parse_args()
    if args.command == "save":
        _save(args.folder)
        return
    client, model, purse = open_client(args.stand_in)
    started = f"{datetime.now():%Y-%m-%d %H:%M}"

    def keep(result: dict) -> None:
        with RESULTS.open("a") as file:
            file.write(json.dumps({"run": started, **result}) + "\n")

    cases = read(args.folder)
    if args.stand_in:
        print("\n".join(as_table(run(cases, client, model, times=args.times))))
        print("\nThe stand-in is no AI. These numbers only show that everything works.")
    else:
        print("\n".join(as_table(run(cases, client, model, purse, args.times, keep))))


if __name__ == "__main__":
    main()
