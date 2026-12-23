"""What the control room shows, in plain words: is all well, what went wrong, what was done, did it help?

It only reads, and it knows no more than the platform does. What was broken on purpose is not in PostgreSQL.
"""

import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import NamedTuple

import psycopg
from psycopg.rows import dict_row

from chaoslab.recovery.incidents import A_HUMAN, STALE_AFTER, Incident, how_long
from chaoslab.recovery.policy import AUTOMATIC
from chaoslab.recovery.recover import FLOOD, alerts_vs_usual
from chaoslab.recovery.rules import (
    BROKEN_SHARE,
    GAP,
    MEANING,
    MISSED,
    MOVED,
    STEADY_INPUTS,
    broken_and_all,
    diagnose,
    least_agreement,
)

ALARMS = {
    "purchases_broken": "Purchases arrive broken",
    "trial_looks_bad": "The new version {subject} looks bad",
    "inputs_moved": "Purchases look different than before",
    "frauds_missed": "Too many frauds are missed",
}
CAUSES = {
    "broken_schema": "Something is missing or wrong in them, so the model cannot score them.",
    "bad_model": "It is a bad model.",
    "feature_skew": "Its training computed an input otherwise than the platform does, for example in another unit.",
    "data_drift": "People buy differently than in the data that the model has learned from.",
    "corrupted_labels": "A part of the fraud labels is wrong, so a good model only looks bad.",
    "unknown": "The cause is not known.",
}
ACTIONS = {
    "use simple rules": "Simple rules answer them instead of the model.",
    "roll back": "Version {subject} is taken back.",
    "call a human": "Nothing is done without a human.",
}
RESULTS = {
    "repaired": "Repaired",
    "bridged": "Bridged by simple rules",
    "over by itself": "Over by itself",
    "nothing to do": "Nothing has to change",
    "human": "This needs a human",
}
NUMBERS = {
    "processed_recently": "Purchases of the last 12 hours, answered by {0}",
    "trial_agreement": "Share of the alerts that both versions raise",
    "trial_failures": "Purchases that the new version could not score",
    "trial_pr_auc": "PR-AUC of version {1} on the same purchases",
    "trial_input_gap": "Input {0}: how differently the new version and the champion have learned it (PSI)",
    "live_recall": "Share of the frauds that version {0} caught",
    "drift_psi": "Change in {0} (PSI)",
}
RELEASES = {
    "start": "The platform started with version {version}",
    "canary": "Version {version} went on trial with {share:.0%} of the purchases",
    "promote": "Version {version} became the champion",
    "rollback": "Version {version} was taken back",
}


class Sign(NamedTuple):
    """One line in the graphs, always together with what is allowed."""

    name: str
    about: str
    unit: str  # share, times or number
    good: str  # high or low
    scale: tuple[float, float]  # what the graph covers at least
    look: Callable[[dict], tuple[float | None, float | None]]  # the value, and its limit


def _caught(numbers: dict) -> tuple[float | None, float | None]:
    expected = numbers.get(f"expected_recall[{numbers['champion']}]")
    return numbers.get("frauds_caught_share"), None if expected is None else expected - MISSED


def _broken(numbers: dict) -> tuple[float | None, float]:
    counts = broken_and_all(numbers)
    return None if counts is None else counts[0] / counts[1], BROKEN_SHARE


def _moved(numbers: dict) -> tuple[float | None, float]:
    psi = [numbers.get(f"drift_psi[{column}, 1d]") for column in STEADY_INPUTS]
    return None if None in psi else max(psi), MOVED


def _agreed(numbers: dict) -> tuple[float | None, float | None]:
    agreement = numbers.get("trial_agreement")
    # A version that has already won on newer labels may disagree as much as it likes.
    judged = agreement is not None and not numbers.get("trial_gated")
    return agreement, least_agreement(numbers) if judged else None


def _learned(numbers: dict) -> tuple[float | None, float | None]:
    gaps = [gap for name, gap in numbers.items() if name.startswith("trial_input_gap[")]
    return (max(gaps), GAP) if gaps else (None, None)


ON_TRIAL = "Agreement of the versions"
LEARNED = "What the versions have learned"
SIGNS = [
    Sign("Frauds caught", "Of all frauds, how many raised an alert. That is only known a week later.",
         "share", "high", (0.5, 1), _caught),
    Sign("Number of alerts", "Compared with the test of the model. On healthy days it is up to 3 times as many.",
         "times", "low", (0, 5), lambda numbers: (alerts_vs_usual(numbers, numbers["champion"]), FLOOD)),
    Sign("Broken purchases", "Something is missing or wrong, so that no model can score them.",
         "share", "low", (0, 0.05), _broken),
    Sign("Change in the purchases", "How far amounts, shops and distances are from what the model learned.",
         "number", "low", (0, 0.1), _moved),
    Sign(ON_TRIAL, "While a new one is on trial: of all alerts, how many do both raise?", "share", "high", (0, 1), _agreed),
    Sign(LEARNED, "How differently the new one and the champion know amounts, shops, ages, distances and hours.",
         "number", "low", (0, 0.05), _learned),
]


def tell(connection: psycopg.Connection) -> dict:
    """Everything on the page, from one and the same moment."""
    connection.isolation_level = psycopg.IsolationLevel.REPEATABLE_READ
    connection.read_only = True
    connection.row_factory = dict_row
    rounds = connection.execute(
        "SELECT id, at, numbers, extract(epoch FROM now() - measured_at)::float AS age FROM measurements ORDER BY id"
    ).fetchall()
    measured = {entry["id"]: entry["numbers"] for entry in rounds}
    incidents = [Incident(**row) for row in connection.execute("SELECT * FROM incidents ORDER BY id")]
    answers = {row["incident_id"]: row for row in connection.execute(
        "SELECT DISTINCT ON (incident_id) incident_id, investigator, answer, problem, dollars, seconds,"
        " jsonb_array_length(steps) AS looks FROM investigations ORDER BY incident_id, made_at"
    )}
    # Releases only know the real time. The round before each one tells the simulated time.
    releases = connection.execute(
        "SELECT releases.*, (SELECT info->>'model' FROM models WHERE models.version = champion) AS model, (SELECT max(at) FROM measurements WHERE measured_at <= made_at) AS at"
        " FROM releases ORDER BY id"
    ).fetchall()
    return {
        **_overall(rounds, incidents, releases),
        # The commands on the page need to know on which data the platform runs.
        "config": f"configs/{releases[-1]['model'].removeprefix('fraud-')}.yaml" if releases else None,
        "clock": _clock(rounds),
        "times": [_seconds(entry["at"]) for entry in rounds],
        "signs": _signs(rounds),
        "incidents": [_incident(incident, answers.get(incident.id), measured[incident.round_id])
                      for incident in reversed(incidents)],
        "releases": [_release(release) for release in reversed(releases)],
    }


def _overall(rounds: list[dict], incidents: list[Incident], releases: list[dict]) -> dict:
    """The state in one word, one line and one or two sentences."""
    still_open = [incident for incident in incidents if not incident.closed_at]
    if not rounds:
        return {"state": "unknown", "headline": "Waiting for the first purchases", "about": None,
                "text": "The platform has started. The first numbers come within a minute."}
    if rounds[-1]["age"] > STALE_AFTER.total_seconds():
        left = f" {_count(len(still_open), 'incident')} still open." if still_open else ""
        return {"state": "unknown", "headline": "No new purchases", "about": None,
                "text": f"The last numbers are from {rounds[-1]['at']:%-d %B %Y, %H:%M}. The replay is over, or"
                        f" something has stopped.{left}"}
    if still_open:
        worst = min(still_open, key=lambda incident: ("human", "wrong", "watched").index(_state(incident)))
        return {"state": _state(worst), "about": worst.id, **_summary(worst)}
    over = "it is" if len(incidents) == 1 else "all are"
    past = f"{_count(len(incidents), 'incident')} so far, and {over} over." if incidents else "Nothing has gone wrong so far."
    return {"state": "well", "headline": "All is well", "about": None,
            "text": f"{_who_answers(releases[-1])} {_last_day(rounds[-1]['numbers'])}{past}"}


def _state(incident: Incident) -> str:
    """How bad is it? It is only bad news if a human is needed, or as long as the harm goes on."""
    if incident.closed_at:
        return "over"
    if incident.outcome == "human":
        return "human"
    return "watched" if incident.outcome else "wrong"


def _summary(incident: Incident) -> dict:
    noticed, cause, remedy, result, _ = (step["text"] for step in _steps(incident))
    if incident.outcome is None:
        return {"headline": _title(incident), "text": " ".join(filter(None, (cause, remedy, result)))}
    if incident.outcome == "human":
        return {"headline": RESULTS["human"], "text": f"{noticed} {result if incident.note else cause}"}
    return {"headline": _result(incident),
            "text": f"{noticed} {result if incident.note else remedy} Once all has been quiet for a day, this is over."}


def _steps(incident: Incident) -> list[dict]:
    """The way of an incident. A step without a time has not happened yet."""
    decided, looked = incident.action is not None, incident.outcome is not None
    if looked:
        result = f"{incident.note[:1].upper()}{incident.note[1:]}." if incident.note else f"{_result(incident)}."
    else:
        result = "Checking whether it helped." if incident.acted_at else ""
    if incident.closed_at:
        end = "Quiet for a whole day."
    else:
        end = "Quiet, but not yet for a whole day." if incident.quiet_since else ""
    return [{"name": name, "text": text, "at": at and _seconds(at)} for name, text, at in (
        ("Noticed", f"{_title(incident)}.", incident.opened_at),
        ("Cause", CAUSES[incident.cause or "unknown"] if decided
         else "It was over before the cause was found." if incident.closed_at else "Looking for the cause.",
         incident.opened_at if decided else None),
        ("Remedy", _remedy(incident) if decided else "", incident.acted_at),
        ("Did it help?", result, (incident.eased_at or incident.acted_at) if looked else None),
        ("Over", end, incident.closed_at),
    )]


def _title(incident: Incident) -> str:
    return ALARMS[incident.alarm].format(subject=incident.subject)


def _result(incident: Incident) -> str:
    if incident.outcome is None:
        return "Not over yet"
    if incident.outcome == "human" and incident.closed_at:
        return "Left to a human, and over by now"
    if incident.outcome in ("human", "nothing to do"):
        return RESULTS[incident.outcome]
    return f"{RESULTS[incident.outcome]} after {how_long(incident.eased_at - incident.opened_at)}"


def _remedy(incident: Incident) -> str:
    if incident.action != "retrain":
        return ACTIONS[incident.action].format(subject=incident.subject)
    training = {"state": "waiting for labels", **incident.retraining}
    if training["state"] == "released":
        return f"Version {training['version']} has learned from the newest purchases and has taken over."
    if training["state"] == "refused":
        return f"A new model was trained, but it is not used: {training['reason']}."
    if incident.closed_at and not incident.acted_at:
        return "It was over before a new model was ready."
    if incident.acted_at:
        return "A new model should learn from the newest purchases, but there was none in time."
    so_far = f", {training['frauds']} of {training['needed']} frauds so far" if "needed" in training else ""
    return f"A new model has to learn from the newest purchases. Now: {training['state']}{so_far}."


def _incident(incident: Incident, answer: dict | None, numbers: dict) -> dict:
    # What a human could do, first of all what the rules would have done.
    remedies = sorted(dict.fromkeys(AUTOMATIC.values()), key=lambda action: action != MEANING[incident.alarm][1])
    remedies = [action for action in remedies if incident.subject or action != "roll back"]
    return {
        "id": incident.id,
        "state": _state(incident),
        "title": _title(incident),
        "result": _result(incident),
        "from": _seconds(incident.opened_at),
        "eased": incident.eased_at and _seconds(incident.eased_at),
        "until": incident.closed_at and _seconds(incident.closed_at),
        "steps": _steps(incident),
        "evidence": [{"name": _in_words(name), "value": _number(value), "limit": limit}
                     for name, value, limit in incident.evidence or []],
        # A human decides without giving numbers, so then they are still those of whoever looked before.
        "decided_by": {"rules": "simple rules", A_HUMAN: None}.get(incident.decided_by, incident.decided_by),
        "commands": [f'python -m chaoslab.recovery.incidents decide {incident.id} "{action}"'
                     for action in remedies] if _state(incident) == "human" else [],
        "ai": answer and _ai(incident, answer, numbers),
    }


def _ai(incident: Incident, found: dict, numbers: dict) -> dict:
    """What the AI said, next to what the rules say about the same alarm."""
    answer, rules = found["answer"], diagnose(numbers, incident.alarm, incident.subject)
    return {
        "name": found["investigator"], "looks": found["looks"], "seconds": found["seconds"],
        "dollars": found["dollars"], "text": answer["summary"] if answer else f"No answer: {found['problem']}.",
        "says": answer and f"{answer['cause']}, {answer['action']} ({answer['confidence']:.0%} sure)".replace("_", " "),
        "rules_say": f"{rules.cause}, {rules.action}".replace("_", " "),
    }


def _release(release: dict) -> dict:
    return {"at": release["at"] and _seconds(release["at"]), "by": release["reason"],
            "text": RELEASES[release["action"]].format(**release)}


def _who_answers(release: dict) -> str:
    if release["canary"]:
        return (f"Version {release['canary']} is on trial and answers {release['share']:.0%} of the purchases,"
                f" version {release['champion']} the others.")
    return f"Version {release['champion']} answers every purchase."


def _last_day(numbers: dict) -> str:
    purchases, alerts = (sum(value for key, value in numbers.items() if key.startswith(f"{name}_last_day["))
                         for name in ("purchases", "alerts"))
    if not purchases:
        return "In the last day there were no purchases. "
    return f"In the last day there were {purchases:,.0f} purchases and {_count(int(alerts), 'alert')}. "


def _signs(rounds: list[dict]) -> list[dict]:
    signs = []
    for sign in SIGNS:
        seen = [sign.look(entry["numbers"]) for entry in rounds]
        if sign.name in (ON_TRIAL, LEARNED) and all(value is None for value, _ in seen):
            continue
        values, limits = zip(*seen, strict=True) if seen else ((), ())
        signs.append({"name": sign.name, "about": sign.about, "unit": sign.unit, "good": sign.good,
                      "scale": sign.scale, "values": values, "limits": limits})
    return signs


def _clock(rounds: list[dict]) -> dict | None:
    """What time it is in the simulation, and how many simulated seconds pass in a real one."""
    if not rounds:
        return None
    last = rounds[-1]
    first = next(entry for entry in rounds if entry["age"] - last["age"] < 120)
    real = first["age"] - last["age"]
    speed = (last["at"] - first["at"]).total_seconds() / real if real else 0
    return {"at": _seconds(last["at"]), "age": last["age"], "speed": speed}


def _in_words(name: str) -> str:
    """The name of a number, for people. An AI also says where it has seen it, as in "compare_models:2 trial_agreement"."""
    [(plain, labels)] = re.findall(r"^(?:\S+:\d+ )?(\w+)(?:\[(.*)\])?$", name) or [("", "")]
    try:
        return NUMBERS[plain].format(*labels.replace("_", " ").split(", "))
    except (KeyError, IndexError):  # an AI may write anything, also half a name
        return name


def _number(value: float) -> str:
    return f"{value:,.0f}" if value == int(value) else f"{value:,.3f}"


def _count(number: int, what: str) -> str:
    return f"{number:,} {what}" if number == 1 else f"{number:,} {what}s"


def _seconds(at: datetime) -> float:
    """The simulated clock has no time zone. For the browser it counts as UTC, and is shown as UTC."""
    return at.replace(tzinfo=UTC).timestamp()
