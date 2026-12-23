"""What did the platform make of each injected fault?

    python -m chaoslab.chaos.results

Compares the injector's log, which knows the truth, with the incidents of the running platform. It also
adds the results to a file, because the incidents are lost when a platform is erased for the next
experiment.
"""

import argparse
import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import psycopg
from confluent_kafka import KafkaException

from chaoslab import settings
from chaoslab.chaos.faults import IN_A_MODEL, stream_id
from chaoslab.chaos.inject import LOG, parse
from chaoslab.recovery.incidents import Incident, Incidents

RESULTS = Path("experiments/results.jsonl")
# The end of a fault can raise an alarm as well: purchases are compared by whole days, and after a long
# drift the old kind of purchase is what looks strange.
AFTERMATH = timedelta(days=2)
# The monitor reads the clock first, and what runs a moment later. So what it notices at once can seem to come before
# the fault. In real seconds, and at a day in twelve seconds, one of them is two hours.
READS_THE_CLOCK_BEFORE = timedelta(seconds=2)


def injected(log: Path, stream: str) -> list[dict]:
    """The faults that really began in this stream, oldest first. The last line about each one tells its real
    end, and whether it is over."""
    faults, began = {}, set()
    for entry in map(parse, log.read_text().splitlines() if log.exists() else []):
        if entry.get("stream") == stream:
            times = {name: datetime.fromisoformat(entry[name]) for name in ("start", "end")}
            faults[entry["id"]] = faults.get(entry["id"], {}) | entry | times
            if entry["event"] == "began":
                began.add(entry["id"])
    return sorted((fault for number, fault in faults.items() if number in began), key=lambda fault: fault["start"])


def results(faults: list[dict], incidents: list[Incident]) -> list[dict]:
    """One line for each fault. The times are simulated, but for the one of the diagnosis."""
    return [_result(fault, faults, incidents) for fault in faults]


def _result(fault: dict, faults: list[dict], incidents: list[Incident]) -> dict:
    caused = caused_by(fault, faults, incidents)
    found = {
        "id": fault["id"], **fault["fault"], "data": fault["data"], "speed": fault["speed"],
        "noticed_after_hours": None, "cause": None, "right_cause": False, "action": None,
        "outcome": "not noticed yet" if fault["event"] == "began" else "not noticed",
        "eased_after_hours": None, "decided_by": None, "decided_after_seconds": None,
        "other_incidents": max(len(caused) - 1, 0),
    }
    if is_too_close(fault, faults, incidents):
        return found | {"outcome": "too close to another fault"}
    if not caused:
        return found
    first = caused[0]
    decided = first.decided_really and (first.decided_really - first.opened_really).total_seconds()
    return found | {
        "noticed_after_hours": max(_hours(first.opened_at - fault["start"]), 0.0),
        "cause": first.cause, "right_cause": first.cause == fault["fault"]["type"], "action": first.action,
        "outcome": first.outcome or "still open", "decided_by": first.decided_by,
        "eased_after_hours": first.eased_at and _hours(first.eased_at - fault["start"]),
        "decided_after_seconds": decided,
    }


def caused_by(fault: dict, faults: list[dict], incidents: list[Incident]) -> list[Incident]:
    next_start = min((_earliest(other) for other in faults if other["start"] > fault["start"]), default=datetime.max)
    return [i for i in incidents if _belongs(i, fault) and i.opened_at < next_start]


def is_too_close(fault: dict, faults: list[dict], incidents: list[Incident]) -> bool:
    """Then nobody can say which incident belongs to which fault. And while an incident is open, the same
    alarm does not open another one."""
    start = fault["start"]
    return any(other["start"] < start < other["end"] + AFTERMATH for other in faults) or any(
        incident.opened_at < _earliest(fault) and (not incident.closed_at or incident.closed_at > start)
        for incident in incidents
    )


def false_alarms(faults: list[dict], incidents: list[Incident]) -> list[Incident]:
    return [incident for incident in incidents if not any(_belongs(incident, fault) for fault in faults)]


def keep(file: Path, lines: list[dict]) -> None:
    """One line for each id. A newer look replaces the older one."""
    new = {line["id"] for line in lines}
    known = file.read_text().splitlines() if file.exists() else []
    old = [line for line in known if parse(line).get("id") not in (None, *new)]
    unfinished = file.with_suffix(".unfinished")
    unfinished.write_text("".join(f"{line}\n" for line in [*old, *map(json.dumps, lines)]))
    os.replace(unfinished, file)


def as_table(found: list[dict]) -> list[str]:
    rows = [["fault", "noticed after", "cause found", "action", "result", "eased after"]]
    for line in found:
        cause = f"{line['cause']}{'' if line['right_cause'] else ' (wrong)'}" if line["cause"] else "-"
        rows.append([
            f"{line['type']} {line['severity']} {line['seed']}", _short(line["noticed_after_hours"]), cause,
            line["action"] or "-", line["outcome"], _short(line["eased_after_hours"]),
        ])
    widths = [max(map(len, column)) for column in zip(*rows, strict=True)]
    return ["  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True)) for row in rows]


def _belongs(incident: Incident, fault: dict) -> bool:
    return _earliest(fault) <= incident.opened_at <= fault["end"] + AFTERMATH


def _earliest(fault: dict) -> datetime:
    """Only a release can be noticed too early. Changed purchases carry their own time."""
    return fault["start"] - fault["speed"] * READS_THE_CLOCK_BEFORE * (fault["fault"]["type"] in IN_A_MODEL)


def _hours(duration: timedelta) -> float:
    return round(duration.total_seconds() / 3600, 2)


def _short(hours: float | None) -> str:
    if hours is None:
        return "-"
    return f"{hours:.0f} h" if hours < 72 else f"{hours / 24:.1f} days"


def main() -> None:
    parser = argparse.ArgumentParser(description="What did the platform make of each injected fault?")
    parser.add_argument("--file", type=Path, default=RESULTS, help="where to add the results")
    args = parser.parse_args()
    try:
        stream = stream_id(settings.KAFKA_SERVERS)
        incidents = Incidents(settings.DATABASE_URL).all()
    except (KafkaException, psycopg.Error, TimeoutError) as error:
        sys.exit(f"The platform does not run: {error}")
    faults = injected(LOG, stream)
    found, wrong = results(faults, incidents), false_alarms(faults, incidents)
    print("\n".join(as_table(found)) if found else "No fault was injected into this platform.")
    said = [f"{incident.alarm} at {incident.opened_at}" for incident in wrong]
    print("\n  ".join([f"\n{len(wrong)} incidents without a fault", *said]))
    keep(args.file, [*found, {"id": stream, "incidents_without_a_fault": said}])


if __name__ == "__main__":
    main()
