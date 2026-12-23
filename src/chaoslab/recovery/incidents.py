"""What went wrong so far, and what became of it. Everything is kept in PostgreSQL.

    python -m chaoslab.recovery.incidents                                  list them
    python -m chaoslab.recovery.incidents decide 3 "use simple rules"      decide yourself what to do
"""

import argparse
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
from typing import NamedTuple

import psycopg
from psycopg import sql
from psycopg.rows import class_row, dict_row
from psycopg.types.json import Jsonb

from chaoslab import settings
from chaoslab.recovery.policy import AUTOMATIC
from chaoslab.serving.releases import RELEASE_LIMIT, connect
from chaoslab.serving.tables import create_tables

# After a stop of the platform, the last numbers may no longer be true. The monitor measures every five
# seconds.
STALE_AFTER = timedelta(minutes=1)

NEEDS_A_HUMAN = "needs a human"
A_HUMAN = "a human"  # who has decided


class Round(NamedTuple):
    """What the monitor measured at one moment."""

    id: int
    at: datetime  # simulated
    numbers: dict


class Incident(NamedTuple):
    id: int
    alarm: str
    subject: str  # the model version, if it is about one
    round_id: int
    opened_at: datetime
    cause: str | None
    action: str | None
    evidence: list | None
    decided_by: str | None
    acted_at: datetime | None
    eased_at: datetime | None  # when the harm stopped
    outcome: str | None
    note: str
    quiet_since: datetime | None
    closed_at: datetime | None
    retraining: dict
    opened_really: datetime
    decided_really: datetime | None

    @property
    def name(self) -> str:
        """Stands in the release log, so it is always clear who made a release."""
        return f"incident {self.id}"

    @property
    def state(self) -> str:
        if self.closed_at:
            return self.outcome
        if self.outcome == "human":
            return NEEDS_A_HUMAN
        if self.outcome:
            return f"{self.outcome}, still watching"
        if self.acted_at:
            return "checking whether it helped"
        if self.action == "retrain":
            return self.retraining.get("state", "waiting for labels")
        return "deciding"


class Incidents:
    def __init__(self, url: str) -> None:
        self._connection = connect(url, RELEASE_LIMIT)
        self._connection.autocommit = True
        create_tables(self._connection)

    def newest_round(self) -> Round | None:
        with self._connection.cursor(row_factory=class_row(Round)) as cursor:
            return cursor.execute(
                "SELECT id, at, numbers FROM measurements"
                " WHERE id = (SELECT max(id) FROM measurements) AND measured_at > now() - %s", [STALE_AFTER],
            ).fetchone()

    def clock(self) -> datetime:
        """The simulated time of the newest round, however old that is."""
        return self._connection.execute("SELECT max(at) FROM measurements").fetchone()[0]

    def round(self, number: int) -> Round:
        with self._connection.cursor(row_factory=class_row(Round)) as cursor:
            return cursor.execute("SELECT id, at, numbers FROM measurements WHERE id = %s", [number]).fetchone()

    def rounds(self, first: datetime, last: datetime) -> list[Round]:
        """All of a stretch of simulated time, whether or not anyone has looked at them."""
        with self._connection.cursor(row_factory=class_row(Round)) as cursor:
            return cursor.execute(
                "SELECT id, at, numbers FROM measurements WHERE at BETWEEN %s AND %s ORDER BY id", [first, last]
            ).fetchall()

    def all(self, only_open: bool = False) -> list[Incident]:
        """Oldest first."""
        which = "WHERE closed_at IS NULL" if only_open else ""
        with self._connection.cursor(row_factory=class_row(Incident)) as cursor:
            return cursor.execute(f"SELECT * FROM incidents {which} ORDER BY id").fetchall()

    def open(self, alarm: str, subject: str, now: Round) -> None:
        """If another program has just opened the same one, that one is enough."""
        self._connection.execute(
            "INSERT INTO incidents (alarm, subject, round_id, opened_at) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (alarm, subject) WHERE closed_at IS NULL DO NOTHING",
            [alarm, subject, now.id, now.at],
        )

    def change(self, number: int, **values) -> Incident:
        values = {name: Jsonb(v) if isinstance(v, (dict, list)) else v for name, v in values.items()}
        assignments = [
            sql.SQL("{} = {}").format(sql.Identifier(name), sql.Placeholder(name)) for name in values
        ]
        if "decided_by" in values:  # by the same clock as opened_really
            assignments.append(sql.SQL("decided_really = now()"))
        with self._connection.cursor(row_factory=class_row(Incident)) as cursor:
            return cursor.execute(
                sql.SQL("UPDATE incidents SET {} WHERE id = {} RETURNING *").format(
                    sql.SQL(", ").join(assignments), number),
                values,
            ).fetchone()

    def claim(self, number: int, retraining: dict) -> bool:
        """Say that a new model is about to be released. Fails if there is no reason for it any more."""
        return self._connection.execute(
            "UPDATE incidents SET retraining = %s"
            " WHERE id = %s AND action = 'retrain'"
            " AND closed_at IS NULL AND quiet_since IS NULL AND acted_at IS NULL",
            [Jsonb(retraining), number],
        ).rowcount == 1

    @contextmanager
    def only_one(self) -> Iterator[bool]:
        """Whether nobody else is training right now. If this program dies, PostgreSQL ends the lock."""
        [alone] = self._connection.execute("SELECT pg_try_advisory_lock(2)").fetchone()
        try:
            yield alone
        finally:
            if alone and not self._connection.closed:
                self._connection.execute("SELECT pg_advisory_unlock(2)")

    def close(self) -> None:
        self._connection.close()

    def investigation(self, number: int) -> dict | None:
        """The first answer of an AI about this incident, whatever it is worth."""
        with self._connection.cursor(row_factory=dict_row) as cursor:
            return cursor.execute(
                "SELECT * FROM investigations WHERE incident_id = %s ORDER BY made_at LIMIT 1", [number]
            ).fetchone()

    def waited_for(self, number: int) -> float:
        """Real seconds since the incident was opened."""
        return self._connection.execute(
            "SELECT extract(epoch FROM now() - opened_really)::float FROM incidents WHERE id = %s", [number]
        ).fetchone()[0]

    def answered_by_rules(self, after: datetime) -> tuple[datetime | None, int, int]:
        """Since when simple rules have answered broken purchases, and how many since then were answered
        and how many were not."""
        return self._connection.execute(
            "WITH broken AS (SELECT sent_at, rule IS NOT NULL AS answered FROM rejected_events"
            "   WHERE reason = 'invalid' AND sent_at > %s),"
            " first AS (SELECT min(sent_at) AS at FROM broken WHERE answered)"
            " SELECT (SELECT at FROM first), count(*) FILTER (WHERE answered),"
            " count(*) FILTER (WHERE NOT answered)"
            " FROM broken WHERE sent_at >= (SELECT at FROM first) OR (SELECT at FROM first) IS NULL",
            [after],
        ).fetchone()


def decide(incidents: Incidents, number: int, action: str) -> None:
    """A human chooses what to do. The recovery program then does it, and checks whether it helped."""
    incident = next((i for i in incidents.all(only_open=True) if i.id == number), None)
    if incident is None:
        raise ValueError(f"There is no open incident {number}")
    if action not in AUTOMATIC.values():
        raise ValueError(f"It can only do one of these: {', '.join(sorted(set(AUTOMATIC.values())))}")
    if action == "roll back" and not incident.subject:
        raise ValueError("This incident is not about a version, so there is nothing to roll back")
    if incident.action == "retrain" and incident.retraining.get("state") == "releasing":
        raise ValueError("A new model is just being released. Try again in a few minutes")
    incidents.change(
        number, action=action, decided_by=A_HUMAN, outcome=None, acted_at=None, eased_at=None, note="",
        retraining={},
    )


def describe(incident: Incident) -> str:
    """One line for people."""
    what = f"{incident.alarm} {incident.subject}".strip()
    took = f" after {how_long(incident.eased_at - incident.opened_at)}" if incident.eased_at else ""
    still = f", closed {incident.closed_at:%m-%d %H:%M}" if incident.closed_at else ", still open"
    notes = [incident.note] if incident.note else []
    if incident.state == "waiting for labels" and "frauds" in incident.retraining:
        notes.append("{frauds} of {needed} frauds".format(**incident.retraining))
    note = f" ({', '.join(notes)})" if notes else ""
    return (f"{incident.id:3}  {incident.opened_at:%Y-%m-%d %H:%M}  {what:18}  {incident.cause or '?':13}"
            f"  {incident.action or '?':16}  {incident.outcome or incident.state}{took}{still}{note}")


def how_long(duration: timedelta) -> str:
    hours = duration.total_seconds() / 3600
    return f"{hours:.0f} h" if hours < 48 else f"{hours / 24:.0f} days"


def main() -> None:
    parser = argparse.ArgumentParser(description="What went wrong so far, and what became of it.")
    commands = parser.add_subparsers(dest="command")
    command = commands.add_parser("decide", help="choose yourself what to do about an open incident")
    command.add_argument("number", type=int)
    command.add_argument("action", help=", ".join(sorted(set(AUTOMATIC.values()))))
    args = parser.parse_args()
    try:
        incidents = Incidents(settings.DATABASE_URL)
        if args.command == "decide":
            decide(incidents, args.number, args.action)
    except psycopg.OperationalError as problem:
        sys.exit(f"PostgreSQL is not reachable: {problem}")
    except ValueError as problem:
        sys.exit(str(problem))
    found = incidents.all()
    print("\n".join(map(describe, found)) or "Nothing has gone wrong so far.")
    if any(incident.state == NEEDS_A_HUMAN for incident in found):
        print("\nSomeone has to look at those that say 'human' and are still open.")


if __name__ == "__main__":
    main()
