"""One incident as it looked when its alarm was raised, with everything the investigator may know.

Nothing that came later is in here, and nothing that gives the answer away: neither the log of the injected
faults nor a new version's test score nor what the rules said about it. A case can be stored in a file. So the same
incident can be investigated again and again, without the platform.
"""

from datetime import datetime, timedelta
from typing import Annotated

import psycopg
from psycopg.rows import dict_row
from pydantic import BaseModel, BeforeValidator

from chaoslab.serving.releases import RELEASE_LIMIT, connect

LOOK_BACK = timedelta(days=10)


def _with_time(entry: dict) -> dict:
    """In a file, the time is only text."""
    at = entry["at"]
    return {**entry, "at": datetime.fromisoformat(at) if isinstance(at, str) else at}


Entry = Annotated[dict, BeforeValidator(_with_time)]


class Case(BaseModel):
    alarm: str
    subject: str  # the model version, if it is about one
    at: datetime  # simulated, like all times in here
    rounds: list[tuple[datetime, dict]]  # what the monitor measured, oldest first
    releases: list[Entry]
    set_aside: list[Entry]  # what the worker wrote about purchases it could not accept, counted by the hour
    earlier: list[Entry]  # incidents before this one, without their causes


def read_only(url: str) -> psycopg.Connection:
    """PostgreSQL itself refuses every change on this connection."""
    connection = connect(url, RELEASE_LIMIT)
    connection.read_only = True
    connection.row_factory = dict_row
    return connection


def load(url: str, incident: int) -> Case:
    with read_only(url) as connection:
        found = connection.execute(
            "SELECT alarm, subject, round_id, at, measured_at FROM incidents JOIN measurements ON measurements.id = round_id"
            " WHERE incidents.id = %s", [incident],
        ).fetchone()
        span = {"first": found["at"] - LOOK_BACK, "last": found["at"], "really": found["measured_at"],
                "id": incident, "round": found["round_id"]}
        # When the replay stops, the simulated time stands still. So the times alone do not tell what was known.
        rounds = connection.execute(
            "SELECT at, numbers FROM measurements WHERE at >= %(first)s AND id <= %(round)s ORDER BY id", span
        ).fetchall()
        # Releases only know the real time. The round before each one tells the simulated time.
        releases = connection.execute(
            "SELECT id AS release, (SELECT max(at) FROM measurements WHERE measured_at <= made_at) AS at, action,"
            " version, champion, canary AS \"on trial\", share, reason"
            " FROM releases WHERE made_at <= %(really)s ORDER BY id", span,
        ).fetchall()
        set_aside = connection.execute(
            "SELECT date_trunc('hour', sent_at) AS at, detail AS message, count(*) AS count FROM rejected_events"
            " WHERE sent_at BETWEEN %(first)s AND %(last)s AND rejected_at <= %(really)s GROUP BY 1, 2 ORDER BY 1, 2", span,
        ).fetchall()
        earlier = connection.execute(
            "SELECT id AS incident, opened_at AS at, alarm, subject FROM incidents"
            " WHERE id < %(id)s AND opened_at <= %(last)s ORDER BY id", span,
        ).fetchall()
    return Case(
        alarm=found["alarm"], subject=found["subject"], at=found["at"],
        rounds=[(entry["at"], entry["numbers"]) for entry in rounds],
        releases=releases, set_aside=set_aside, earlier=earlier,
    )
