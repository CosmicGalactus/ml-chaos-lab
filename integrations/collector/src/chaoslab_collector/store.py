"""Explicit transactions and immutable inserts. No simulator tables or connections."""

from datetime import UTC, datetime

import psycopg
from chaoslab_contracts import LabelEvent, PredictionEvent
from psycopg import sql
from psycopg.types.json import Jsonb

from .config import Project
from .schema import IncompatibleSchema, check_schema

type Record = PredictionEvent | LabelEvent
MAX_WINDOW_ROWS = 50_000


class WindowTooLarge(ValueError):
    pass


def connect(dsn: str):
    return psycopg.connect(
        dsn, connect_timeout=4, options="-c statement_timeout=5000 -c timezone=UTC"
    )


def ready(db):
    check_schema(db)
    permissions = db.execute("""
        SELECT has_table_privilege('external_v1.predictions','SELECT')
           AND has_table_privilege('external_v1.predictions','INSERT')
           AND has_table_privilege('external_v1.label_revisions','SELECT')
           AND has_table_privilege('external_v1.label_revisions','INSERT')
    """).fetchone()[0]
    if not permissions:
        raise IncompatibleSchema("collector requires read and insert access")


def insert(db, event: Record) -> int:
    """A separate read after ON CONFLICT can see a concurrently committed row."""
    key = (event.project, event.environment, event.event_id)
    payload = Jsonb(event.model_dump(mode="json"))
    if isinstance(event, PredictionEvent):
        created = db.execute(
            "INSERT INTO external_v1.predictions "
            "(project, environment, event_id, model_version, occurred_at, received_at, payload) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING 1",
            (*key, event.model_version, event.occurred_at, datetime.now(UTC), payload),
        )
        check = (
            "SELECT payload = %s FROM external_v1.predictions "
            "WHERE project=%s AND environment=%s AND event_id=%s"
        )
    else:
        key = (*key, event.revision)
        created = db.execute(
            "INSERT INTO external_v1.label_revisions "
            "(project, environment, event_id, revision, observed_at, received_at, payload) "
            "VALUES (%s,%s,%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING 1",
            (*key, event.observed_at, datetime.now(UTC), payload),
        )
        check = (
            "SELECT payload = %s FROM external_v1.label_revisions "
            "WHERE project=%s AND environment=%s AND event_id=%s AND revision=%s"
        )
    if created.fetchone():
        return 201
    return 200 if db.execute(check, (payload, *key)).fetchone()[0] else 409


def write(db, items: dict[int, Record]) -> dict[int, int]:
    # A fixed lock order keeps overlapping batches from waiting on each other in reverse order.
    def order(index):
        item = items[index]
        return item.event_id, getattr(item, "revision", 0)

    return {i: insert(db, items[i]) for i in sorted(items, key=order)}


def window(dsn: str, project: Project, version: str, start: datetime, end: datetime, at: datetime):
    # Own the transaction so isolation is set before the first query.
    with connect(dsn) as db:
        return _snapshot(db, project, version, start, end, at)


def _snapshot(db, project, version, start, end, at):
    db.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    args = {
        "project": project.project,
        "env": project.environment,
        "version": version,
        "start": start,
        "end": end,
        "at": at,
        "limit": MAX_WINDOW_ROWS,
    }
    # Check overflow in the same snapshot before building any JSON or joining labels.
    scope = sql.SQL("""
        WHERE p.project=%(project)s AND p.environment=%(env)s AND p.model_version=%(version)s
          AND p.occurred_at >= %(start)s AND p.occurred_at < %(end)s
          AND p.received_at <= %(at)s AND p.occurred_at <= %(at)s
    """)
    overflow = db.execute(
        sql.SQL("SELECT 1 FROM external_v1.predictions p {} LIMIT 1 OFFSET %(limit)s").format(
            scope
        ),
        args,
    ).fetchone()
    if overflow:
        raise WindowTooLarge
    rows = db.execute(
        sql.SQL("""
        SELECT p.occurred_at, jsonb_build_object(
            'predicted_class', p.payload->'predicted_class', 'score', p.payload->'score',
            'latency_ms', p.payload->'latency_ms',
            'features', ARRAY(SELECT jsonb_object_keys(p.payload->'features'))
        ), l.observed_at, l.payload->>'actual_class'
        FROM external_v1.predictions p
        LEFT JOIN LATERAL (
            SELECT observed_at, payload FROM external_v1.label_revisions l
            WHERE (l.project,l.environment,l.event_id) = (p.project,p.environment,p.event_id)
              AND l.received_at <= %(at)s AND l.observed_at <= %(at)s
            ORDER BY revision DESC LIMIT 1
        ) l ON true
        {}
        LIMIT %(limit)s
        """).format(scope),
        args,
    ).fetchall()
    # Labels have no version. This project-wide count must include matches to any version.
    unmatched = db.execute(
        """
        SELECT count(*) FROM external_v1.label_revisions l
        WHERE l.project=%(project)s AND l.environment=%(env)s
          AND l.observed_at >= %(start)s AND l.observed_at < %(end)s
          AND l.observed_at <= %(at)s AND l.received_at <= %(at)s
          AND NOT EXISTS (
              SELECT FROM external_v1.label_revisions newer
              WHERE (newer.project,newer.environment,newer.event_id) = (l.project,l.environment,l.event_id)
                AND newer.revision > l.revision
                AND newer.received_at <= %(at)s AND newer.observed_at <= %(at)s)
          AND NOT EXISTS (
              SELECT FROM external_v1.predictions p
              WHERE (p.project,p.environment,p.event_id) = (l.project,l.environment,l.event_id)
                AND p.received_at <= %(at)s AND p.occurred_at <= %(at)s)
        """,
        args,
    ).fetchone()[0]
    return rows, unmatched
