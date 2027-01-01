"""Non-mutating compatibility check shared by migration and collector readiness."""

import psycopg

COMMON = {
    "project": "text",
    "environment": "text",
    "event_id": "text",
    "received_at": "timestamp with time zone",
    "payload": "jsonb",
}
IDENTITY = ["project", "environment", "event_id"]
TABLES = {
    "predictions": (
        COMMON | {"model_version": "text", "occurred_at": "timestamp with time zone"},
        IDENTITY,
    ),
    "label_revisions": (
        COMMON | {"revision": "integer", "observed_at": "timestamp with time zone"},
        [*IDENTITY, "revision"],
    ),
}


class IncompatibleSchema(psycopg.OperationalError):
    """The existing database cannot safely serve v1 writes."""


def check_schema(db):
    for table, (columns, key) in TABLES.items():
        relation = f"external_v1.{table}"
        rows = db.execute(
            """
            SELECT attname, format_type(atttypid, atttypmod), attnotnull,
                   atthasdef OR attidentity <> ''
            FROM pg_attribute
            WHERE attrelid = to_regclass(%s) AND attnum > 0 AND NOT attisdropped
        """,
            (relation,),
        ).fetchall()
        required = {name: kind for name, kind, mandatory, _ in rows if mandatory}
        extra_required = any(
            name not in columns and mandatory and not default
            for name, _, mandatory, default in rows
        )
        primary = db.execute(
            """
            SELECT a.attname
            FROM pg_constraint c
            CROSS JOIN LATERAL unnest(c.conkey) WITH ORDINALITY AS k(num, pos)
            JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = k.num
            WHERE c.conrelid = to_regclass(%s) AND c.contype = 'p'
            ORDER BY k.pos
        """,
            (relation,),
        ).fetchall()
        if (
            not columns.items() <= required.items()
            or extra_required
            or [row[0] for row in primary] != key
        ):
            raise IncompatibleSchema(f"incompatible v1 table: {relation}")
