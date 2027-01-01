"""Apply the schema explicitly, outside the API process."""

import os
from importlib.resources import files

import psycopg


def migrate(dsn: str, *, grant_writer: bool = False):
    sql = files("chaoslab_collector").joinpath("migrations/001_events.sql").read_text()
    with psycopg.connect(dsn, connect_timeout=5) as db:
        db.execute("SELECT pg_advisory_xact_lock(873261)")
        if db.execute(
            "SELECT to_regclass('public.releases') IS NOT NULL OR "
            "to_regclass('public.predictions') IS NOT NULL"
        ).fetchone()[0]:
            raise ValueError("use a dedicated external database")
        if not db.execute("SELECT to_regnamespace('external_v1')").fetchone()[0]:
            db.execute(sql)
        db.execute("SELECT payload FROM external_v1.predictions LIMIT 0")
        db.execute("SELECT payload FROM external_v1.label_revisions LIMIT 0")

        if grant_writer:
            db.execute("GRANT USAGE ON SCHEMA external_v1 TO external_writer")
            db.execute(
                "GRANT SELECT, INSERT ON external_v1.predictions, "
                "external_v1.label_revisions TO external_writer"
            )


if __name__ == "__main__":
    migrate(
        os.environ["EXTERNAL_DATABASE_URL"],
        grant_writer=os.getenv("EXTERNAL_GRANT_WRITER") == "yes",
    )
