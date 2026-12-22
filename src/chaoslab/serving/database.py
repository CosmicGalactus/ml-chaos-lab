"""Predictions in PostgreSQL, and the true labels that follow a week later."""

import itertools
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import NamedTuple

import pandas as pd
from psycopg.types.json import Jsonb

from chaoslab.features.card import FEATURES
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.releases import (
    WORKER_LIMIT,
    Release,
    connect,
    history,
    load_model,
    newest,
)
from chaoslab.serving.schema import Label
from chaoslab.stream import StalePositionError

SCHEMA = """
-- Every version the platform ever ran, so that it can go back to one without MLflow.
CREATE TABLE IF NOT EXISTS models (
    version         text PRIMARY KEY,
    info            jsonb NOT NULL,
    reference       jsonb NOT NULL,
    model           bytea NOT NULL,
    stored_at       timestamptz NOT NULL DEFAULT now()
);

-- What runs, and what ran before. The newest row counts, and rows are never changed.
CREATE TABLE IF NOT EXISTS releases (
    id              integer PRIMARY KEY,
    action          text NOT NULL CHECK (action IN ('start', 'canary', 'promote', 'rollback')),
    version         text NOT NULL,    -- no foreign key: a version can be refused before it arrives
    champion        text NOT NULL REFERENCES models,
    canary          text REFERENCES models CHECK (canary <> champion),
    share           double precision NOT NULL CHECK (share BETWEEN 0 AND 0.5),
    reason          text NOT NULL,
    made_at         timestamptz NOT NULL DEFAULT clock_timestamp(),
    CHECK (canary IS NOT NULL OR share = 0)
);

CREATE TABLE IF NOT EXISTS predictions (
    txn_id          text PRIMARY KEY,
    card            text NOT NULL,
    event_time      timestamp NOT NULL,    -- simulated clock, so it has no time zone
    features        jsonb NOT NULL,        -- what the model saw; the list varies by version
    score           double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    alert           boolean NOT NULL,
    model_version   text NOT NULL,         -- whose answer counted
    shadow_version  text,                  -- the other version, while one is on trial
    shadow_score    double precision CHECK (shadow_score BETWEEN 0 AND 1),    -- empty: it failed
    shadow_alert    boolean,
    release_id      integer NOT NULL REFERENCES releases,
    kafka_partition integer NOT NULL,
    kafka_offset    bigint NOT NULL,
    -- Real clock. Not now(), which is the start of the transaction and may be before the release.
    scored_at       timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (kafka_partition, kafka_offset)    -- one message, at most one prediction
);
CREATE INDEX IF NOT EXISTS predictions_event_time ON predictions (event_time);
CREATE INDEX IF NOT EXISTS predictions_release ON predictions (release_id);

-- No foreign key: a purchase that was set aside has no prediction, but it still gets its label.
CREATE TABLE IF NOT EXISTS labels (
    txn_id          text PRIMARY KEY,
    is_fraud        boolean NOT NULL,
    known_at        timestamp NOT NULL,    -- simulated clock
    received_at     timestamptz NOT NULL DEFAULT now()    -- real clock
);
CREATE INDEX IF NOT EXISTS labels_known_at ON labels (known_at);

-- How far the labels have been read. Kept here so that it is saved, or lost, together with them.
CREATE TABLE IF NOT EXISTS label_positions (
    kafka_partition integer PRIMARY KEY,
    kafka_offset    bigint NOT NULL
);

CREATE TABLE IF NOT EXISTS rejected_events (
    kafka_partition integer NOT NULL,
    kafka_offset    bigint NOT NULL,
    reason          text NOT NULL CHECK (reason IN ('invalid', 'out_of_order')),
    detail          text NOT NULL,
    payload         bytea NOT NULL,    -- raw bytes, because a broken event may not be text
    rejected_at     timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (kafka_partition, kafka_offset)
);
"""


# Who answered a purchase and how, for everything that measures the models.
ANSWER = [
    "score", "alert", "model_version", "shadow_version", "shadow_score", "shadow_alert", "release_id",
]


class Prediction(NamedTuple):
    txn_id: str
    card: str
    event_time: datetime
    features: dict
    score: float
    alert: bool
    model_version: str
    shadow_version: str | None
    shadow_score: float | None
    shadow_alert: bool | None
    release_id: int
    kafka_partition: int
    kafka_offset: int


class Rejection(NamedTuple):
    kafka_partition: int
    kafka_offset: int
    reason: str
    detail: str
    payload: bytes


class Database:
    def __init__(self, url: str, limit: str = WORKER_LIMIT) -> None:
        self._connection = connect(url, limit)
        self._connection.autocommit = True
        with self._connection.transaction():
            # Several programs may start at once, and creating the same table twice fails.
            self._connection.execute("SELECT pg_advisory_xact_lock(1)")
            self._connection.execute(SCHEMA)

    @contextmanager
    def batch(self) -> Iterator[Release]:
        """One transaction from reading the release to storing the answers that it gave.

        Several workers can do this at once, but no release can happen meanwhile.
        """
        with self._connection.transaction():
            self._connection.execute("LOCK TABLE releases IN SHARE MODE")
            yield newest(self._connection)

    @contextmanager
    def snapshot(self) -> Iterator[Release | None]:
        """Everything read inside belongs to the same moment, whatever others store meanwhile."""
        with self._connection.transaction():
            self._connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
            yield newest(self._connection)

    def model(self, version: str) -> Bundle:
        return load_model(self._connection, version)

    def facts(self, version: str) -> tuple[dict, dict]:
        """A version's facts and its normal data, without the model itself."""
        query = "SELECT info, reference FROM models WHERE version = %s"
        return self._connection.execute(query, [version]).fetchone()

    def releases(self) -> list[Release]:
        return history(self._connection)

    def find(self, txn_ids: list[str]) -> dict[str, tuple[int, int]]:
        """Which of these are already stored, and which (partition, offset) each came from."""
        rows = self._connection.execute(
            "SELECT txn_id, kafka_partition, kafka_offset FROM predictions WHERE txn_id = ANY(%s)",
            [txn_ids],
        )
        return {txn_id: (partition, offset) for txn_id, partition, offset in rows}

    def save(self, predictions: list[Prediction], rejections: list[Rejection]) -> None:
        """Store a batch: all of it or nothing. Rows that already exist stay as they are."""
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.executemany(
                f"INSERT INTO predictions ({', '.join(Prediction._fields)})"
                f" VALUES ({', '.join(['%s'] * len(Prediction._fields))})"
                " ON CONFLICT (txn_id) DO NOTHING",
                [p._replace(features=_json(p.features)) for p in predictions],
            )
            cursor.executemany(
                f"INSERT INTO rejected_events ({', '.join(Rejection._fields)})"
                " VALUES (%s, %s, %s, %s, %s)"
                " ON CONFLICT (kafka_partition, kafka_offset) DO NOTHING",
                rejections,
            )

    def save_labels(
        self,
        labels: list[Label],
        after: dict[int, int | None] | None = None,
        until: dict[int, int] | None = None,
    ) -> Counter:
        """Store labels and how far they reach, per partition: all of it or nothing.

        `after` and `until` are the last offsets before this batch and in it. The last label for a
        purchase wins, because banks correct their mistakes. So if the replay restarts and sends an
        old label again, it undoes a correction made in those last moments, and is counted as one.
        Returns how many were new, corrected or duplicates.
        """
        after, until, outcomes, changed = after or {}, until or {}, Counter(), {}
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.execute("SELECT * FROM label_positions FOR UPDATE")
            stored = dict(cursor.fetchall())
            if any(stored.get(partition) != offset for partition, offset in after.items()):
                raise StalePositionError(f"This batch follows {after}, but {stored} is stored")

            cursor.execute(
                "SELECT txn_id, is_fraud, known_at FROM labels WHERE txn_id = ANY(%s)",
                [[label.txn_id for label in labels]],
            )
            known = {txn_id: tuple(rest) for txn_id, *rest in cursor}
            for txn_id, *rest in ((label.txn_id, label.is_fraud, label.ts) for label in labels):
                before, now = known.get(txn_id), tuple(rest)
                if before == now:
                    outcomes["duplicate"] += 1
                else:
                    outcomes["corrected" if before else "new"] += 1
                    known[txn_id] = changed[txn_id] = now
            cursor.executemany(
                "INSERT INTO labels (txn_id, is_fraud, known_at) VALUES (%s, %s, %s)"
                " ON CONFLICT (txn_id) DO UPDATE"
                " SET is_fraud = EXCLUDED.is_fraud, known_at = EXCLUDED.known_at",
                [(txn_id, *rest) for txn_id, rest in changed.items()],
            )
            cursor.executemany(
                "INSERT INTO label_positions VALUES (%s, %s) ON CONFLICT (kafka_partition)"
                " DO UPDATE SET kafka_offset = EXCLUDED.kafka_offset",
                list(until.items()),
            )
        return outcomes

    def label_position(self, partition: int) -> int | None:
        """The offset of the last label stored from this partition, if there is one."""
        row = self._connection.execute(
            "SELECT kafka_offset FROM label_positions WHERE kafka_partition = %s", [partition]
        ).fetchone()
        return row and row[0]

    def scored(self, after: datetime, until: datetime) -> pd.DataFrame:
        """What the model saw and answered in a stretch of simulated time, one column per input.

        It is read in pieces. A whole week as Python objects would take four times the memory.
        """
        plain, pieces = ["event_time", *ANSWER], []
        with self._connection.cursor() as cursor:
            rows = cursor.stream(
                f"SELECT {', '.join(plain)}, features FROM predictions"
                " WHERE event_time > %s AND event_time <= %s",
                [after, until], size=1_000,
            )
            for piece in itertools.batched(rows, 10_000):
                inputs = pd.DataFrame([row[-1] for row in piece], columns=FEATURES)
                answers = pd.DataFrame([row[:-1] for row in piece], columns=plain)
                pieces.append(answers.join(inputs))
        if not pieces:
            return pd.DataFrame(columns=[*plain, *FEATURES])
        return pd.concat(pieces, ignore_index=True)

    def labelled(self, after: datetime, until: datetime) -> pd.DataFrame:
        """Purchases whose label became known in that time, whether they were scored or not."""
        return self._table(
            f"SELECT is_fraud, known_at, event_time, {', '.join(ANSWER)}"
            " FROM labels LEFT JOIN predictions USING (txn_id)"
            " WHERE known_at > %s AND known_at <= %s",
            [after, until],
        )

    def count_unlabelled(
        self, after: datetime, until: datetime, known_after: datetime, known_until: datetime
    ) -> int:
        """Purchases from a stretch of simulated time without a label that became known in another.

        So a label with a wrong time counts as missing, because `labelled` would not find it.
        """
        [count] = self._connection.execute(
            "SELECT count(*) FROM predictions LEFT JOIN labels ON labels.txn_id = predictions.txn_id"
            " AND known_at > %s AND known_at <= %s"
            " WHERE event_time > %s AND event_time <= %s AND labels.txn_id IS NULL",
            [known_after, known_until, after, until],
        ).fetchone()
        return count

    def _table(self, query: str, values) -> pd.DataFrame:
        cursor = self._connection.execute(query, values)
        return pd.DataFrame(cursor.fetchall(), columns=[column.name for column in cursor.description])


def _json(features: dict) -> Jsonb:
    # NaN marks "no earlier purchase", and JSON has no NaN.
    return Jsonb({
        name: None if isinstance(value, float) and math.isnan(value) else value
        for name, value in features.items()
    })
