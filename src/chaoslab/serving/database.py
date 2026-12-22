"""Predictions in PostgreSQL, and the true labels that follow a week later."""

import math
from datetime import datetime
from typing import NamedTuple

import pandas as pd
import psycopg
from psycopg.types.json import Jsonb

from chaoslab.serving.schema import Label

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    txn_id          text PRIMARY KEY,
    card            text NOT NULL,
    event_time      timestamp NOT NULL,    -- simulated clock, so it has no time zone
    features        jsonb NOT NULL,        -- what the model saw; the list varies by version
    score           double precision NOT NULL CHECK (score BETWEEN 0 AND 1),
    alert           boolean NOT NULL,
    model_version   text NOT NULL,
    kafka_partition integer NOT NULL,
    kafka_offset    bigint NOT NULL,
    scored_at       timestamptz NOT NULL DEFAULT now(),    -- real clock
    UNIQUE (kafka_partition, kafka_offset)    -- one message, at most one prediction
);
CREATE INDEX IF NOT EXISTS predictions_event_time ON predictions (event_time);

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


class Prediction(NamedTuple):
    txn_id: str
    card: str
    event_time: datetime
    features: dict
    score: float
    alert: bool
    model_version: str
    kafka_partition: int
    kafka_offset: int


class Rejection(NamedTuple):
    kafka_partition: int
    kafka_offset: int
    reason: str
    detail: str
    payload: bytes


class Database:
    def __init__(self, url: str) -> None:
        self._connection = psycopg.connect(url, autocommit=True, connect_timeout=5)
        with self._connection.transaction():
            # Several programs may start at once, and creating the same table twice fails.
            self._connection.execute("SELECT pg_advisory_xact_lock(1)")
            self._connection.execute(SCHEMA)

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
                " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (txn_id) DO NOTHING",
                [p._replace(features=_json(p.features)) for p in predictions],
            )
            cursor.executemany(
                f"INSERT INTO rejected_events ({', '.join(Rejection._fields)})"
                " VALUES (%s, %s, %s, %s, %s)"
                " ON CONFLICT (kafka_partition, kafka_offset) DO NOTHING",
                rejections,
            )

    def save_labels(self, labels: list[Label], positions: dict[int, int]) -> None:
        """Store labels and the last offset they include, per partition: all of it or nothing.

        A label that is already known stays as it is.
        """
        with self._connection.transaction(), self._connection.cursor() as cursor:
            cursor.executemany(
                "INSERT INTO labels (txn_id, is_fraud, known_at) VALUES (%s, %s, %s)"
                " ON CONFLICT (txn_id) DO NOTHING",
                [(label.txn_id, label.is_fraud, label.ts) for label in labels],
            )
            cursor.executemany(
                "INSERT INTO label_positions VALUES (%s, %s) ON CONFLICT (kafka_partition)"
                " DO UPDATE SET kafka_offset = EXCLUDED.kafka_offset",
                list(positions.items()),
            )

    def label_position(self, partition: int) -> int | None:
        """The offset of the last label stored from this partition, if there is one."""
        row = self._connection.execute(
            "SELECT kafka_offset FROM label_positions WHERE kafka_partition = %s", [partition]
        ).fetchone()
        return row and row[0]

    def scored(self, after: datetime, until: datetime) -> pd.DataFrame:
        """What the model saw and answered in a stretch of simulated time."""
        return self._table(
            "SELECT event_time, features, score, alert, model_version FROM predictions"
            " WHERE event_time > %s AND event_time <= %s",
            [after, until],
        )

    def labelled(self, after: datetime, until: datetime) -> pd.DataFrame:
        """Purchases whose label became known in that time, whether they were scored or not."""
        return self._table(
            "SELECT is_fraud, event_time, score, alert, model_version"
            " FROM labels LEFT JOIN predictions USING (txn_id)"
            " WHERE known_at > %s AND known_at <= %s",
            [after, until],
        )

    def count_unlabelled(self, after: datetime, until: datetime) -> int:
        """Purchases from a stretch of simulated time whose label has not arrived."""
        [count] = self._connection.execute(
            "SELECT count(*) FROM predictions LEFT JOIN labels USING (txn_id)"
            " WHERE event_time > %s AND event_time <= %s AND labels.txn_id IS NULL",
            [after, until],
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
