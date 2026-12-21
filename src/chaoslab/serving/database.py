"""Predictions in PostgreSQL. In week 4 the true labels will be joined to them."""

import math
from datetime import datetime
from typing import NamedTuple

import psycopg
from psycopg.types.json import Jsonb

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


def _json(features: dict) -> Jsonb:
    # NaN marks "no earlier purchase", and JSON has no NaN.
    return Jsonb({
        name: None if isinstance(value, float) and math.isnan(value) else value
        for name, value in features.items()
    })
