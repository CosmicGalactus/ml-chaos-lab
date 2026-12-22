"""Predictions in PostgreSQL, and the true labels that follow a week later."""

import itertools
import math
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timedelta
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
from chaoslab.serving.tables import create_tables
from chaoslab.stream import StalePositionError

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
    sent_at: datetime | None = None
    txn_id: str | None = None
    alert: bool | None = None
    rule: str | None = None


class Database:
    def __init__(self, url: str, limit: str = WORKER_LIMIT) -> None:
        self._connection = connect(url, limit)
        self._connection.autocommit = True
        create_tables(self._connection)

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

    def emergency(self) -> bool:
        """Whether simple rules shall answer the purchases that no model can score.

        The open incident is the switch, so there is nothing else to keep in step with it.
        """
        return self._connection.execute(
            "SELECT EXISTS (SELECT FROM incidents WHERE action = 'use simple rules'"
            " AND acted_at IS NOT NULL AND closed_at IS NULL)"
        ).fetchone()[0]

    def find(self, txn_ids: list[str]) -> dict[str, tuple[int, int]]:
        """Which of these are already stored, and which (partition, offset) each came from."""
        rows = self._connection.execute(
            "SELECT txn_id, kafka_partition, kafka_offset FROM predictions WHERE txn_id = ANY(%s)",
            [txn_ids],
        )
        return {txn_id: (partition, offset) for txn_id, partition, offset in rows}

    def alerts(self, cards: list[str], after: datetime, until: datetime) -> dict[str, list[datetime]]:
        """When a model raised an alert on these cards."""
        rows = self._connection.execute(
            "SELECT card, event_time FROM predictions"
            " WHERE alert AND card = ANY(%s) AND event_time >= %s AND event_time <= %s",
            [cards, after, until],
        )
        found = {}
        for card, at in rows:
            found.setdefault(card, []).append(at)
        return found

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
                f" VALUES ({', '.join(['%s'] * len(Rejection._fields))})"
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
        """What the model saw and answered in a stretch of simulated time, one column per input."""
        plain = ["event_time", *ANSWER]
        return self._with_inputs(
            plain, f"SELECT {', '.join(plain)}, features FROM predictions"
            " WHERE event_time > %s AND event_time <= %s", [after, until],
        )

    def labelled_purchases(self) -> pd.DataFrame:
        """Everything that a model could learn from so far, in order of time."""
        found = self._with_inputs(
            ["ts", "card", "is_fraud"], "SELECT event_time, card, is_fraud::integer, features"
            " FROM predictions JOIN labels USING (txn_id) ORDER BY event_time, txn_id", [],
        )
        return found.astype({name: float for name in FEATURES if name != "category"})

    def labelled_frauds(self, after: datetime) -> int:
        """Among the purchases after this moment that a model has scored."""
        query = "SELECT count(*) FROM predictions JOIN labels USING (txn_id) WHERE is_fraud AND event_time > %s"
        return self._connection.execute(query, [after]).fetchone()[0]

    def _with_inputs(self, plain: list[str], query: str, values: list) -> pd.DataFrame:
        """The last column of the query holds the inputs. It is read in pieces, because a whole week as
        Python objects would take four times the memory."""
        pieces = []
        with self._connection.cursor() as cursor:
            rows = cursor.stream(query, values, size=1_000)
            for piece in itertools.batched(rows, 10_000):
                inputs = pd.DataFrame([row[-1] for row in piece], columns=FEATURES)
                answers = pd.DataFrame([row[:-1] for row in piece], columns=plain)
                pieces.append(answers.join(inputs))
        if not pieces:
            return pd.DataFrame(columns=[*plain, *FEATURES])
        return pd.concat(pieces, ignore_index=True)

    def labelled(self, after: datetime, until: datetime) -> pd.DataFrame:
        """Purchases whose label became known in that time, whether they were scored or not.

        `rule_alert` is the answer of the simple rules, if a purchase was set aside and they had one.
        """
        return self._table(
            f"SELECT labels.is_fraud, known_at, event_time, {', '.join(ANSWER)}, rule_alert"
            " FROM labels LEFT JOIN predictions USING (txn_id) LEFT JOIN ("
            "   SELECT txn_id, bool_or(alert) AS rule_alert FROM rejected_events"
            "   WHERE alert IS NOT NULL GROUP BY txn_id) AS rules USING (txn_id)"
            " WHERE known_at > %s AND known_at <= %s",
            [after, until],
        )

    def processed(self, now: datetime, window: timedelta) -> tuple[datetime | None, dict[str, int]]:
        """The newest purchase that a worker has handled, and who answered the messages just before it.

        The window ends there and not at the clock. Otherwise, a worker that is behind would look like
        a time without broken purchases.
        """
        newest, *counts = self._connection.execute(
            "WITH newest AS (SELECT greatest("
            "  (SELECT max(event_time) FROM predictions WHERE event_time <= %(now)s),"
            "  (SELECT max(sent_at) FROM rejected_events WHERE sent_at <= %(now)s)) AS at),"
            " broken AS (SELECT alert FROM rejected_events, newest"
            "  WHERE reason = 'invalid' AND sent_at > at - %(window)s AND sent_at <= at)"
            " SELECT at, (SELECT count(*) FROM predictions WHERE event_time > at - %(window)s AND event_time <= at),"
            " (SELECT count(alert) FROM broken), (SELECT count(*) - count(alert) FROM broken)"
            " FROM newest", {"now": now, "window": window},
        ).fetchone()
        return newest, dict(zip(("a model", "simple rules", "nobody"), counts, strict=True))

    def save_round(self, at: datetime, numbers: dict) -> None:
        self._connection.execute(
            "INSERT INTO measurements (at, numbers) VALUES (%s, %s)", [at, Jsonb(numbers)]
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
