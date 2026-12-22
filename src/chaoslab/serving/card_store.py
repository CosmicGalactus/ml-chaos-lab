"""Card history in Redis. The stream worker writes it; the API only reads it.

Having one writer is what makes this safe without locks: Kafka sends every purchase on a card
to the same partition, so one worker sees them all, in order.
"""

import json
from collections.abc import Iterable
from pathlib import Path

import redis

from chaoslab.features.card import CardHistory
from chaoslab.serving.bundle import data_id
from chaoslab.stream import StalePositionError

READY = "cards:ready"


class HistoryNotReadyError(RuntimeError):
    """Nobody has loaded the starting history yet, so every card would look brand new."""


class DifferentDataError(RuntimeError):
    """Redis holds history that began from another data file, so the new cards would look new."""


class LoadedHistory(CardHistory):
    """Cards from Redis, which notices if anyone else changes them before they are saved."""

    watching: redis.client.Pipeline | None = None


class CardStore:
    def __init__(self, url: str) -> None:
        self._redis = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)

    def seed(self, path: str | Path) -> bool:
        """Load the starting history, unless Redis already has it. Says whether it did."""
        # MSETNX sets every key or none, so this can never overwrite newer history.
        if self._redis.msetnx({READY: data_id(path), **_as_json(json.loads(Path(path).read_text()))}):
            return True
        if self.data() != data_id(path):
            raise DifferentDataError(
                "Redis holds card history from other data. To start over: docker compose down -v"
            )
        return False

    def data(self) -> str | None:
        """Which dataset the histories began from, see `data_id`."""
        found = self._redis.get(READY)
        return found and found.decode()

    def load(
        self, card_ids: Iterable[str], batch_starts: dict[int, int] | None = None
    ) -> LoadedHistory:
        """Read some cards. The worker also passes the first offset of its batch, per partition.

        Then Redis watches everything that was read until `save`. If anyone else changes one of these
        cards or positions in between, the save fails. So a worker that was paused and replaced can
        never overwrite newer history.
        """
        card_ids, batch_starts = list(dict.fromkeys(card_ids)), batch_starts or {}
        keys = [READY, *map(_position_key, batch_starts), *map(_card_key, card_ids)]
        watching = self._redis.pipeline() if batch_starts else None
        if watching:
            watching.watch(*keys)
        ready, *saved = (watching or self._redis).mget(keys)
        if ready is None:
            raise HistoryNotReadyError("Card history has not been loaded into Redis yet")
        _check_positions(batch_starts, saved)
        saved = saved[len(batch_starts):]
        found = {c: json.loads(state) for c, state in zip(card_ids, saved) if state is not None}
        history = LoadedHistory.from_dict(found)
        history.watching = watching
        return history

    def save(self, history: LoadedHistory, positions: dict[int, int]) -> None:
        """Save card histories and the last stream offset they include, per partition.

        MSET applies all of it at once. After any crash the two still agree, so the worker can
        carry on right after the saved position without missing or repeating a purchase.
        """
        with history.watching or self._redis.pipeline() as pipe:
            pipe.multi()
            pipe.mset({
                **_as_json(history.to_dict()),
                **{_position_key(p): offset for p, offset in positions.items()},
            })
            try:
                pipe.execute()
            except redis.WatchError as error:
                raise StalePositionError("Someone else has changed these cards meanwhile") from error

    def position(self, partition: int) -> int | None:
        """Offset of the last purchase included in the saved histories, if there is one."""
        saved = self._redis.get(_position_key(partition))
        return None if saved is None else int(saved)


def _check_positions(batch_starts: dict[int, int], saved: list[bytes | None]) -> None:
    for (partition, start), position in zip(batch_starts.items(), saved):
        following = 0 if position is None else int(position) + 1
        if start != following:
            raise StalePositionError(
                f"Partition {partition}: the batch starts at {start}, but {following} comes next"
            )


def _card_key(card_id: str) -> str:
    return f"card:{card_id}"


def _position_key(partition: int) -> str:
    return f"position:{partition}"


def _as_json(cards: dict[str, dict]) -> dict[str, str]:
    return {_card_key(card_id): json.dumps(state) for card_id, state in cards.items()}
