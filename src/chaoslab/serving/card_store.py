"""Card history in Redis. The stream worker writes it; the API only reads it.

Having one writer is what makes this safe without locks: Kafka sends every purchase on a card
to the same partition, so one worker sees them all, in order.
"""

import json
from collections.abc import Iterable
from pathlib import Path

import redis

from chaoslab.features.card import CardHistory

READY = "cards:ready"


class HistoryNotReadyError(RuntimeError):
    """Nobody has loaded the starting history yet, so every card would look brand new."""


class CardStore:
    def __init__(self, url: str) -> None:
        self._redis = redis.Redis.from_url(url, socket_timeout=2, socket_connect_timeout=2)

    def seed(self, path: str | Path) -> bool:
        """Load the starting history, unless Redis already has one. Says whether it did."""
        start = json.loads(Path(path).read_text())
        # MSETNX sets every key or none, so this can never overwrite newer history.
        return bool(self._redis.msetnx({READY: 1, **_as_json(start)}))

    def load(self, card_ids: Iterable[str]) -> CardHistory:
        card_ids = list(dict.fromkeys(card_ids))
        ready, *saved = self._redis.mget([READY, *map(_card_key, card_ids)])
        if ready is None:
            raise HistoryNotReadyError("Card history has not been loaded into Redis yet")
        found = {c: json.loads(state) for c, state in zip(card_ids, saved) if state is not None}
        return CardHistory.from_dict(found)

    def save(self, history: CardHistory, positions: dict[int, int]) -> None:
        """Save card histories and the last stream offset they include, per partition.

        MSET applies all of it at once. After any crash the two still agree, so the worker can
        carry on right after the saved position without missing or repeating a purchase.
        """
        self._redis.mset(
            {**_as_json(history.to_dict()), **{_position_key(p): o for p, o in positions.items()}}
        )

    def position(self, partition: int) -> int | None:
        """Offset of the last purchase included in the saved histories, if there is one."""
        saved = self._redis.get(_position_key(partition))
        return None if saved is None else int(saved)


def _card_key(card_id: str) -> str:
    return f"card:{card_id}"


def _position_key(partition: int) -> str:
    return f"position:{partition}"


def _as_json(cards: dict[str, dict]) -> dict[str, str]:
    return {_card_key(card_id): json.dumps(state) for card_id, state in cards.items()}
