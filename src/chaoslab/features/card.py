"""Fraud features. Training, the API and the stream worker all use this file.

The one rule that matters: compute a transaction's features BEFORE adding it to the
card's history. Done the other way round, the current purchase would count as past
behaviour, and "spend in the last hour" would already contain the suspicious amount.
"""

from collections import defaultdict, deque
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

HOUR, DAY, YEAR = 3600, 86_400, 365.25 * 86_400

HISTORY_FEATURES = [
    "count_1h", "count_24h", "spend_1h", "spend_24h", "amount_vs_card_avg", "hours_since_last",
]
FEATURES = [
    "amount", "category", "hour", "is_weekend", "age", "distance_from_home_km", *HISTORY_FEATURES,
]


class OutOfOrderError(ValueError):
    """A transaction arrived that is older than one already seen for the same card."""


@dataclass
class _Card:
    recent: deque = field(default_factory=deque)  # (time, amount) from the last 24 hours
    count: int = 0
    total: float = 0.0
    last_time: float = np.nan


class CardHistory:
    """What we remember about each card. The live platform keeps it in Redis as JSON."""

    def __init__(self) -> None:
        self._cards: dict[str, _Card] = defaultdict(_Card)

    def is_newer(self, txn: dict) -> bool:
        """Whether this was made after everything known about its card."""
        last_time = self._cards[txn["card"]].last_time
        return np.isnan(last_time) or txn["ts"].timestamp() > last_time

    def features(self, txn: dict) -> dict:
        """All features for one transaction. Call this before `add`."""
        now, dob = txn["ts"].timestamp(), txn["dob"].timestamp()
        if now < self._cards[txn["card"]].last_time:
            raise OutOfOrderError("Transaction is older than this card's last one")
        past = self._look_back(txn["card"], now, txn["amount"])
        return {**_own_features(txn, now, dob), **dict(zip(HISTORY_FEATURES, past))}

    def add(self, txn: dict) -> None:
        self._remember(txn["card"], txn["ts"].timestamp(), txn["amount"])

    def warm_up(self, past: pd.DataFrame) -> None:
        """Load past purchases, so the live platform does not start with every card new."""
        times = _seconds(past["ts"]).tolist()
        for card_id, t, amount in zip(past["card"].tolist(), times, past["amount"].tolist()):
            self._remember(card_id, t, amount)

    def to_dict(self) -> dict[str, dict]:
        """Every card's memory as plain data, ready for JSON."""
        return {
            card_id: {
                "recent": list(card.recent),
                "count": card.count,
                "total": card.total,
                "last_time": card.last_time,
            }
            for card_id, card in self._cards.items()
            if card.count
        }

    @classmethod
    def from_dict(cls, saved: dict[str, dict]) -> "CardHistory":
        history = cls()
        for card_id, state in saved.items():
            history._cards[card_id] = _Card(**{**state, "recent": deque(state["recent"])})
        return history

    @staticmethod
    def _drop_old(card: _Card, now: float) -> None:
        while card.recent and now - card.recent[0][0] >= DAY:
            card.recent.popleft()

    def _look_back(self, card_id: str, now: float, amount: float) -> tuple:
        card = self._cards[card_id]
        self._drop_old(card, now)
        last_hour = [a for t, a in card.recent if now - t < HOUR]
        return (
            len(last_hour),
            len(card.recent),
            float(sum(last_hour)),
            float(sum(a for _, a in card.recent)),
            amount / (card.total / card.count) if card.count else np.nan,
            (now - card.last_time) / HOUR,
        )

    def _remember(self, card_id: str, now: float, amount: float) -> None:
        card = self._cards[card_id]
        self._drop_old(card, now)
        card.recent.append((now, amount))
        card.count += 1
        card.total += amount
        card.last_time = now


def _own_features(txn, now, dob) -> dict:
    """Features needing no history. Works on one transaction or on whole columns."""
    return {
        "amount": txn["amount"],
        "category": txn["category"],
        "hour": now % DAY // HOUR,
        "is_weekend": ((now // DAY + 3) % 7 >= 5) * 1,  # 1 Jan 1970 was a Thursday
        "age": (now - dob) / YEAR,
        "distance_from_home_km": _haversine_km(
            txn["home_lat"], txn["home_long"], txn["merch_lat"], txn["merch_long"]
        ),
    }


def _haversine_km(lat1, long1, lat2, long2):
    lat1, long1, lat2, long2 = (np.radians(v) for v in (lat1, long1, lat2, long2))
    a = (
        np.sin((lat2 - lat1) / 2) ** 2
        + np.cos(lat1) * np.cos(lat2) * np.sin((long2 - long1) / 2) ** 2
    )
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def _seconds(times: pd.Series) -> pd.Series:
    return times.astype("datetime64[s]").astype("int64")


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features for a whole table, replayed one transaction at a time in time order."""
    if not df["ts"].is_monotonic_increasing:
        raise ValueError("Transactions must be in time order")
    now = _seconds(df["ts"])
    history, rows = CardHistory(), []
    for card, t, amount in zip(df["card"].tolist(), now.tolist(), df["amount"].tolist()):
        rows.append(history._look_back(card, t, amount))
        history._remember(card, t, amount)
    past = pd.DataFrame(rows, columns=HISTORY_FEATURES, index=df.index)
    own = pd.DataFrame(_own_features(df, now, _seconds(df["dob"])), index=df.index)
    return pd.concat([own, past], axis=1)[FEATURES]
