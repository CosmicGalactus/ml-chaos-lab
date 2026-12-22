"""The simulated time. In real life, this would simply be the computer's clock.

The replay writes its time on every message it sends. So this clock keeps running when the worker or
the labels fall behind, and wrongly dated purchases cannot touch it.
"""

import time
from datetime import datetime
from typing import NamedTuple

from confluent_kafka import Message

from chaoslab.stream import PARTITIONS, Topics, newest, open_viewer, replay_time


class Moment(NamedTuple):
    now: datetime  # simulated
    silent: float  # real seconds since the replay last sent something
    labels: dict[int, int]  # the offset of the newest label in each partition


class SimulatedClock:
    def __init__(self, servers: str, topics: Topics) -> None:
        self._viewer, self._topics, self._latest = open_viewer(servers, "clock"), topics, datetime.min

    def look(self) -> Moment | None:
        """None until the replay has sent something."""
        found = {
            (topic, partition): newest(self._viewer, topic, partition, _from_replay)
            for topic in self._topics for partition in range(PARTITIONS)
        }
        # An empty message counts as false, so compare with None.
        found = {place: message for place, message in found.items() if message is not None}
        if not found:
            return None
        # Never backwards, even if someone sends an old message again.
        self._latest = max(self._latest, *map(replay_time, found.values()))
        return Moment(
            now=self._latest,
            silent=max(0.0, time.time() - max(m.timestamp()[1] for m in found.values()) / 1000),
            labels={p: m.offset() for (topic, p), m in found.items() if topic == self._topics.labels},
        )

    def now(self) -> datetime | None:
        moment = self.look()
        return moment and moment.now


def _from_replay(message: Message) -> Message | None:
    return message if replay_time(message) else None
