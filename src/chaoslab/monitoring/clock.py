"""The simulated time. In real life, this would simply be the computer's clock.

The replay writes its time on every message it sends. So this clock keeps running when the worker or
the labels fall behind, and wrongly dated purchases cannot touch it.

The header is only a mark, no proof: anyone who can write to Kafka can copy it. All partitions move on
together, so the clock goes by the second newest message among them. One forged or repeated message
then changes nothing.
"""

import time
from datetime import datetime
from typing import NamedTuple

from confluent_kafka import Message

from chaoslab.stream import PARTITIONS, Topics, newest, open_viewer, replay_time


class Moment(NamedTuple):
    now: datetime  # simulated
    sent_at: float  # when the replay said so, in real seconds
    labels: dict[int, int]  # the offset of the newest label in each partition

    @property
    def silent(self) -> float:
        """Real seconds since then."""
        return max(0.0, time.time() - self.sent_at)


class SimulatedClock:
    def __init__(self, servers: str, topics: Topics) -> None:
        self._viewer, self._topics = open_viewer(servers, "clock"), topics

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
        times = sorted(map(replay_time, found.values()))
        sent_at = sorted(message.timestamp()[1] / 1000 for message in found.values())
        return Moment(
            now=times[-2:][0],  # the second newest, or the only one
            sent_at=sent_at[-2:][0],
            labels={p: m.offset() for (topic, p), m in found.items() if topic == self._topics.labels},
        )

    def now(self) -> datetime | None:
        moment = self.look()
        return moment and moment.now


def _from_replay(message: Message) -> Message | None:
    return message if replay_time(message) else None
