"""The simulated time. In real life, this would simply be the computer's clock.

The replay writes its time on every message it sends. So this clock keeps running when the worker or
the labels fall behind, and wrongly dated purchases cannot touch it.
"""

from datetime import datetime

from chaoslab.stream import PARTITIONS, Topics, newest, open_viewer, replay_time


class SimulatedClock:
    def __init__(self, servers: str, topics: Topics) -> None:
        self._viewer, self._topics = open_viewer(servers, "clock"), topics

    def now(self) -> datetime | None:
        """None until the replay has sent something."""
        times = [
            newest(self._viewer, topic, partition, replay_time)
            for topic in self._topics for partition in range(PARTITIONS)
        ]
        return max(filter(None, times), default=None)
