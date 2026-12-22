"""The simulated time. In real life, this would simply be the computer's clock.

The replay writes its time on every message it sends. So this clock keeps running when the worker or
the labels fall behind, and wrongly dated purchases cannot touch it.
"""

from datetime import datetime

from chaoslab.stream import PARTITIONS, Topics, newest_messages, open_viewer, replay_time

LOOK_BACK = 100  # messages per partition, in case the newest ones came from someone else


class SimulatedClock:
    def __init__(self, servers: str, topics: Topics) -> None:
        self._viewer, self._topics, self._now = open_viewer(servers, "clock"), topics, None

    def now(self) -> datetime | None:
        """None until the replay has sent something."""
        for topic in self._topics:
            for partition in range(PARTITIONS):
                for message in newest_messages(self._viewer, topic, partition, LOOK_BACK):
                    time = replay_time(message)
                    if time and (self._now is None or time > self._now):
                        self._now = time
        return self._now
