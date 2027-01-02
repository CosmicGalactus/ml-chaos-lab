"""One bounded FIFO per application process. All network I/O stays on this thread."""

from collections import deque
from dataclasses import dataclass
from threading import Condition, Thread
from time import monotonic

import httpx

from .transport import MAX_BODY, PREFIX, SUFFIX, deliver


@dataclass(frozen=True, slots=True)
class Entry:
    body: bytes
    at: float


class Sender:
    def __init__(
        self,
        http: httpx.Client,
        capacity: int,
        byte_limit: int,
        batch: int,
        interval: float,
        attempts: int,
    ):
        self.http = http
        self.capacity, self.byte_limit = capacity, byte_limit
        self.batch, self.interval, self.attempts = batch, interval, attempts
        self.lock = Condition()
        self.queue: deque[Entry] = deque()
        self.closed = False
        self.bytes = self.target = self.accepted = self.completed = 0
        self.delivered = self.retries = self.dropped = 0
        self.thread = Thread(target=self._run, name="chaoslab-sender", daemon=True)
        self.thread.start()

    def put(self, body: bytes) -> bool:
        with self.lock:
            # The in-flight prefix remains in the queue until the request finishes.
            if (
                self.closed
                or len(self.queue) >= self.capacity
                or self.bytes + len(body) > self.byte_limit
            ):
                self.dropped += 1
                return False
            self.queue.append(Entry(body, monotonic()))
            self.bytes += len(body)
            self.accepted += 1
            self.lock.notify_all()
            return True

    def stats(self) -> dict:
        with self.lock:
            return {
                "queued": self.accepted,
                "delivered": self.delivered,
                "failed": self.completed - self.delivered,
                "dropped": self.dropped,
                "retried": self.retries,
                "pending": len(self.queue),
                "pending_bytes": self.bytes,
                "oldest_age_seconds": monotonic() - self.queue[0].at if self.queue else 0.0,
            }

    def flush(self, timeout: float, *, close: bool = False) -> bool:
        deadline = monotonic() + timeout
        with self.lock:
            self.closed |= close
            # Later producers must not move this caller's finish line.
            goal = self.target = self.accepted
            self.lock.notify_all()
            done = self.lock.wait_for(lambda: self.completed >= goal, timeout)
        if close:
            self.thread.join(max(0, deadline - monotonic()))
            return done and not self.thread.is_alive()
        return done

    def _take(self) -> list[bytes]:
        with self.lock:
            self.lock.wait_for(lambda: self.queue or self.closed)
            if not self.queue:
                return []
            deadline = self.queue[0].at + self.interval
            self.lock.wait_for(
                lambda: (
                    self.closed
                    or self.target > self.completed
                    or len(self.queue) >= self.batch
                    or self.bytes >= MAX_BODY
                ),
                max(0, deadline - monotonic()),
            )
            size = len(PREFIX) + len(SUFFIX)
            data = []
            for entry in self.queue:
                size += len(entry.body) + bool(data)
                if len(data) == self.batch or size > MAX_BODY:
                    break
                data.append(entry.body)
            return data

    def _run(self):
        try:
            while items := self._take():
                try:
                    confirmed, retries = deliver(self.http, items, self.attempts)
                except Exception:  # noqa: BLE001 - isolate transport failures from the caller
                    # A broken transport must not strand this queue or expose event data.
                    confirmed, retries = 0, 0
                with self.lock:
                    for _ in items:
                        self.bytes -= len(self.queue.popleft().body)
                    self.delivered += confirmed
                    self.retries += retries
                    self.completed += len(items)
                    self.lock.notify_all()
        finally:
            self.http.close()
