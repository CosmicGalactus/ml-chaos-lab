"""Break the running platform on purpose.

    python -m chaoslab.chaos.inject experiments/faults/data_drift.yaml
    python -m chaoslab.chaos.inject experiments/faults/data_drift.yaml --now
    python -m chaoslab.chaos.inject --continue      if this program was closed too early
    python -m chaoslab.chaos.inject --stop

It stays until the fault is over, and writes down what it did. That log holds the answers, so nobody
who has to find the cause may read it.
"""

import argparse
import fcntl
import json
import sys
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pyarrow.parquet as pq
from confluent_kafka import KafkaException

from chaoslab import settings
from chaoslab.chaos.faults import (
    IN_A_MODEL,
    MISCALCULATED,
    SHUFFLED_LABELS,
    Active,
    Fault,
    load_fault,
    stream_id,
)
from chaoslab.chaos.verify import count_arrived, planned_changes
from chaoslab.config import load_config
from chaoslab.monitoring.clock import Moment, SimulatedClock
from chaoslab.serving.releases import RefusedError, Releases
from chaoslab.stream import TOPICS, Topics

FAULT_FILE = Path("experiments/active/fault.json")  # the replay reads it
LOG = Path("experiments/log.jsonl")
CANARY_SHARE = 0.1  # like any other new version
NOTICE = 3  # real seconds that the replay gets to notice a new fault. It looks every half second.
SILENT_AFTER = 60
PATIENCE = 120  # seconds without a new purchase until it gives up waiting for the worker
OVER = ("ended", "stopped", "missed")  # what the log says about a fault that is over


class InjectionError(RuntimeError):
    """This cannot be done now."""


class Chaos:
    """Everything it needs to know is in the fault file, in the log and in the release log. So it can be
    killed at any moment, and another one can go on. Several can run at the same time: they change
    these files only one after the other, and each looks again before it does something."""

    def __init__(
        self, servers: str, topics: Topics, releases: Releases, config: dict,
        file: Path = FAULT_FILE, log: Path = LOG, champion_file: str | Path = settings.CHAMPION_FILE,
    ) -> None:
        self.file, self.log = Path(file), Path(log)
        self._releases, self._config, self._champion_file = releases, config, champion_file
        self._servers, self._clock = servers, SimulatedClock(servers, topics)
        self._stream = stream_id(servers)
        self._bundle = None
        self._last, self._still, self._looked_at = None, 0.0, time.monotonic()
        self._check_config()

    def plan(self, fault: Fault, now: bool = False) -> Active:
        """Fix when it starts and ends, and hand it to the replay. With `now` it starts right away,
        which is handy to look at, but cannot be repeated exactly."""
        self._check_free(fault)
        self._bundle = None  # of an earlier fault
        # Everything slow comes before the look at the clock. Otherwise the start would be in the past.
        version = self._bad_version(fault) if fault.type in IN_A_MODEL else None
        first, last = self._first_and_last_purchase()
        speed = self._speed()
        with self._alone():
            self._check_free(fault)
            soonest = _ahead(self._look(), speed, NOTICE)
            start = soonest if now else first + timedelta(days=fault.start_day)
            end = start + timedelta(days=fault.duration_days)
            if start < soonest:
                raise InjectionError(f"It should begin at {start}, but the stream is past that. Use --now")
            if end > last:
                raise InjectionError(f"It would last until {end}, but the last purchase is at {last}")
            active = Active(id=uuid.uuid4().hex[:8], fault=fault, start=start, end=end, stream=self._stream)
            release = self._releases.newest()
            self._write("planned", active, repeatable=not now, data=self._config["name"], speed=round(speed),
                        champion=release.champion, release=release.id, version=version)
            active.write(self.file)
        return active

    def current(self) -> Active | None:
        """The fault of this stream that is not over yet."""
        active = Active.read(self.file)
        if active is None or active.stream != self._stream:
            return None
        events = {entry["event"] for entry in self._entries(active)}
        return active if events and not events & set(OVER) else None

    def advance(self, planned: Active) -> bool:
        """Do what is due by now. Returns whether the fault is over."""
        active = self.current()
        if active is None or active.id != planned.id:
            self._check_stream()
            return True  # someone else has ended it
        if active.fault.type in IN_A_MODEL and not self._bundle:
            # Seconds of work, which are hours of simulated time. So it is done before the start.
            self._bundle = self._build(self._version(active))
        moment = self._clock.look()
        now = moment and moment.now  # None while Kafka is still empty
        over = now is not None and now >= active.end
        begins = now is not None and active.start <= now < active.end and not self._has(active, "began")
        stands_still = self._stands_still(now)
        if over or begins or stands_still:
            self._check_stream()
        if over:
            self._finish(active, now)
        elif begins:
            self._begin(active, now)
        elif stands_still:
            self.stop()
            raise InjectionError("The replay does not run any more, so the fault was ended early")
        return self.current() is None

    def began(self, active: Active) -> bool:
        return self._has(active, "began")

    def stop(self) -> None:
        """End the fault now, and clean up after one that was left alone. The purchases it has hit stay
        hit, even if the replay sends them again."""
        active = self.current()
        # Asking MLflow takes seconds. With a known fault, the bad model must not go on for so long.
        bad = {self._version(active)} if active else self._fault_versions()
        if active is None and not bad & self._running():
            raise InjectionError("There is no fault")
        speed = self._speed() if active and active.fault.type not in IN_A_MODEL else 0
        with self._alone():
            if self.current() != active:
                return  # someone else has ended it, and may have planned the next one
            withdrawn = self._withdraw(bad)  # first, so that the log never says so too early
            if active:
                moment = self._clock.look()
                # The replay may need half a second to notice, so the end is a whole one ahead.
                end = min(_ahead(moment, speed, 1), active.end)
                active = active.model_copy(update={"end": max(end, active.start)})
                active.write(self.file)
                self._note_start(active, moment.now)
                self._write("stopped", active, now=moment.now, **self._scored(active))
        if withdrawn:
            self._follow()

    def result(self, active: Active) -> str:
        """What became of a fault that is over. Fails if the platform never felt it."""
        outcome = next((entry for entry in self._entries(active) if entry["event"] in OVER), None)
        if outcome is None:
            raise InjectionError("Its file or its log is gone. To clean up: --stop")
        if outcome["event"] == "stopped":
            return "It was stopped."
        if outcome["event"] == "missed":
            raise InjectionError("Nobody was there to release the bad model, so it never ran")
        if active.fault.type in IN_A_MODEL:
            if not outcome["scored"] and any(  # its own releases have no reason
                release.action == "rollback" and release.version == self._version(active) and release.reason
                for release in self._releases.history()
            ):
                return "It is over. The platform took the bad model back before it scored a single purchase."
            if not outcome["scored"]:
                raise InjectionError("It is over, but the bad model scored nothing. Does the worker run?")
            return f"It is over. The bad model scored {outcome['scored']} purchases."
        planned, found = outcome["planned"], outcome["found"]
        says = f"It is over. {found} of {planned} planned purchases arrived changed."
        if planned and not found:
            raise InjectionError(f"{says} Does the replay see {self.file}?")
        return says

    def _begin(self, active: Active, now: datetime) -> None:
        with self._alone():
            if self.current() != active or self._has(active, "began"):
                return  # someone else was quicker
            if active.fault.type in IN_A_MODEL and not self._ran(active):
                self._releases.canary(self._bundle, CANARY_SHARE, by_name=True)
            self._note_start(active, now)
        if active.fault.type in IN_A_MODEL:
            self._follow()

    def _finish(self, active: Active, now: datetime) -> None:
        numbers = {} if active.fault.type in IN_A_MODEL else self._count(active)
        with self._alone():
            if self.current() != active:
                return  # someone has typed --stop in this very moment
            withdrawn = self._withdraw({self._version(active)})
            self._note_start(active, now)
            # Without a start, nobody was there to release the bad model.
            event = "ended" if self._has(active, "began") else "missed"
            self._write(event, active, now=now, **numbers, **self._scored(active))
        if withdrawn:
            self._follow()

    def _note_start(self, active: Active, now: datetime) -> None:
        """Write down that it began, maybe later than it did: this program may have been closed."""
        acts = self._ran(active) if active.fault.type in IN_A_MODEL else now >= active.start
        if acts and not self._has(active, "began"):
            self._write("began", active, now=now, version=self._version(active))

    def _ran(self, active: Active) -> bool:
        """Whether the bad model was released for this fault. This program may have died just after
        that, and the platform may have rolled the model back since."""
        planned = self._entries(active)[0]
        later = [release for release in self._releases.history() if release.id > planned["release"]]
        return any(r.action == "canary" and r.version == planned["version"] for r in later)

    def _scored(self, active: Active) -> dict[str, int]:
        if active.fault.type not in IN_A_MODEL:
            return {}
        return {"scored": self._releases.scored_by(self._version(active)) if self._ran(active) else 0}

    def _count(self, active: Active) -> dict[str, int]:
        """How many purchases had to be hit, and how many were. The worker may be behind, so this waits
        until all of them have arrived, in whatever form."""
        planned = planned_changes(active, self._stream_file())
        arrived, since = 0, time.monotonic()
        while True:
            found, unharmed = count_arrived(planned, self._releases.url)
            if found + unharmed > arrived:
                arrived, since = found + unharmed, time.monotonic()
            if arrived == len(planned):
                return {"planned": len(planned), "found": found, "unharmed": unharmed}
            if time.monotonic() - since > PATIENCE:
                raise InjectionError(f"The fault is over, but only {arrived} of {len(planned)} planned"
                                     " purchases have reached PostgreSQL. Does the worker run? Once it"
                                     " has caught up, finish with --continue")
            time.sleep(1)

    def _check_free(self, fault: Fault) -> None:
        """Two faults at once would have two causes, and no answer would be right."""
        moment, active, release = self._look(), self.current(), self._releases.newest()
        if active:
            how = "--continue" if moment.now >= active.end else "--stop"
            raise InjectionError(f"There already is a fault, until {active.end}. To finish it: {how}")
        if self._fault_versions() & self._running():
            raise InjectionError("The bad model of an earlier fault still runs. To remove it: --stop")
        if fault.type in IN_A_MODEL and release.canary:
            raise InjectionError(f"Version {release.canary} is on trial. Promote it or roll it back first")

    def _check_config(self) -> None:
        """With the config of other data, the days would be wrong, and versions could be mixed up."""
        release = self._releases.newest()
        if release is None:
            raise InjectionError("The platform has not started yet")
        runs, name = self._releases.info(release.champion)["model"], f"fraud-{self._config['name']}"
        if runs != name:
            raise InjectionError(f"The platform runs {runs}, but the config is for {name}")

    def _check_stream(self) -> None:
        if stream_id(self._servers) != self._stream:
            raise InjectionError("All data was erased meanwhile, and this fault with it")

    @contextmanager
    def _alone(self) -> Iterator[None]:
        """Only one program at a time may look at the current fault and then change something."""
        self.file.parent.mkdir(parents=True, exist_ok=True)
        with self.file.with_suffix(".lock").open("w") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)  # let go when the file is closed, even by a crash
            yield

    def _look(self) -> Moment:
        moment = self._clock.look()
        if moment is None or moment.silent > SILENT_AFTER or self._releases.newest() is None:
            raise InjectionError("The platform or its replay does not run")
        return moment

    def _speed(self) -> float:
        """How many simulated seconds pass in a real one. 0 if the replay does not run.

        Compares two messages, not two looks. At night, seconds can pass between two purchases."""
        before = self._clock.look()
        for _ in range(5):
            time.sleep(2)
            after = self._clock.look()
            if after.now > before.now and after.sent_at > before.sent_at:
                return (after.now - before.now).total_seconds() / (after.sent_at - before.sent_at)
        return 0.0

    def _stands_still(self, now: datetime | None) -> bool:
        """Whether the simulated time has not moved for a minute. Only time in which this program was
        looking counts, so neither a nap of the computer nor a restart of Kafka ends a fault."""
        before, self._looked_at = self._looked_at, time.monotonic()
        self._still = self._still + min(self._looked_at - before, 1) if now == self._last else 0.0
        self._last = now
        return self._still > SILENT_AFTER

    def _stream_file(self) -> Path:
        return Path(self._config["processed_dir"]) / "stream.parquet"

    def _first_and_last_purchase(self) -> tuple[datetime, datetime]:
        times = pq.read_table(self._stream_file(), columns=["ts"])["ts"]
        return times[0].as_py(), times[-1].as_py()

    def _version(self, active: Active) -> str | None:
        """Its bad model. From the log, because MLflow could name a newer one by now."""
        return self._entries(active)[0]["version"]

    def _running(self) -> set[str | None]:
        now = self._releases.newest()
        return {now.canary, now.champion}

    def _withdraw(self, versions: set[str | None]) -> bool:
        """Roll back those that run. The platform may have done it already."""
        running = versions & (self._running() - {None})
        for version in running:
            self._releases.rollback(version)
        return bool(running)

    # The imports below take seconds, so they are not at the top.

    def _bad_version(self, fault: Fault) -> str:
        from chaoslab.training.train import fault_version

        if fault.type == "feature_skew":
            return fault_version(self._config, seed=fault.seed, mistake=MISCALCULATED[fault.severity][(fault.seed - 1) % 5])
        return fault_version(self._config, SHUFFLED_LABELS[fault.severity], fault.seed)

    def _fault_versions(self) -> set[str]:
        from chaoslab.training.train import fault_versions

        return fault_versions(self._config)

    def _build(self, version: str):
        from chaoslab.serving.export import build

        return build(self._config, version)

    def _follow(self) -> None:
        from chaoslab.serving.release import update_registry

        update_registry(self._releases, self._config, self._champion_file)

    def _write(self, event: str, active: Active, **more) -> None:
        entry = {"event": event, "real_time": datetime.now(UTC).isoformat(), **active.model_dump(mode="json")}
        entry |= {k: v.isoformat() if isinstance(v, datetime) else v for k, v in more.items()}
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as file:
            file.write("\n" + json.dumps(entry))  # first, in case the last line was cut off

    def _entries(self, active: Active) -> list[dict]:
        """What the log says about this fault."""
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        return [entry for entry in map(parse, lines) if entry.get("id") == active.id]

    def _has(self, active: Active, *events: str) -> bool:
        return any(entry["event"] in events for entry in self._entries(active))


def _ahead(moment: Moment, speed: float, seconds: float) -> datetime:
    """The simulated time in so many real seconds from now. The last message may be a while old."""
    return moment.now + speed * timedelta(seconds=moment.silent + seconds)


def parse(line: str) -> dict:
    try:
        return json.loads(line)
    except ValueError:  # cut off by a crash
        return {}


def main() -> None:
    parser = argparse.ArgumentParser(description="Break the running platform on purpose.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("fault", nargs="?", help="a config file, see experiments/faults")
    what.add_argument("--continue", dest="go_on", action="store_true", help="go on with the current fault")
    what.add_argument("--stop", action="store_true", help="end the fault now")
    parser.add_argument("--now", action="store_true", help="begin right away instead of on start_day")
    parser.add_argument("--config", default="configs/real.yaml", help="the data that the platform runs on")
    args = parser.parse_args()
    try:
        chaos = Chaos(settings.KAFKA_SERVERS, TOPICS, Releases(settings.DATABASE_URL), load_config(args.config))
        if args.stop:
            chaos.stop()
            print("The fault has ended.")
            return
        active = chaos.current() if args.go_on else chaos.plan(load_fault(args.fault), args.now)
        if active is None:
            raise InjectionError("There is no fault to go on with")
        print(f"{active.fault.type} ({active.fault.severity}) from {active.start:%Y-%m-%d %H:%M} to"
              f" {active.end:%Y-%m-%d %H:%M}, simulated time. Dashboard: http://localhost:3000", flush=True)
        _watch(chaos, active)
    except KeyboardInterrupt:
        sys.exit("\nThe fault is not over. Go on with --continue, or end it with --stop")
    except (InjectionError, RefusedError) as error:
        sys.exit(str(error))
    except (KafkaException, psycopg.Error, TimeoutError) as error:
        sys.exit(f"The platform does not run: {error}")


def _watch(chaos: Chaos, active: Active) -> None:
    announced, over = False, False
    while not over:
        try:
            over = chaos.advance(active)
        except (KafkaException, psycopg.Error, TimeoutError) as error:
            print(f"Trying again: {error}", flush=True)  # a restart of a database does not end a fault
            time.sleep(2)
            continue
        if not announced and chaos.began(active):
            print("It has begun.", flush=True)
            announced = True
        time.sleep(0.2)
    print(chaos.result(active))


if __name__ == "__main__":
    main()
