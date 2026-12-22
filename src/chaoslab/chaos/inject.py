"""Break the running platform on purpose.

    python -m chaoslab.chaos.inject experiments/faults/data_drift.yaml
    python -m chaoslab.chaos.inject experiments/faults/data_drift.yaml --now
    python -m chaoslab.chaos.inject --continue      if this program was closed too early
    python -m chaoslab.chaos.inject --stop

It stays until the fault is over, and writes down what it did. That log holds the answers, so nobody
who has to find the cause may read it.
"""

import argparse
import json
import sys
import time
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path

import psycopg
import pyarrow.parquet as pq
from confluent_kafka import KafkaException

from chaoslab import settings
from chaoslab.chaos.faults import SHUFFLED_LABELS, Active, Fault, load_fault, stream_id
from chaoslab.config import load_config
from chaoslab.monitoring.clock import SimulatedClock
from chaoslab.serving.releases import RefusedError, Releases
from chaoslab.stream import TOPICS, Topics

FAULT_FILE = Path("experiments/active/fault.json")  # the replay reads it
LOG = Path("experiments/log.jsonl")
CANARY_SHARE = 0.1  # like any other new version
NOTICE = 3  # real seconds that the replay gets to notice a new fault. It looks every half second.
SILENT_AFTER = 60


class InjectionError(RuntimeError):
    """This cannot be done now."""


class Chaos:
    """Everything it needs to know is in the fault file, in the log and in the release log. So it can be
    killed at any moment, and another one can go on."""

    def __init__(
        self, servers: str, topics: Topics, releases: Releases, config: dict,
        file: Path = FAULT_FILE, log: Path = LOG, champion_file: str | Path = settings.CHAMPION_FILE,
    ) -> None:
        self.file, self.log = Path(file), Path(log)
        self._releases, self._config, self._champion_file = releases, config, champion_file
        self._stream, self._clock = stream_id(servers), SimulatedClock(servers, topics)
        self._bundle = None

    def plan(self, fault: Fault, now: bool = False) -> Active:
        """Fix when it starts and ends, and hand it to the replay. With `now` it starts right away,
        which is handy to look at, but cannot be repeated exactly."""
        self._check_free(fault)
        if fault.type == "bad_model":
            self._bad_version(fault)  # training takes a while, so do it before looking at the clock
            self._check_free(fault)
        soonest = self._now() + self._speed() * timedelta(seconds=NOTICE)
        first, last = self._first_and_last_purchase()
        start = soonest if now else first + timedelta(days=fault.start_day)
        end = start + timedelta(days=fault.duration_days)
        if start < soonest:
            raise InjectionError(f"It should begin at {start}, but the stream is past that. Use --now")
        if end > last:
            raise InjectionError(f"It would last until {end}, but the last purchase is at {last}")
        active = Active(id=uuid.uuid4().hex[:8], fault=fault, start=start, end=end, stream=self._stream)
        self._bundle = None  # of an earlier fault
        self._write("planned", active, repeatable=not now)
        active.write(self.file)
        return active

    def current(self) -> Active | None:
        """The fault of this stream that is not over yet."""
        active = Active.read(self.file)
        over = active is None or active.stream != self._stream or self._has(active, "ended", "stopped")
        return None if over else active

    def advance(self, planned: Active) -> bool:
        """Do what is due by now. Returns whether the fault is over."""
        active = self.current()
        if active is None or active.id != planned.id:
            return True  # someone else has stopped it
        if active.fault.type == "bad_model" and not self._bundle:
            # Seconds of work, which are hours of simulated time. So it is done before the start.
            self._bundle = self._bad_bundle(active.fault)
        moment = self._clock.look()
        if moment.silent > SILENT_AFTER:
            self.stop()
            raise InjectionError("The replay does not run any more, so the fault was ended early")
        if moment.now >= active.start and not self._has(active, "began"):
            version = None
            if active.fault.type == "bad_model":
                version = self._bundle.version
                if self._releases.newest().canary != version:  # it may have died just after this
                    self._releases.canary(self._bundle, CANARY_SHARE, by_name=True)
                    self._follow()
            self._write("began", active, version=version, now=moment.now)
        if moment.now < active.end:
            return False
        if active.fault.type == "bad_model":
            self._withdraw(self._bundle.version)
        self._write("ended", active, now=moment.now)
        return True

    def began(self, active: Active) -> bool:
        return self._has(active, "began")

    def stop(self) -> None:
        """End the fault now, and clean up after one that was left alone. The purchases it has hit stay
        hit, even if the replay sends them again."""
        active, running = self.current(), self._bad_versions_running()
        if active is None and not running:
            raise InjectionError("There is no fault")
        for version in running:
            self._withdraw(version)
        if active:
            moment = self._clock.look()  # its last known time, if the replay does not run
            active = active.model_copy(update={"end": max(min(moment.now, active.end), active.start)})
            active.write(self.file)
            self._write("stopped", active, now=moment.now)

    def _check_free(self, fault: Fault) -> None:
        """Two faults at once would have two causes, and no answer would be right."""
        self._now()
        active, release = self.current(), self._releases.newest()
        if active:
            raise InjectionError(f"There already is a fault, until {active.end}. To end it: --stop")
        if self._bad_versions_running():
            raise InjectionError("The bad model of an earlier fault still runs. To remove it: --stop")
        if fault.type == "bad_model" and release.canary:
            raise InjectionError(f"Version {release.canary} is on trial. Promote it or roll it back first")

    def _now(self) -> datetime:
        moment = self._clock.look()
        if moment is None or moment.silent > SILENT_AFTER or self._releases.newest() is None:
            raise InjectionError("The platform or its replay does not run")
        return moment.now

    def _speed(self) -> float:
        """How many simulated seconds pass in a real one."""
        before, started = self._now(), time.monotonic()
        time.sleep(2)
        return (self._now() - before).total_seconds() / (time.monotonic() - started)

    def _first_and_last_purchase(self) -> tuple[datetime, datetime]:
        times = pq.read_table(f"{self._config['processed_dir']}/stream.parquet", columns=["ts"])["ts"]
        return times[0].as_py(), times[-1].as_py()

    def _bad_version(self, fault: Fault) -> str:
        # Imported here, because it takes seconds and the other faults do not need it.
        from chaoslab.training.train import fault_version

        return fault_version(self._config, SHUFFLED_LABELS[fault.severity], fault.seed)

    def _bad_versions_running(self) -> set[str]:
        now = self._releases.newest()
        if now is None or (now.canary is None and now.id == 1):
            return set()
        from chaoslab.training.train import fault_versions

        return {now.canary, now.champion} & fault_versions(self._config)

    def _bad_bundle(self, fault: Fault):
        from chaoslab.serving.export import build

        return build(self._config, self._bad_version(fault))

    def _withdraw(self, version: str) -> None:
        now = self._releases.newest()
        if version in (now.canary, now.champion):  # the platform may have done it already
            self._releases.rollback(version)
            self._follow()

    def _follow(self) -> None:
        from chaoslab.serving.release import update_registry

        update_registry(self._releases, self._config, self._champion_file)

    def _write(self, event: str, active: Active, **more) -> None:
        entry = {"event": event, "real_time": datetime.now(UTC).isoformat(), **active.model_dump(mode="json")}
        entry |= {k: v.isoformat() if isinstance(v, datetime) else v for k, v in more.items()}
        self.log.parent.mkdir(parents=True, exist_ok=True)
        with self.log.open("a") as file:
            file.write("\n" + json.dumps(entry))  # first, in case the last line was cut off

    def _has(self, active: Active, *events: str) -> bool:
        lines = self.log.read_text().splitlines() if self.log.exists() else []
        # Only the lines of this fault, so one that was cut off by a crash long ago does no harm.
        mine = [json.loads(line) for line in lines if f'"id": "{active.id}"' in line and line.endswith("}")]
        return any(entry["event"] in events for entry in mine)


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
    print("It is over.")


if __name__ == "__main__":
    main()
