"""Break the running platform on purpose.

    python -m chaoslab.chaos.inject experiments/faults/data_drift.yaml
    python -m chaoslab.chaos.inject --stop

It stays until the fault is over, and writes down what it did. That log holds the answers, so nobody
who has to find the cause may read it.
"""

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from chaoslab import settings
from chaoslab.chaos.faults import SHUFFLED_LABELS, Active, Fault, load_fault, stream_id, window
from chaoslab.config import load_config
from chaoslab.monitoring.clock import Moment, SimulatedClock
from chaoslab.serving.releases import RefusedError, Releases
from chaoslab.stream import TOPICS, Topics

FAULT_FILE = Path("experiments/active/fault.json")  # the replay reads it
LOG = Path("experiments/log.jsonl")
CANARY_SHARE = 0.1  # like any other new version


class InjectionError(RuntimeError):
    """The fault cannot be injected now, so nothing was changed."""


class Chaos:
    def __init__(
        self, servers: str, topics: Topics, releases: Releases, config: dict,
        file: Path = FAULT_FILE, log: Path = LOG, champion_file: str | Path = settings.CHAMPION_FILE,
    ) -> None:
        self.file, self.log = Path(file), Path(log)
        self._releases, self._config, self._champion_file = releases, config, champion_file
        self._stream, self._clock = stream_id(servers), SimulatedClock(servers, topics)
        self._bundle, self._began = None, False

    @property
    def began(self) -> bool:
        return self._began

    def plan(self, fault: Fault) -> Active:
        """Fix when it starts and ends, and hand it to the replay."""
        now = self._look().now
        other = Active.read(self.file)
        if other and other.stream == self._stream and other.end > now:
            raise InjectionError(f"There already is a fault, until {other.end}. To end it: --stop")
        if fault.type == "bad_model":
            self._bundle = self._bad_model(fault)
            now = self._look().now  # training took a while
        start, end = window(now, fault)
        active, self._began = Active(fault=fault, start=start, end=end, stream=self._stream), False
        active.write(self.file)
        if self._look().now >= start:
            self.stop()
            raise InjectionError("It would have begun at once. Give it a later start")
        self._write("planned", active)
        return active

    def advance(self, active: Active) -> bool:
        """Do what is due by now. Returns whether the fault is over."""
        now = self._look().now
        if now >= active.start and not self._began:
            self._began, version = True, None
            if active.fault.type == "bad_model":
                version = self._bundle.version
                self._releases.canary(self._bundle, CANARY_SHARE, by_name=True)
                self._follow()
            self._write("began", active, version=version, now=now)
        if now < active.end:
            return False
        self._withdraw_bad_model(active.fault)
        self._write("ended", active, now=now)
        return True

    def stop(self) -> None:
        """End the fault now. The purchases it has hit stay hit, even if the replay sends them again."""
        active = Active.read(self.file)
        if active is None or active.stream != self._stream:
            raise InjectionError("There is no fault in this stream")
        now = self._look().now
        if now < active.end:
            active = active.model_copy(update={"end": max(now, active.start)})
            active.write(self.file)
        self._withdraw_bad_model(active.fault)
        self._write("stopped", active, now=now)

    def _look(self) -> Moment:
        moment = self._clock.look()
        if moment is None or moment.silent > 60:
            raise InjectionError("The replay does not run, so simulated time stands still")
        return moment

    def _bad_model(self, fault: Fault):
        # Imported here, because it takes seconds and the other faults do not need it.
        from chaoslab.serving.export import build
        from chaoslab.training.train import fault_version

        share = SHUFFLED_LABELS[fault.severity]
        return build(self._config, fault_version(self._config, share, fault.seed))

    def _withdraw_bad_model(self, fault: Fault) -> None:
        if fault.type != "bad_model":
            return
        from chaoslab.training.train import fault_versions

        now = self._releases.newest()
        if now is None:
            return
        for version in {now.canary, now.champion} & fault_versions(self._config):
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
            file.write(json.dumps(entry) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Break the running platform on purpose.")
    what = parser.add_mutually_exclusive_group(required=True)
    what.add_argument("fault", nargs="?", help="a config file, see experiments/faults")
    what.add_argument("--stop", action="store_true", help="end the fault now")
    parser.add_argument("--config", default="configs/real.yaml", help="the data that the platform runs on")
    args = parser.parse_args()
    try:
        chaos = Chaos(settings.KAFKA_SERVERS, TOPICS, Releases(settings.DATABASE_URL), load_config(args.config))
        if args.stop:
            chaos.stop()
            print("The fault has ended.")
            return
        fault = load_fault(args.fault)
        active = chaos.plan(fault)
        print(f"{fault.type} ({fault.severity}) from {active.start:%Y-%m-%d %H:%M} to {active.end:%Y-%m-%d %H:%M},"
              " simulated time. Dashboard: http://localhost:3000", flush=True)
        announced = False
        while not chaos.advance(active):
            if chaos.began and not announced:
                print("It has begun.", flush=True)
                announced = True
            time.sleep(0.5)
        print("It is over.")
    except KeyboardInterrupt:
        sys.exit("\nThe fault goes on without this program. To end it: --stop")
    except (InjectionError, RefusedError) as error:
        sys.exit(f"Not injected: {error}")


if __name__ == "__main__":
    main()
