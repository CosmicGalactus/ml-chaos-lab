"""The bad release, for practice: try a useless model on the running platform, and wait until the platform
has noticed that and removed it by itself.

Train the useless model first. The worker is killed twice, during the trial and after the rollback.
In the end, SQL checks that nothing was lost and that the bad version never answered again.

    python -m chaoslab.training.train --config configs/sample.yaml --shuffle-labels
    python deploy/drill.py --config configs/sample.yaml
"""

import argparse
import subprocess
import sys
import time

import psycopg
import pyarrow.parquet as pq

from chaoslab import settings
from chaoslab.config import load_config
from chaoslab.serving.releases import Releases

KILL = "docker compose kill worker && docker compose start worker"
CHECKS = {
    "answers of the bad version after the rollback": """
        SELECT count(*) FROM predictions WHERE model_version = %(bad)s AND scored_at >
            (SELECT min(made_at) FROM releases WHERE action = 'rollback' AND version = %(bad)s)""",
    "answers from a version that did not run at that moment": """
        SELECT count(*) FROM predictions JOIN releases ON releases.id = release_id
        LEFT JOIN releases AS next ON next.id = release_id + 1
        WHERE model_version NOT IN (releases.champion, coalesce(releases.canary, releases.champion))
           OR scored_at < releases.made_at OR scored_at > next.made_at""",
    "purchases of the trial that only one version scored": """
        SELECT count(*) FROM predictions JOIN releases ON releases.id = release_id
        WHERE releases.canary IS NOT NULL AND shadow_score IS NULL""",
}


def release(*arguments: str) -> None:
    subprocess.run([sys.executable, "-m", "chaoslab.serving.release", *arguments], check=True)


def wait_for(what: str, look, seconds: int):
    """Until `look` returns something other than None or False."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        found = look()
        if found is not None and found is not False:
            return found
        time.sleep(1)
    sys.exit(f"FAILED: {what} within {seconds} seconds")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--kill", default=KILL, help="shell command that kills the worker and restarts it")
    parser.add_argument("--patience", type=int, default=240, help="seconds to wait for each result")
    args = parser.parse_args()
    config, releases = load_config(args.config), Releases(settings.DATABASE_URL)

    def count(query: str) -> int:
        with psycopg.connect(settings.DATABASE_URL) as connection:
            return connection.execute(query, {"bad": bad}).fetchone()[0]

    wait_for("the platform has started", releases.newest, args.patience)
    release("canary", "--config", args.config, "--share", "0.5")
    good, bad = releases.newest().champion, releases.newest().canary
    print(f"\nVersion {bad} answers half of the purchases. Killing the worker.", flush=True)
    subprocess.run(args.kill, shell=True, check=True, capture_output=True)

    def rolled_back():
        """By the platform itself. Every release that it makes names an incident."""
        return next((r for r in releases.history() if r.action == "rollback" and r.version == bad), None)

    noticed = wait_for("the platform has removed the bad version", rolled_back, args.patience)
    if not noticed.reason.startswith("incident"):
        sys.exit("FAILED: someone else has removed it")
    print(f"The platform has rolled it back by itself ({noticed.reason}). Killing the worker again.", flush=True)
    subprocess.run(args.kill, shell=True, check=True, capture_output=True)
    before = releases.newest()
    release("rollback", bad, "--config", args.config)
    if releases.newest() != before or before.champion != good:
        sys.exit("FAILED: a second rollback must not change anything")

    expected = pq.read_metadata(f"{config['processed_dir']}/stream.parquet").num_rows
    # A broken purchase is set aside and has no prediction. It may be there twice if the replay restarts.
    handled = "SELECT count(txn_id) FROM (SELECT txn_id FROM predictions UNION SELECT txn_id FROM rejected_events)"
    for what, query in ((f"all {expected} purchases", handled), ("all labels", "SELECT count(*) FROM labels")):
        wait_for(what, lambda query=query: count(query) == expected, args.patience)
    aside = expected - count("SELECT count(*) FROM predictions")
    print(f"\n{expected} purchases, each with a label. {aside} were set aside, and the others have one prediction")
    # Without these two, the checks below would prove nothing.
    answered = count("SELECT count(*) FROM predictions WHERE model_version = %(bad)s")
    later = count(f"SELECT count(*) FROM predictions WHERE release_id >= {before.id}")
    print(f"{answered} answered by the bad version during the trial, {later} scored after the rollback")
    if not answered or not later:
        sys.exit("FAILED: the trial or the time after it was empty")
    problems = {name: count(query) for name, query in CHECKS.items()}
    for name, number in problems.items():
        print(f"{number} {name}")
    sys.exit("FAILED" if any(problems.values()) else 0)


if __name__ == "__main__":
    main()
