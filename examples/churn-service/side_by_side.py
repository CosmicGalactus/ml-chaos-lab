"""Run churn acceptance between snapshots of a disposable, paused fraud replay."""

import argparse
import json
import os
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import acceptance
import psycopg
import redis
import yaml


def snapshot(dsn, cache):
    with psycopg.connect(dsn) as db:
        predictions = db.execute("SELECT * FROM predictions ORDER BY txn_id").fetchall()
        release = db.execute("SELECT max(id) FROM releases").fetchone()[0]
        incidents = db.execute("SELECT * FROM incidents ORDER BY id").fetchall()
    return predictions, release, incidents, {key: cache.dump(key) for key in cache.scan_iter()}


def paused_state(dsn, cache):
    previous = None
    for _ in range(60):
        state = snapshot(dsn, cache)
        if state[0] and state[1] and state[3] and state == previous:
            return state
        time.sleep(2)
        previous = state
    raise RuntimeError("fraud replay did not reach a stable, populated state")


def verify(root, output):
    if not __debug__:
        raise RuntimeError("run without -O")
    # Never operate on the main Compose project, host ports, model registry or data.
    if root == acceptance.ROOT or not (root / "data/processed/sample/stream.parquet").exists():
        raise ValueError("prepare the sample in a separate disposable checkout")
    name = "fraud-check-" + secrets.token_hex(6)
    spec = yaml.safe_load((root / "compose.yaml").read_text())
    spec["name"] = name
    spec.pop("networks")
    services = spec["services"]
    for unused in ("grafana", "prometheus"):
        services.pop(unused)
    for value in services.values():
        value.pop("networks", None)
        value.pop("ports", None)
        if value["image"] == "ml-chaos-lab":
            value["image"] = "chaoslab-fraud-check:local"
    services["postgres"]["ports"] = ["127.0.0.1::5432"]
    services["redis"]["ports"] = ["127.0.0.1::6379"]
    with tempfile.NamedTemporaryFile(mode="w", dir=root, suffix=".json") as file:
        json.dump(spec, file)
        file.flush()
        env = os.environ | {
            "COMPOSE_PROJECT_NAME": name,
            "COMPOSE_FILE": file.name,
            "DATASET": "sample",
            "REPLAY_SPEED": "7200",
            "PYTHONPATH": str(root / "src"),
        }

        def compose(*args, capture=False):
            return subprocess.run(
                ["docker", "compose", *args],
                cwd=root,
                env=env,
                check=True,
                text=True,
                stdout=subprocess.PIPE if capture else None,
            ).stdout

        try:
            compose("build", "api")
            compose(
                "up",
                "-d",
                "--wait",
                "--wait-timeout",
                "180",
                "api",
                "worker",
                "monitor",
                "recovery",
            )
            pg = compose("port", "postgres", "5432", capture=True).strip()
            port = int(compose("port", "redis", "6379", capture=True).strip().split(":")[-1])
            dsn = f"postgresql://chaoslab:chaoslab@{pg}/chaoslab"
            cache = redis.Redis(host="127.0.0.1", port=port)
            compose("up", "-d", "replay")
            for _ in range(120):
                if snapshot(dsn, cache)[0]:
                    break
                time.sleep(1)
            # Restart from the broker's durable position, avoiding a wall-clock catch-up burst.
            compose("stop", "replay")
            before = paused_state(dsn, cache)
            acceptance.run(output)
            after = snapshot(dsn, cache)
            assert before == after, "churn changed paused fraud state"
            proof = {
                "predictions": len(before[0]),
                "release_id": before[1],
                "incidents": len(before[2]),
                "redis_keys": len(before[3]),
                "identical": True,
            }
            print("Verified unchanged fraud state", proof, flush=True)
            (output / "isolation.json").write_text(json.dumps(proof, indent=2) + "\n")
            compose("start", "replay")
            subprocess.run(
                [
                    sys.executable,
                    "deploy/drill.py",
                    "--config",
                    "configs/sample.yaml",
                    "--patience",
                    "420",
                ],
                cwd=root,
                env=env | {"DATABASE_URL": dsn},
                check=True,
            )
        finally:
            acceptance.teardown(compose)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--fraud-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    verify(args.fraud_root.resolve(), args.output.resolve())
