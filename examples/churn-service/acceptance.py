"""Run only against a new, disposable Compose project. Requires local Docker and httpx."""

import argparse
import json
import os
import secrets
import subprocess
import tempfile
import time
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from pathlib import Path

import httpx
from send_outcomes import EARLY, PROJECT, backfill, collector, event, outcome, subscription, write

ROOT = Path(__file__).resolve().parents[2]
LAB = ROOT / "integrations"


def prediction(row, response, project=PROJECT):
    result = response["result"]
    return event(row, project) | {
        "occurred_at": row["occurred_at"],
        "model_version": response["version"],
        "task": "binary_classification",
        "predicted_class": result["will_leave"],
        "score": result["churn_probability"],
        "threshold": 0.5,
        "features": {
            "tenure_months": row["months_active"],
            "monthly_charges": row["monthly_fee"],
            "plan": row["plan"],
        },
    }


def summary(client, clock, project=PROJECT, **extra):
    params = {
        "environment": "staging",
        "model_version": "subscription-v1",
        "start": (clock - timedelta(days=45)).isoformat(),
        "end": clock.isoformat(),
        **extra,
    }
    return client.get(f"/projects/{project}/summary", params=params).raise_for_status().json()


def score(client, rows):
    replies = []
    for row in rows:
        reply = client.post("/score", json=row).raise_for_status().json()
        assert reply["inference_id"] == row["inference_id"]
        replies.append(reply)
    return replies


def stats(client):
    return client.get("/health").raise_for_status().json()["telemetry"]


def monitor(compose, app, main, early, clock):
    rows = [subscription(i, clock) for i in range(1000)]
    compose("up", "-d", "--no-build", "--wait", "churn", CHURN_TELEMETRY="off")
    golden = score(app, rows[:25])
    assert stats(app) is None
    compose("up", "-d", "--no-build", "--wait", "collector", "churn")
    results = score(app, rows)
    assert results[:25] == golden
    deadline = time.monotonic() + 90
    while stats(app)["pending"] and time.monotonic() < deadline:
        time.sleep(0.2)
    assert stats(app)["delivered"] == 1000, stats(app)
    retries = [prediction(rows[i], results[i]) for i in range(100)]
    write(main, "prediction", retries, 200)
    assert summary(main, clock)["predictions"] == 1000
    backfill(main, clock)
    report = summary(main, clock)
    assert [
        report[k] for k in ("predictions", "mature", "matched", "overdue", "pending", "positives")
    ] == [1000, 900, 800, 100, 100, 168], report
    assert report["coverage"] == 800 / 900
    assert summary(main, clock, as_of=report["as_of"]) == report
    # Independently check the ten corrected records rather than only aggregate counts.
    revisions = compose(
        "exec",
        "-T",
        "db",
        "psql",
        "-U",
        "external_owner",
        "-d",
        "external_events",
        "-Atc",
        "SELECT event_id FROM external_v1.label_revisions WHERE project='customer-churn' AND revision=2 AND payload->>'actual_class'='1'",
        capture=True,
    )
    assert set(revisions.splitlines()) == {row["inference_id"] for row in rows[:10]}
    print("monitoring", report, flush=True)
    write(early, "label", [outcome(i, clock, project=EARLY) for i in range(20)])
    before = summary(early, clock, EARLY)
    assert before["project_unmatched_labels"] == 20 and before["predictions"] == 0
    write(early, "prediction", [p | {"project": EARLY} for p in retries[:20]])
    after = summary(early, clock, EARLY)
    assert after["project_unmatched_labels"] == 0 and after["matched"] == 20
    report.pop("as_of")
    assert summary(main, clock).items() >= report.items()
    compose("stop", "collector")
    compose("up", "-d", "--no-build", "--wait", "churn", CHURN_QUEUE_SIZE="1")
    assert score(app, rows[:25]) == golden
    drops = stats(app)["dropped"]
    assert drops > 0
    print("Collector stopped. Unchanged golden predictions, dropped events", drops, flush=True)
    # Leave the drained scorer stopped. Only the collector and private replica are
    # needed during replay, and the observed endpoint must receive no test traffic.
    compose("stop", "churn")
    compose("up", "-d", "--no-build", "--wait", "collector")
    return {
        "summary": report,
        "golden": len(golden),
        "prediction_retries": 100,
        "label_retries": 20,
        "corrected": 10,
        "early_matched": after["matched"],
        "outage_drops": drops,
    }


@contextmanager
def disposable_stack(compose):
    original = None
    try:
        yield
    except BaseException as exc:
        original = exc
        raise
    finally:
        try:
            compose("down", "--volumes")
        except (OSError, subprocess.SubprocessError) as cleanup:
            if original is None:
                raise
            original.add_note(f"Compose cleanup also failed: {cleanup}")


def run(output):
    if not __debug__:
        raise RuntimeError("acceptance assertions require Python without -O")
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    clock = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
    env = os.environ.copy()
    for key in (
        "EXTERNAL_DB_PASSWORD",
        "EXTERNAL_WRITER_PASSWORD",
        "CHAOSLAB_TOKEN_CHURN",
        "CHAOSLAB_TOKEN_EARLY",
    ):
        env[key] = secrets.token_hex(24)
    env.update(CHURN_TELEMETRY="on", CHURN_QUEUE_SIZE="2000", CHURN_REPORTS=str(output))
    with tempfile.TemporaryDirectory(dir=LAB) as temp:
        config = Path(temp) / "projects.json"
        projects = json.loads((LAB / "projects.example.json").read_text())
        projects.append(projects[0] | {"project": EARLY, "token_env": "CHAOSLAB_TOKEN_EARLY"})
        config.write_text(json.dumps(projects))
        overlay = Path(temp) / "override.json"
        overlay.write_text(
            json.dumps(
                {
                    "services": {
                        "collector": {
                            "environment": {"CHAOSLAB_TOKEN_EARLY": "${CHAOSLAB_TOKEN_EARLY}"},
                            "volumes": [f"{config}:/config/projects.json:ro"],
                        }
                    }
                }
            )
        )
        command = [
            "docker",
            "compose",
            "-p",
            "churn-check-" + secrets.token_hex(6),
            "-f",
            str(LAB / "compose.yaml"),
            "-f",
            str(overlay),
            "--profile",
            "experiment",
        ]

        def compose(*args, capture=False, **updates):
            return subprocess.run(
                [*command, *args],
                env=env | updates,
                check=True,
                text=True,
                stdout=subprocess.PIPE if capture else None,
            ).stdout

        with (
            disposable_stack(compose),
            httpx.Client(base_url="http://127.0.0.1:8100", timeout=30, trust_env=False) as app,
            collector(env["CHAOSLAB_TOKEN_CHURN"]) as main,
            collector(env["CHAOSLAB_TOKEN_EARLY"]) as early,
        ):
            evidence = monitor(compose, app, main, early, clock)
            compose("run", "--rm", "--user", f"{os.getuid()}:{os.getgid()}", "runner")
            replay = json.loads(next(output.glob("*/report.json")).read_text())
            assert replay["model_version"] == "subscription-v1"
            assert [
                replay[k]
                for k in (
                    "calls_attempted",
                    "affected_rows",
                    "successful_pairs",
                    "affected_pairs",
                    "control_flips",
                )
            ] == [200, 30, 100, 30, 0]
            assert summary(main, clock).items() >= evidence["summary"].items()
            assert summary(early, clock, EARLY)["matched"] == 20
            evidence.update(replay=replay, clock=clock.isoformat())
            (output / "acceptance.json").write_text(json.dumps(evidence, indent=2) + "\n")
            print("Verified observed and isolated churn traffic", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
