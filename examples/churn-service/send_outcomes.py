"""Synthetic event source and delayed outcome backfill. All times derive from one UTC clock."""

import argparse
import os
from datetime import UTC, datetime, timedelta
from uuid import NAMESPACE_URL, uuid5

import httpx

PROJECT = "customer-churn"
EARLY = "churn-early"
API = "http://127.0.0.1:8080/api/v1"
HORIZON = timedelta(days=30)


def subscription(i, clock):
    return {
        "inference_id": str(uuid5(NAMESPACE_URL, f"urn:synthetic:churn:{clock.isoformat()}:{i}")),
        "occurred_at": (clock - timedelta(days=40 if i < 900 else 5, seconds=i)).isoformat(),
        "months_active": (i * 13) % 72,
        "monthly_fee": float(20 + i * 37 % 130),
        "plan": "annual" if i % 3 == 0 else "monthly",
    }


def event(row, project=PROJECT):
    return {
        "project": project,
        "environment": "staging",
        "schema_version": 1,
        "event_id": row["inference_id"],
    }


def outcome(i, clock, *, corrected=False, project=PROJECT):
    row = subscription(i, clock)
    observed = datetime.fromisoformat(row["occurred_at"]) + HORIZON
    if corrected:
        observed += timedelta(hours=1)
    if observed > clock:
        raise ValueError("the 30-day horizon is incomplete")
    truth = int(i < 10 or i % 5 == 0)
    return event(row, project) | {
        "observed_at": observed.isoformat(),
        "revision": 2 if corrected else 1,
        "actual_class": 0 if i < 10 and not corrected else truth,
    }


def write(client, kind, events, expected=201):
    for start in range(0, len(events), 100):
        batch = events[start : start + 100]
        result = (
            client.post(
                "/events/batch", json={"items": [{"kind": kind, "event": e} for e in batch]}
            )
            .raise_for_status()
            .json()
        )
        if result["results"] != [{"index": i, "status": expected} for i in range(len(batch))]:
            raise RuntimeError(f"unexpected {kind} acknowledgements at offset {start}")


def backfill(client, clock):
    labels = [outcome(i, clock) for i in reversed(range(800))]
    write(client, "label", labels)
    write(client, "label", labels[:20], 200)
    write(client, "label", [outcome(i, clock, corrected=True) for i in range(10)])


def collector(token):
    return httpx.Client(
        base_url=API, headers={"Authorization": "Bearer " + token}, timeout=30, trust_env=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="One-shot backfill for a fresh synthetic cohort")
    parser.add_argument("--clock", required=True, type=datetime.fromisoformat)
    args = parser.parse_args()
    if args.clock.tzinfo is None:
        parser.error("use a timestamp with a UTC offset")
    with collector(os.environ["CHAOSLAB_TOKEN_CHURN"]) as client:
        backfill(client, args.clock.astimezone(UTC))
