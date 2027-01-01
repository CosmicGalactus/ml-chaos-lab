"""Reproducible caller-side microbenchmark. Transport runs in the background and is simulated."""

import json
from math import ceil
from time import perf_counter_ns

import httpx
from chaoslab_sdk import ChaosClient

COUNT = 5000


def measure(mode: str):
    def send(request):
        if mode == "unavailable":
            raise httpx.ConnectError("simulated outage")
        n = len(json.loads(request.content)["items"])
        return httpx.Response(
            200, json={"results": [{"index": i, "status": 201} for i in range(n)]}
        )

    elapsed = []
    with ChaosClient(
        endpoint="http://localhost:8080",
        token="benchmark",
        project="example",
        environment="test",
        allowed_features=["tenure"],
        transport=httpx.MockTransport(send),
        enabled=mode != "disabled",
        queue_size=COUNT,
    ) as client:
        for i in range(COUNT):
            started = perf_counter_ns()
            client.log_prediction(
                event_id=f"p{i}",
                occurred_at="2026-01-01T00:00:00Z",
                model_version="v1",
                score=0.75,
                predicted_class=1,
                features={"tenure": 12},
            )
            elapsed.append((perf_counter_ns() - started) / 1000)
        # End the simulated outage after the measured calls so cleanup stays bounded.
        if mode == "unavailable":
            mode = "recovered"
    elapsed.sort()
    return {f"p{p}_us": round(elapsed[ceil(COUNT * p / 100) - 1], 2) for p in (50, 95, 99)} | {
        "dropped": client.stats()["dropped"]
    }


if __name__ == "__main__":
    for case in ("disabled", "enabled", "unavailable"):
        print(case, measure(case))
