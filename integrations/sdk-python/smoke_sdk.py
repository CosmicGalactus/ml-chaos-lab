"""Exercise real batch delivery against the collector after integrations/smoke.py."""

import os

import httpx
from chaoslab_sdk import ChaosClient

URL = "http://127.0.0.1:8080"


def main():
    token = os.environ["CHAOSLAB_TOKEN_CHURN"]
    with ChaosClient(
        endpoint=URL,
        token=token,
        project="customer-churn",
        environment="staging",
        allowed_features=["tenure_months"],
    ) as client:
        for _ in range(2):
            assert (
                client.log_prediction(
                    event_id="sdk-1",
                    occurred_at="2026-01-01T12:00:00Z",
                    model_version="sdk-v1",
                    score=0.2,
                    predicted_class=0,
                    features={"tenure_months": 14, "excluded": "private"},
                )
                == "queued"
            )
            assert (
                client.log_label(
                    event_id="sdk-1", observed_at="2026-01-31T12:00:00Z", actual_class=0
                )
                == "queued"
            )
    stats = client.stats()
    assert stats["delivered"] == 4 and stats["features_removed"] == 2, stats
    summary = (
        httpx.get(
            URL + "/api/v1/projects/customer-churn/summary",
            headers={"Authorization": "Bearer " + token},
            trust_env=False,
            params={
                "environment": "staging",
                "model_version": "sdk-v1",
                "start": "2026-01-01T00:00:00Z",
                "end": "2026-02-01T00:00:00Z",
            },
        )
        .raise_for_status()
        .json()
    )
    assert summary["predictions"] == summary["matched"] == 1
    print("SDK delivered four events. One matched record persisted.")


if __name__ == "__main__":
    main()
