# ML Chaos Lab Python SDK

Log binary predictions and delayed outcomes from an application that already serves a model. The SDK has no dependencies on MLflow, model libraries, the fraud simulator or the collector server.

Use Python 3.12 or later. From the repository root install the two local packages in the caller's environment.

```sh
python -m pip install ./integrations/contracts ./integrations/sdk-python
```

Follow [the collector quickstart](../../docs/external-models.md) to start a local collector. Export the staging token for the Python process. Create one client per application worker **after forking**, reuse it across requests and call close during application shutdown. A context manager is convenient for scripts.

```python
import os
from datetime import UTC, datetime
from uuid import uuid4

from chaoslab_sdk import ChaosClient

with ChaosClient(
    endpoint="http://127.0.0.1:8080",
    token=os.environ["CHAOSLAB_TOKEN_CHURN"],
    project="customer-churn",
    environment="staging",
    allowed_features={"tenure_months", "monthly_charges"},
) as client:
    event_id = str(uuid4())  # keep with the business record for later outcome reporting
    status = client.log_prediction(
        event_id=event_id,
        occurred_at=datetime.now(UTC),
        model_version="churn-v1",
        score=0.81,
        predicted_class=1,
        threshold=0.65,
        features={"tenure_months": 4, "monthly_charges": 78.50},
        latency_ms=12.4,
    )
print(status, client.stats())
```

In a separate outcome job, initialize a client with the same project and environment and use the persisted inference ID. Record the time the outcome became known. Increase the revision when issuing a correction. Use identical IDs, timestamps and payloads for retries.

```python
client.log_label(
    event_id=event_id,
    observed_at=outcome_time,
    actual_class=1,
    revision=1,
)
```

## Delivery behavior

Both methods return immediately after local work. Keep the customer's prediction independent of the return value. Explicitly configure feature names. The default exports none. An allowlisted feature with a null value remains present. Excluded names are never serialized. Use a distinct project token for each environment and HTTPS outside local development.

| Result | Meaning |
|---|---|
| queued | Validated and copied into the in-memory queue |
| filtered | Client disabled with enabled=False |
| invalid | Unusable event or event larger than the 64 KiB item limit |
| dropped | Client closing, or queue item/byte budget reached |

The defaults are queue_size=2000, queue_bytes=8388608, batch_size=50, flush_interval=1 second, request_timeout=2 seconds per HTTP operation and max_attempts=3. In-flight entries count toward both queue limits. Each HTTP batch contains at most 100 events and 1 MiB. Requests never follow redirects. Transient failures including 408, 429 and server errors are retried with bounded backoff. Successful and permanent item results are removed from retries. Duplicate acknowledgements count as delivered. A conflict is a permanent failure.

Use client.stats() to inspect queued, delivered, failed, retried, invalid, filtered, dropped, features_removed, pending, pending_bytes and oldest_age_seconds. The queued counter is cumulative. The pending count includes the batch in flight. Retried counts event attempts. The sender updates delivery counters at the end of a batch.

flush(timeout=5) waits for the events already accepted when called. A true return means they finished processing, including failures. Inspect the counters before marking a backfill complete. close(timeout=5) also stops new submissions. A false return means work may continue in the daemon thread. An abrupt process exit can lose buffered events. Retain a durable source for important outcomes and replay the affected input batch with its original IDs if delivery is uncertain.

## Verification

Run the following from the repository root with the SDK installed.

```sh
python -m pip install pytest
python -m pytest -q integrations/sdk-python/tests
python integrations/sdk-python/benchmark.py
```

The microbenchmark times 5,000 calls per mode with a simulated background transport. It measures caller-side logging latency, excluding model inference, network completion and shutdown. The outage ends before draining. The queue is enlarged to fit the test. The separate saturation test verifies that a blocked transport and full queue leave inference responsive.

The external-models workflow runs integrations/sdk-python/smoke_sdk.py against a fresh local stack after the collector smoke test. It submits a prediction and outcome twice, checks delivery acknowledgements and verifies that only one matched prediction appears.
