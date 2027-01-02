# Thirty-day subscription cancellation demo

This example represents a company that already has a binary classifier. It trains a small logistic regression on 600 seeded synthetic subscriptions at startup. Its model uses tenure, monthly fee and plan. The fixture demonstrates delivery and isolation. Its accuracy has no business interpretation.

## Score without ML Chaos Lab

Use Python 3.13. From this directory, create an independent environment and run the app.

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
uvicorn service:create_app --factory --host 127.0.0.1 --port 8100
```

From a second shell, send a subscription to the model.

```sh
curl -fsS http://127.0.0.1:8100/score -H 'Content-Type: application/json' \
  -d '{"months_active":8,"monthly_fee":69.5,"plan":"monthly"}'
```

The response includes inference_id, version, result.churn_probability and result.will_leave. The threshold is 0.5. Store the returned UUID with the original business record. For retries, supply the same inference_id and timezone-aware occurred_at on every request, including the first. The demo accepts backdated times for replay. A deployed service should obtain event times from its trusted application clock. Never put a customer identifier into the event.

Stop this standalone process before starting Compose. To run the isolated tests, add the test dependencies in the same virtual environment.

```sh
python -m pip install -r telemetry.txt pytest httpx2
python -m pytest -q tests
```

## Add monitoring

Run the [external quickstart](../../docs/external-models.md#start-the-local-example) from the repository root. It creates integrations/.env, builds the observed service and collector, and starts a dedicated database. Repeat the same curl command. GET /health on port 8100 shows SDK counters, including pending, delivered, failed and dropped events.

The observed image installs the contracts and SDK. The application creates one client at startup, calls log_prediction after scoring, then drains it on shutdown. See [service.py](service.py) and the [SDK example](../../integrations/sdk-python/README.md). Only tenure_months, monthly_charges and plan leave this demo as features. To disable logging while keeping scoring available, run the following from the repository root.

```sh
CHURN_TELEMETRY=off docker compose -f integrations/compose.yaml up -d --no-deps --wait churn
```

Repeat without the environment override to re-enable the SDK. The queue is in memory. A prolonged outage can lose telemetry. Preserve original events in a durable system for backfill. A real outcomes job should report a cancellation when known, and report a negative only once the full 30 days have elapsed. [send_outcomes.py](send_outcomes.py) is a one-shot synthetic job for the acceptance cohort only.

## Run the isolated experiment

With integrations/.env present, run these commands from the repository root. The experiment profile builds a second copy of the classifier without the SDK. Its only network is internal to the runner and replica. Neither container receives a collector token. The observed application and the replica share no state.

```sh
mkdir -p integrations/reports
docker compose -f integrations/compose.yaml --profile experiment build churn-replica runner
docker compose -f integrations/compose.yaml --profile experiment run --rm \
  --user "$(id -u):$(id -g)" runner
```

Each run creates report.json and summary.txt under integrations/reports in a unique directory. The [example report](example-report.json) covers 100 baseline calls and 100 paired calls. Thirty fees were multiplied by 100. Twenty decisions flipped and all 70 unmodified controls stayed stable. Timing depends on the host. Detection and remedy time are unmeasured. No recovery is triggered on this model.

Stop the external services and keep their database with the following command. Add --volumes only for disposable example data you intend to discard. Reports live in a separate bind mount.

```sh
docker compose -f integrations/compose.yaml --profile experiment down
```

## Verify the entire path

Use a local Docker engine on Linux or macOS. Leave ports 8080 and 8100 free. Build all four images as above, then stop the interactive stack. From the repository root, use an environment containing httpx 0.28 or later and choose a fresh output directory.

```sh
python examples/churn-service/acceptance.py --output /tmp/churn-proof
```

The check creates a randomly named Compose project, supplies temporary credentials and removes its own volumes on exit. It fixes the cohort clock at UTC midnight for the run. All 1,000 predictions have stable UUIDs and event times relative to that clock. The collector uses its actual receipt clock. The script repeats a summary at the exact returned as_of time.

| Check | Expected result |
|---|---|
| SDK disabled, enabled and collector stopped | Same 25 reference responses, with visible drops during the outage |
| 1,000 SDK writes plus 100 identical HTTP retries | 1,000 unique predictions |
| 900 mature and 100 recent predictions | 800 matched, 100 overdue after 48 hours of grace, 100 pending |
| Reverse-order labels, 20 duplicate writes, 10 corrections | 168 effective positives and ten verified revision-two IDs |
| Separate project with 20 early labels | All 20 match when predictions arrive |
| Isolated experiment | 100 complete pairs, 30 affected, unchanged observed summary |

For the combined check, use the repository's fraud development environment and a fresh output directory instead. The wrapper trains the sample and shuffled model in a temporary archive of the current commit. It needs no pre-existing fraud data or running fraud services.

```sh
bash examples/churn-service/verify.sh /tmp/churn-and-fraud-proof
```

The script starts a separate fraud project with dynamic loopback database ports. It stops replay after scoring begins, compares every prediction, the release ID, incidents and Redis state across the entire churn check, then restarts replay from its durable position. The existing drill must automatically roll back the bad model and reconcile every purchase and label. Inspect acceptance.json, isolation.json, the replay subdirectory and the drill's terminal output. A successful exit confirms the drill finished.
