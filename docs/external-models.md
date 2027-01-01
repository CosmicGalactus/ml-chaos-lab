# Observe an external binary classifier

Run these commands from the repository root. A model team can submit prediction and outcome events over HTTP. The collector does not call the model, run experiments or trigger recovery. The original fraud API still runs on port 8000. Its worker remains the only recorder of streamed fraud purchases.

## Start the local example

Use Docker Compose with the separate file below. On first use, generate local development values once. Keep the same database passwords for the lifetime of the example volume. The Postgres entrypoint creates the writer role only when initializing a new volume.

```sh
if [ ! -e integrations/.env ]; then
  ( umask 077
    printf 'EXTERNAL_DB_PASSWORD=%s\n' "$(openssl rand -hex 24)"
    printf 'EXTERNAL_WRITER_PASSWORD=%s\n' "$(openssl rand -hex 24)"
    printf 'CHAOSLAB_TOKEN_CHURN=%s\n' "$(openssl rand -hex 24)"
  ) > integrations/.env
fi
docker compose --env-file integrations/.env -f integrations/compose.yaml build collector churn
docker compose --env-file integrations/.env -f integrations/compose.yaml up -d --no-build --wait
curl -fsS http://127.0.0.1:8080/health/ready
```

The default example uses a project called customer-churn in staging. Its synthetic outcome means cancellation within 30 days. The service listens on localhost. The database has its own volume, no host port, and a separate migration process. The collector role can read and insert events. The database owner is only used for setup. Do not point this service at the fraud database.

## Record and inspect an inference

Use the same shell for the requests below. Each event in the example has an explicit schema version of 1. The token is local to the example project and environment. Only load a configuration file you created and trust.

```sh
. ./integrations/.env
api=http://127.0.0.1:8080/api/v1
auth="Authorization: Bearer $CHAOSLAB_TOKEN_CHURN"
for kind in prediction label; do
  curl -fsS "$api/${kind}s" -H "$auth" -H 'Content-Type: application/json' \
    --data-binary "@integrations/contracts/tests/fixtures/$kind.json"
  echo
done

curl -fsSG "$api/projects/customer-churn/summary" -H "$auth" \
  --data-urlencode environment=staging --data-urlencode model_version=churn-v1 \
  --data-urlencode start=2026-01-01T00:00:00Z --data-urlencode end=2026-02-01T00:00:00Z
```

Expect one matched prediction once the January 2026 example has matured. The fixture alone cannot meet the two-sample minimum. A null metric comes with a reason in `unavailable`. Repeat the requests and check that the count stays at one. Open [the local API documentation](http://127.0.0.1:8080/docs) for the generated request schemas.

## Event semantics

- Every inference has an opaque event ID. Give a different inference a new ID, even for the same customer. Keep IDs stable on retries. The key includes project and environment. Keep the model version immutable for an existing inference.
- Use ISO timestamps with a time zone. The collector records receipt in UTC separately from event time. A version 1 prediction requires a binary score between 0 and 1 and the actual class decision. Threshold and latency in milliseconds are optional. Do not include identifying fields. Only declared feature names are accepted. Null values and absent keys are different.
- Corrections use a higher positive integer revision. Revisions are append-only. Labels can arrive before predictions. Duplicate events return 200, new events 201 and conflicting content for the same identity 409. Compare the normalized event, including features, when troubleshooting a conflict.
- A batch is an object with 1–100 items. Each item has a kind of prediction or label and an event containing the corresponding single-event body. POST it to /api/v1/events/batch. A successful HTTP 200 contains results with a zero-based index and status for **every** item. Inspect those statuses before acknowledging the source. Valid neighbors are committed together. Database errors roll back all new items.
- Single requests are limited to 64 KiB and batches to 1 MiB. Oversized bodies return 413. Invalid data returns 422, missing or unknown authorization 401, and disallowed scope or feature names 403. A busy process returns 429 with a retry hint. Database failures return 503. Retry transient errors with bounded backoff and the same IDs.
- The prediction window includes start and excludes end. Omit as_of for the current collector time. Supply it explicitly for a historical report. The report uses the highest revision whose observation and receipt timestamps are both at or before as_of. An outcome earlier than its prediction is flagged and excluded. Unmatched label counts are project/environment-wide, using the label observation window because a label alone does not identify a model version. Only the latest eligible revision determines the observation window for each unmatched label.
- Pending predictions have yet to reach the horizon. Mature predictions are matched, waiting within grace, or overdue. Coverage is matched divided by mature. Metrics use mature matched records only. Insufficient coverage, samples or positives suppress quality metrics. Average precision needs both classes. Precision needs a positive decision. Score quality and served decisions are evaluated independently.
- The query supports up to 50,000 predictions per report. Narrow the time range for larger projects. The collector is designed for a local pilot. Before exposing it outside a private deployment, provide transport encryption, managed identities, retention limits and production capacity tests.

## Configure another project

Use integrations/projects.example.json as the format. Set one distinct environment variable per project/environment pair containing a random token of at least 32 printable non-space ASCII characters. Configure the approved feature set, label horizon and grace in hours, positive class description, minimum samples, minimum positives and minimum coverage. Restart the collector after changing configuration. The example thresholds are illustrative.

Outside Compose, install both packages with Python 3.13 in an isolated environment. Set EXTERNAL_DATABASE_URL to a dedicated PostgreSQL database and EXTERNAL_PROJECTS_FILE to the configuration path. Apply the migration as the database owner with `python -m chaoslab_collector.migrate`. Set EXTERNAL_GRANT_WRITER=yes during migration if the external_writer role already exists and needs the example grants. Start `uvicorn chaoslab_collector.app:create_app --factory --host 127.0.0.1 --port 8080` with the runtime role. Startup never falls back to the fraud DATABASE_URL.

Health and Prometheus endpoints are intended for the local network. /health/live checks the app. /health/ready checks the database schema. By default /metrics denies all requests. To enable scraping, set EXTERNAL_METRICS_TOKEN to a distinct random secret (generate with `openssl rand -hex 32`) in the collector environment and configure Prometheus with that bearer token. Reserve this credential for trusted operators. Project tokens cannot scrape metrics. /metrics reports write results, database errors, request duration and late and unmatched counts from the last requested summary per project/environment. These last-query values depend on the selected window and model.

## Test and stop

The integration workflow builds both wheels independently of the root package. Locally, use a fresh Python environment and disposable database.

```sh
python -m pip install ./integrations/contracts ./integrations/collector ./integrations/sdk-python ./integrations/runner pytest httpx2
python -m pytest -q integrations
```

Set EXTERNAL_TEST_DATABASE_URL to a disposable PostgreSQL database whose name ends in _test to run database tests. **The tests truncate the two external event tables in that database.** Without this variable, database tests skip locally and fail in CI. The original pytest command still collects the fraud suite under tests/.

Stop the example with the following command. It keeps the external volume for later and leaves the fraud project alone.

```sh
docker compose --env-file integrations/.env -f integrations/compose.yaml down
```

## Python callers

See the [Python SDK quickstart](../integrations/sdk-python/README.md) for non-blocking prediction logging, feature selection, delayed outcomes and shutdown semantics. Direct HTTP ingestion continues to work independently.

## Staging experiments

Follow the [paired replay guide](../integrations/runner/README.md) to test an isolated stateless replica. The runner is optional and writes only to its own output directory. The collector and SDK can operate without it.

## Independent churn service

The [churn demo](../examples/churn-service/README.md) serves a synthetic cancellation classifier on 127.0.0.1:8100. It includes an SDK-free mode, delayed outcomes, a private replica and a reproducible side-by-side fraud check. The experiment profile stays off during ordinary monitoring.

See the [release and rollback guide](external-release.md) before enabling monitoring beyond the demo.
