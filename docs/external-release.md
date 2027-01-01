# External model release and rollback

This release targets **local evaluation and isolated staging** for binary classifiers. The example stack uses loopback HTTP and synthetic data. Before real customer traffic, the operator owns authenticated transport, data retention and deletion, backups, workload capacity and the approved feature list. The replay runner belongs on a separate test network. It never makes production predictions or carries out recovery.

## Candidate checks

Start from a clean release commit on Linux or macOS with Python 3.13, Docker Compose v2 and the fraud development environment. Keep the original CI jobs enabled. The external workflow adds independent package tests and a separate side-by-side job. No command below publishes packages or deploys to a customer.

Use a **new throwaway PostgreSQL database**. The integration suite truncates its two external tables and temporarily alters their schema. Never point it at a shared database. The following example chooses a fresh container and a random loopback port. Run from the repository root, leaving ports 8080 and 8100 free.

```bash
(
  set -euo pipefail
  export POSTGRES_PASSWORD=$(openssl rand -hex 24)
  db=$(docker run -d --rm -p 127.0.0.1::5432 --tmpfs /var/lib/postgresql \
    -e POSTGRES_PASSWORD -e POSTGRES_USER=collector -e POSTGRES_DB=release_test postgres:18.7-alpine)
  trap 'docker stop "$db" >/dev/null' EXIT
  address=$(docker port "$db" 5432/tcp)
  export EXTERNAL_TEST_DATABASE_URL="postgresql://collector:$POSTGRES_PASSWORD@$address/release_test"
  python integrations/check_release.py --output ../candidate
)
bash integrations/verify_stack.sh ../candidate/wheels
```

Choose a new candidate directory every time. The checker builds four wheels, creates five clean environments, checks imports and dependencies, and records JUnit results and SDK caller latency. Empty or skipped suites fail the check. Use only the wheels whose SHA-256 digests match manifest.json. A manifest records the package checks alone. Keep the commit ID, Docker image IDs, benchmark and acceptance reports with the release record.

The stack check creates a new project and removes only that project's containers and volume. It checks v1 direct HTTP writes, SDK delivery, duplicate handling, as-of summaries, migration replay and collector replacement against persisted records. To exercise a previous compatible collector too, set PREVIOUS_COLLECTOR_IMAGE to its **local image tag or ID** before running verify_stack.sh. Keep the old image under its own immutable identifier. The default candidate tag is rebuilt.

Follow the [churn setup](../examples/churn-service/README.md) to create integrations/.env and build the experiment images. Stop any interactive demo before running the combined check.

```bash
docker compose -f integrations/compose.yaml --profile experiment build collector churn churn-replica runner
bash examples/churn-service/verify.sh ../combined-proof
```

The combined check uses the current commit's archived fraud code. It runs the existing drill after the external stack is gone. Require a zero exit code and inspect the terminal output as well as acceptance.json and isolation.json. Partial files alone do not establish completion.

| Gate | Required evidence |
|---|---|
| Fraud regression | Original CI test, platform and applicable Kubernetes jobs pass. Run Prefect separately in its own environment. The investigator stand-in must exercise all stored cases. |
| Data integrity | 1,000 unique predictions after retries, 800 matched labels, 100 overdue and 100 pending. Verify ten revisions and 20 label-first joins. |
| Failure isolation | Same 25 inference responses with telemetry off, on and unavailable. Drops are visible during the deliberate outage. |
| Experiment | 200 calls, 100 valid pairs, 30 affected and zero control flips. No change to the monitored summary. Detection and remedy times remain unmeasured. |
| Fraud isolation | Identical predictions, Redis state, release ID and incidents while paused. Automatic rollback and purchase/label reconciliation after resuming. |
| Compatibility | Same project, environment, event IDs and revision identities across restart. The previous supported collector can read and acknowledge retained records. |

## Compatibility boundaries

- The SDK and collector use the v1 contracts package in the range 0.1.x. Keep schema_version=1 and the existing wire fixtures. Unknown fields are rejected. Coordinate changes to required keys, types, label semantics or identity through a new contract version.
- The runner uses a named staging target and a separately configured response mapping. Freeze one model version for each run. Never use the monitoring endpoint as a staging target.
- Before a migration, back up the external database and verify restore in a separate environment. The migration uses a transaction and a dedicated connection. It refuses the fraud schema. It checks required column types, nullability and primary keys. Extra nullable columns and defaulted additions can coexist with v1. Readiness also requires read and insert rights. These checks cannot guarantee compatibility with arbitrary new constraints or triggers. Exercise the candidate and fallback image against a restored copy before deployment.
- Keep a known-good image, its matching project configuration, a durable event source and the prior application build. Use additive changes while both collectors must work. A new deployment must never rely on a destructive downgrade.

## Rollout

1. Start the empty collector. Confirm /health/live and /health/ready return 200. Use an isolated demo project for the acceptance run.
2. Enable one opt-in staging project. Compare its source event IDs and effective revisions with the collector. Check duplicates, delivery failures, pending age, drop counts and mature label coverage. Record model response latency with the SDK disabled and enabled under the same load. The SDK benchmark measures local logging cost only.
3. After approval, observe a small production cohort. Use a distinct token and an explicit feature allowlist. If sampling is necessary, select once using the opaque inference ID. Store the decision and sampling rate alongside that ID, and reuse the decision for every retry and outcome. For example, a stable one-percent cohort can use the following Python predicate.

```python
from hashlib import sha256

def selected(inference_id: str) -> bool:
    bucket = int.from_bytes(sha256(inference_id.encode()).digest()[:8], "big")
    return bucket < (1 << 64) // 100
```

4. Expand only when service latency, availability, event reconciliation, storage capacity and outcome coverage meet the team's approved limits. Report counts as sampled when applicable. Pause expansion on unexplained gaps. Never use the synthetic example's model metrics as customer evidence.

## Rollback

| Trigger | Action and validation |
|---|---|
| SDK affects scoring | Disable telemetry in the serving process and roll workers. In this demo use the command below. Repeat golden requests and check response latency against the recorded baseline. Recover missing events from the source. |
| Migration or ingestion failure | Stop new submissions, retain the external database and preserve its configuration. Check readiness with the known-good image on a restored copy. Replace the collector without running a downgrade, then retry original IDs and reconcile predictions and label revisions. |
| Unexpected staging target or version | Stop the named runner container first, then stop its replica. Wait for in-flight requests to settle. Verify no new traffic and retain the aborted report. Treat a missing report as incomplete. |
| Fraud regression | Block promotion. Stop the external project and return to the last verified application build. Rerun the original tests and drill with the external stack absent. Never reset fraud storage or broker offsets for this rollback. |

For the demo use a fixed Compose file from the repository root. Use a named runner so an operator can stop it from a second terminal.

```bash
CHURN_TELEMETRY=off docker compose -f integrations/compose.yaml up -d --no-deps --wait churn
mkdir -p integrations/reports
docker compose -f integrations/compose.yaml --profile experiment run --rm \
  --name churn-staging-check --user "$(id -u):$(id -g)" runner
```

During the run, stop the experiment from the second terminal with the following commands.

```bash
docker stop --time 30 churn-staging-check
docker compose -f integrations/compose.yaml --profile experiment stop churn-replica
```

For a collector-only rollback, keep the original project name, volume and credentials. Set PREVIOUS_COLLECTOR_IMAGE to a previously verified local image. Use Bash from the repository root.

```bash
(
  set -euo pipefail
  docker image inspect "${PREVIOUS_COLLECTOR_IMAGE:?export a verified local image}" >/dev/null
  override=$(mktemp)
  trap 'rm -f -- "$override"' EXIT
  printf '%s\n' 'services:' '  collector:' '    image: ${PREVIOUS_COLLECTOR_IMAGE}' > "$override"
  docker compose -f integrations/compose.yaml stop collector
  docker compose -f integrations/compose.yaml -f "$override" up -d --no-deps --no-build --wait collector
  curl -fsS http://127.0.0.1:8080/health/ready
)
```

Keep that override in the deployment configuration until the candidate is approved again. Use the same external project when stopping it. Never use down --volumes on retained data.
