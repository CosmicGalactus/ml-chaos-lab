"""Use a dedicated throwaway PostgreSQL database with a name ending in _test."""

import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime, timedelta
from pathlib import Path
from secrets import token_hex

import psycopg
import pytest
from chaoslab_collector.app import create_app
from chaoslab_collector.config import Project, Settings
from chaoslab_collector.migrate import migrate
from chaoslab_collector.store import connect
from fastapi.testclient import TestClient

FIXTURES = Path(__file__).parents[2] / "contracts/tests/fixtures"
PRED = json.loads((FIXTURES / "prediction.json").read_text())
LABEL = json.loads((FIXTURES / "label.json").read_text())
POST = "/api/v1/predictions"
LABELS = "/api/v1/labels"
BATCH = "/api/v1/events/batch"
SCRAPE = token_hex(32)
SUMMARY = "/api/v1/projects/customer-churn/summary"


def params():
    return {
        "environment": "staging",
        "model_version": "churn-v1",
        "start": "2026-01-01T00:00:00Z",
        "end": "2026-02-01T00:00:00Z",
    }


@pytest.fixture
def auth(monkeypatch):
    projects, headers = [], []
    for n, (name, env) in enumerate(
        [("customer-churn", "staging"), ("other", "staging"), ("customer-churn", "production")]
    ):
        var = f"CHAOSLAB_TOKEN_{n}"
        token = token_hex(32)
        monkeypatch.setenv(var, token)
        headers.append({"Authorization": "Bearer " + token})
        projects.append(
            Project(
                project=name,
                environment=env,
                token_env=var,
                features=set(PRED["features"]),
                horizon_hours=24 * 30,
                grace_hours=24,
                min_samples=1,
                min_positives=1,
                min_coverage=0.5,
                positive_class="churn",
            )
        )
    return projects, headers


@pytest.fixture
def database():
    dsn = os.environ.get("EXTERNAL_TEST_DATABASE_URL")
    if not dsn:
        if os.environ.get("CI"):
            pytest.fail("CI requires EXTERNAL_TEST_DATABASE_URL")
        pytest.skip("requires EXTERNAL_TEST_DATABASE_URL")
    with connect(dsn) as db:
        assert db.info.dbname.endswith("_test")
    migrate(dsn)
    migrate(dsn)
    with connect(dsn) as db:
        db.execute("TRUNCATE external_v1.predictions, external_v1.label_revisions")
    return dsn


@pytest.fixture
def client(database, auth):
    projects, headers = auth
    with TestClient(
        create_app(Settings(database, projects, metrics_token=SCRAPE)), headers=headers[0]
    ) as c:
        yield c


def test_config_requires_explicit_scope(auth, monkeypatch, tmp_path):
    projects, _ = auth
    with pytest.raises(ValueError):
        Settings("unused", [projects[0], projects[0]])
    monkeypatch.delenv("EXTERNAL_DATABASE_URL", raising=False)
    monkeypatch.setenv("DATABASE_URL", "fraud")
    (tmp_path / "projects.json").write_text("[]")
    monkeypatch.setenv("EXTERNAL_PROJECTS_FILE", str(tmp_path / "projects.json"))
    with pytest.raises(KeyError, match="EXTERNAL_DATABASE_URL"):
        Settings.load()


def test_scope_and_size_checked_before_storage(auth):
    projects, headers = auth
    with TestClient(create_app(Settings("unused", projects))) as c:
        assert c.get("/health/live").status_code == 200
        assert c.post(POST, json=PRED).status_code == 401
        for wrong in headers[1:]:
            assert c.post(POST, json=PRED, headers=wrong).status_code == 403
            assert c.get(SUMMARY, params=params(), headers=wrong).status_code == 403
        c.headers.update(headers[0])
        assert c.post(POST, json=PRED | {"features": {"unknown": "private"}}).status_code == 403
        invalid = c.post(POST, json=PRED | {"score": "private"})
        assert invalid.status_code == 422 and "private" not in invalid.text
        assert (
            c.post(
                POST, content=b"x" * 65537, headers={"content-type": "application/json"}
            ).status_code
            == 413
        )
        assert c.post(BATCH, json={"items": [{}] * 101}).status_code == 422
        assert c.post(BATCH, json={"items": ["a" * (1024**2)]}).status_code == 413
        assert c.get("/openapi.json").status_code == 200


def test_outage(auth, monkeypatch):
    projects, headers = auth

    def down(*args):
        raise psycopg.OperationalError("internal detail")

    monkeypatch.setattr("chaoslab_collector.store.connect", down)
    with TestClient(create_app(Settings("unused", projects)), headers=headers[0]) as c:
        assert c.get("/health/ready").status_code == 503
        assert c.get("/health/live").status_code == 200
        result = c.post(POST, json=PRED)
        assert result.status_code == 503 and "internal detail" not in result.text


def test_duplicate_race(client):
    assert client.get("/health/ready").status_code == 200
    with ThreadPoolExecutor(max_workers=5) as pool:
        codes = list(pool.map(lambda _: client.post(POST, json=PRED).status_code, range(5)))
    assert sorted(codes) == [200] * 4 + [201]
    assert client.post(POST, json=PRED | {"score": 0.3}).status_code == 409
    assert (
        client.post(POST, json=PRED | {"occurred_at": "2026-01-01T17:30:00+05:30"}).status_code
        == 200
    )
    assert client.get(SUMMARY, params=params()).json()["predictions"] == 1


def test_out_of_order_and_as_of(client):
    v2 = LABEL | {"revision": 2}
    assert client.post(LABELS, json=v2).status_code == 201
    assert client.get(SUMMARY, params=params()).json()["project_unmatched_labels"] == 1
    assert client.post(POST, json=PRED).status_code == 201
    assert client.post(LABELS, json=LABEL | {"actual_class": 0}).status_code == 201
    assert client.post(LABELS, json=v2).status_code == 200
    assert client.post(LABELS, json=LABEL).status_code == 409
    snapshot = client.get(SUMMARY, params=params()).json()
    before = params() | {"as_of": snapshot["as_of"]}
    assert client.post(LABELS, json=LABEL | {"revision": 3, "actual_class": 0}).status_code == 201
    old = client.get(SUMMARY, params=before).json()
    assert old == snapshot
    assert old["recall"] == 1 and old["matched"] == 1 and old["project_unmatched_labels"] == 0
    assert (
        old["average_precision"] is None
        and old["unavailable"]["average_precision"] == "single_class"
    )
    assert client.get(SUMMARY, params=params()).json()["positives"] == 0
    assert (
        client.get(SUMMARY, params=params() | {"as_of": "2026-01-02T00:00:00Z"}).json()[
            "predictions"
        ]
        == 0
    )


def test_project_identity(client, auth):
    projects, headers = auth
    for i, p in enumerate(projects):
        prediction = PRED | {
            "project": p.project,
            "environment": p.environment,
            "predicted_class": int(i == 0),
        }
        assert client.post(POST, json=prediction, headers=headers[i]).status_code == 201
    assert client.post(LABELS, json=LABEL).status_code == 201
    assert client.get(SUMMARY, params=params()).json()["matched"] == 1
    assert (
        client.get(
            SUMMARY, params=params() | {"environment": "production"}, headers=headers[2]
        ).json()["matched"]
        == 0
    )
    assert (
        client.get(SUMMARY, params=params() | {"model_version": "another"}).json()["predictions"]
        == 0
    )


def test_mixed_batch(client):
    second = PRED | {"event_id": "second", "score": 0.01, "predicted_class": 0}
    events = [PRED, PRED, PRED | {"score": 0.25}, second, {}, PRED | {"environment": "test"}]
    items = [{"kind": "prediction", "event": p} for p in events]
    items += [
        {"kind": "label", "event": l}
        for l in [LABEL, LABEL | {"event_id": "second", "actual_class": 0}]
    ]
    response = client.post(BATCH, json={"items": items})
    assert [v["status"] for v in response.json()["results"]] == [
        201,
        200,
        409,
        201,
        422,
        403,
        201,
        201,
    ]
    metrics = client.get(SUMMARY, params=params()).json()
    assert metrics["precision"] == metrics["recall"] == metrics["average_precision"] == 1
    assert metrics["matched"] == 2 and metrics["positive_share"] == 0.5
    assert (
        'external_events_total{status="201"} 4.0'
        in client.get("/metrics", headers={"Authorization": "Bearer " + SCRAPE}).text
    )


def test_batch_rollback_on_database_failure(client, monkeypatch):
    from chaoslab_collector import store

    original = store.insert

    def interrupted(db, event):
        if event.event_id == "second":
            raise psycopg.OperationalError("simulated failure")
        return original(db, event)

    monkeypatch.setattr(store, "insert", interrupted)
    items = [{"kind": "prediction", "event": p} for p in [PRED, PRED | {"event_id": "second"}]]
    assert client.post(BATCH, json={"items": items}).status_code == 503
    monkeypatch.setattr(store, "insert", original)
    assert client.post(POST, json=PRED).status_code == 201


def test_coverage_and_time_boundaries(client):
    now = datetime.now(UTC)
    for index, hours in enumerate([1, 721, 800, 801]):
        occurred = (now - timedelta(hours=hours)).isoformat()
        event = PRED | {"event_id": str(index), "occurred_at": occurred, "features": {}}
        assert client.post(POST, json=event).status_code == 201
    query = params() | {"start": (now - timedelta(days=40)).isoformat(), "end": now.isoformat()}
    result = client.get(SUMMARY, params=query).json()
    assert (result["pending"], result["waiting_in_grace"], result["overdue"]) == (1, 1, 2)
    assert result["missing_features"]["tenure_months"] == 4
    assert result["precision"] is None and result["coverage"] == 0


@pytest.mark.parametrize(
    "change",
    [
        "ALTER TABLE external_v1.predictions DROP COLUMN model_version",
        "ALTER TABLE external_v1.label_revisions ALTER COLUMN revision TYPE bigint",
        "ALTER TABLE external_v1.predictions DROP CONSTRAINT predictions_pkey",
        "ALTER TABLE external_v1.predictions ADD COLUMN mandatory text NOT NULL",
        "ALTER TABLE external_v1.label_revisions ALTER COLUMN observed_at DROP NOT NULL",
    ],
)
def test_incompatible_schema_blocks_readiness(database, change):
    from chaoslab_collector.schema import IncompatibleSchema
    from chaoslab_collector.store import ready

    with connect(database) as db:
        with db.transaction(force_rollback=True):
            db.execute(change)
            with pytest.raises(IncompatibleSchema):
                ready(db)
        ready(db)


def test_compatible_migration_preserves_retries_and_outcomes(client, database):
    assert client.post(POST, json=PRED).status_code == 201
    assert client.post(LABELS, json=LABEL).status_code == 201
    with connect(database) as db:
        db.execute("ALTER TABLE external_v1.predictions ADD COLUMN IF NOT EXISTS note text")
    migrate(database)
    assert client.get("/health/ready").status_code == 200
    assert client.post(POST, json=PRED).status_code == 200
    assert client.post(LABELS, json=LABEL).status_code == 200
    assert client.get(SUMMARY, params=params()).json()["matched"] == 1


def test_readiness_returns_unavailable_for_incompatible_database(client, monkeypatch):
    from chaoslab_collector import store
    from chaoslab_collector.schema import IncompatibleSchema

    def incompatible(_db):
        raise IncompatibleSchema("incompatible")

    monkeypatch.setattr(store, "check_schema", incompatible)
    assert client.get("/health/ready").status_code == 503
    assert client.get("/health/live").status_code == 200


def test_metrics_require_dedicated_credentials(auth):
    projects, headers = auth
    with pytest.raises(ValueError):
        Settings("unused", projects, metrics_token=headers[0]["Authorization"].split()[1])
    operator = {"Authorization": "Bearer " + SCRAPE}
    with TestClient(create_app(Settings("unused", projects))) as disabled:
        assert disabled.get("/metrics", headers=operator).status_code == 401
    with TestClient(create_app(Settings("unused", projects, metrics_token=SCRAPE))) as c:
        assert c.get("/metrics").status_code == 401
        for project in headers:
            assert c.get("/metrics", headers=project).status_code == 401
        assert c.get("/metrics", headers=operator).status_code == 200
        assert c.post(POST, json=PRED, headers=operator).status_code == 401


def test_project_unmatched_count_includes_matches_to_other_versions(client):
    assert client.post(LABELS, json=LABEL).status_code == 201
    assert client.post(POST, json=PRED).status_code == 201
    summary = client.get(SUMMARY, params=params() | {"model_version": "another"}).json()
    assert summary["predictions"] == summary["project_unmatched_labels"] == 0


def test_exact_window_limit_and_overflow(client, monkeypatch):
    from chaoslab_collector import store

    monkeypatch.setattr(store, "MAX_WINDOW_ROWS", 1)
    assert client.post(POST, json=PRED).status_code == 201
    assert client.get(SUMMARY, params=params()).json()["predictions"] == 1
    assert client.post(POST, json=PRED | {"event_id": "second"}).status_code == 201
    assert client.get(SUMMARY, params=params()).status_code == 422


def test_unmatched_revision_moves_between_windows(client):
    assert client.post(LABELS, json=LABEL).status_code == 201
    january = client.get(SUMMARY, params=params()).json()
    assert january["project_unmatched_labels"] == 1
    corrected = LABEL | {"revision": 2, "observed_at": params()["end"]}
    assert client.post(LABELS, json=corrected).status_code == 201
    february = params() | {"start": params()["end"], "end": "2026-03-01T00:00:00Z"}
    historical = params() | {"as_of": january["as_of"]}
    for query, expected in [(params(), 0), (february, 1), (historical, 1)]:
        assert client.get(SUMMARY, params=query).json()["project_unmatched_labels"] == expected


def test_window_overflow_stops_before_fetching_details():
    from unittest.mock import Mock

    from chaoslab_collector import store

    db = Mock()
    db.execute.return_value.fetchone.return_value = (1,)
    now = datetime.now(UTC)
    with pytest.raises(store.WindowTooLarge):
        store._snapshot(
            db, Mock(spec=["project", "environment"]), "v1", now - timedelta(days=1), now, now
        )
    db.execute.return_value.fetchall.assert_not_called()
