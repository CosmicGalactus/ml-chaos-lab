import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import UUID

import httpx
import pytest
import service
from fastapi.testclient import TestClient
from send_outcomes import backfill, outcome, subscription

CLOCK = datetime(2026, 6, 1, tzinfo=UTC)
HERE = Path(__file__).resolve().parents[1]


def test_service_without_lab():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
class NoLab:
    def find_spec(self, name, *args):
        if name.startswith('chaoslab'):
            raise AssertionError(name)
sys.meta_path.insert(0,NoLab())
import service
from fastapi.testclient import TestClient
with TestClient(service.create_app()) as app:
    assert app.post('/score',json={'months_active':1,'monthly_fee':75,'plan':'annual'}).status_code==200
""",
        ],
        cwd=HERE,
        check=True,
        env=os.environ | {"CHURN_TELEMETRY": "off"},
    )


def test_reproducible_and_optional(monkeypatch):
    monkeypatch.setenv("CHURN_TELEMETRY", "off")
    row = subscription(1, CLOCK)
    with TestClient(service.create_app()) as app:
        expected = app.post("/score", json=row).json()
        assert expected["inference_id"] == row["inference_id"]
        assert 0 <= expected["result"]["churn_probability"] <= 1
        assert app.get("/health").json()["telemetry"] is None
        no_id = {k: v for k, v in row.items() if k != "inference_id"}
        ids = {UUID(app.post("/score", json=no_id).json()["inference_id"]) for _ in range(2)}
        assert len(ids) == 2

    class Dropping:
        def log_prediction(self, **event):
            assert event["event_id"] == expected["inference_id"]
            return "dropped"

        def close(self):
            pass

    monkeypatch.setattr(service, "telemetry", Dropping)
    with TestClient(service.create_app()) as observed:
        assert observed.post("/score", json=row).json() == expected


@pytest.mark.parametrize(
    "invalid",
    [
        {"plan": "other"},
        {"monthly_fee": -1},
        {"months_active": True},
        {"customer_id": "private"},
        {"occurred_at": "2026-01-01T00:00:00"},
    ],
)
def test_invalid_input(invalid):
    with pytest.raises(ValueError):
        service.Subscription.model_validate(subscription(0, CLOCK) | invalid)


def test_cohort_and_backfill():
    rows = [subscription(i, CLOCK) for i in range(1000)]
    assert len({r["inference_id"] for r in rows}) == 1000
    assert (
        sum(CLOCK - datetime.fromisoformat(r["occurred_at"]) >= timedelta(days=32) for r in rows)
        == 900
    )
    with pytest.raises(ValueError, match="incomplete"):
        outcome(900, CLOCK)
    seen = {}

    def batch(request):
        results = []
        for index, item in enumerate(json.loads(request.content)["items"]):
            e = item["event"]
            key = e["event_id"], e["revision"]
            results.append({"index": index, "status": 200 if key in seen else 201})
            assert seen.setdefault(key, e) == e
        return httpx.Response(200, json={"results": results})

    with httpx.Client(base_url="http://fixture", transport=httpx.MockTransport(batch)) as client:
        backfill(client, CLOCK)
    assert len(seen) == 810
    for i, row in enumerate(rows[:800]):
        label = seen[row["inference_id"], 2 if i < 10 else 1]
        assert label["actual_class"] == int(i < 10 or i % 5 == 0)
        assert datetime.fromisoformat(label["observed_at"]) - datetime.fromisoformat(
            row["occurred_at"]
        ) >= timedelta(days=30)


def test_replay_fixture():
    data = json.loads((HERE / "replay/rows.json").read_text())
    assert len(data) == 100
    for i, item in enumerate(data):
        row = subscription(i, CLOCK)
        assert item["features"] == {
            "tenure_months": row["months_active"],
            "monthly_charges": row["monthly_fee"],
            "plan": row["plan"],
        }


def test_cleanup_preserves_original_error():
    from acceptance import disposable_stack

    def failed(*args):
        raise subprocess.CalledProcessError(1, args)

    with pytest.raises(subprocess.CalledProcessError), disposable_stack(failed):
        pass
    with pytest.raises(ValueError, match="primary") as caught, disposable_stack(failed):
        raise ValueError("primary")
    assert "cleanup also failed" in caught.value.__notes__[0]


def test_cleanup_inside_unrelated_exception_handler():
    from acceptance import disposable_stack

    def failed(*args):
        raise OSError("cleanup failed")

    try:
        raise LookupError
    except LookupError:
        with pytest.raises(OSError, match="cleanup failed"), disposable_stack(failed):
            pass
