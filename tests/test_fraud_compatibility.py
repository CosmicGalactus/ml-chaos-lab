"""The HTTP preview must leave the durable prediction to the stream worker."""

from fastapi.testclient import TestClient

from chaoslab.serving.app import create_app
from chaoslab.serving.worker import Event


def test_preview_then_stream_then_redelivery(worker, database_url, query):
    client = TestClient(create_app(worker.cards, database_url), base_url="http://localhost:8000")
    purchase = {
        "txn_id": "preview-1", "ts": "2030-01-01T12:00:00", "card": "preview-card",
        "amount": 25.0, "category": "travel", "home_lat": 28.6, "home_long": 77.2,
        "merch_lat": 28.7, "merch_long": 77.1, "dob": "1990-01-01",
    }
    health = {"status": "ok", "champion": "1", "canary": None}
    assert client.get("/health").json() == health
    response = client.post("/predict", json=purchase)
    assert response.status_code == 200
    preview = response.json()
    assert set(preview) == {"txn_id", "score", "alert", "model_version"}
    assert query("SELECT count(*) FROM predictions") == [(0,)]
    assert worker.cards.load([purchase["card"]]).to_dict() == {}

    for offset in (0, 1):
        worker.process([Event(0, offset, response.request.content, None)])
    rows = query("SELECT txn_id, score, alert, model_version FROM predictions")
    assert rows == [
        (preview["txn_id"], preview["score"], preview["alert"], preview["model_version"])
    ]
    assert worker.cards.load([purchase["card"]]).to_dict()[purchase["card"]]["count"] == 1
    assert client.get("/health").json() == health
