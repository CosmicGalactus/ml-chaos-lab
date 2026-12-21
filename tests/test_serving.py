"""The API. It reads card history from Redis and never changes it."""

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from chaoslab.features.card import FEATURES
from chaoslab.serving.app import create_app
from chaoslab.serving.card_store import CardStore
from chaoslab.serving.scorer import Scorer


@pytest.fixture
def client(bundle, cards):
    return TestClient(create_app(Scorer.load(bundle), cards))


@pytest.fixture
def client_without_redis(bundle):
    return TestClient(create_app(Scorer.load(bundle), CardStore("redis://127.0.0.1:1/0")))


def txn(**changes):
    return {
        "txn_id": "n1", "ts": "2030-01-01T12:00:00", "card": "new-card", "amount": 25.0,
        "category": "travel", "home_lat": 28.6, "home_long": 77.2, "merch_lat": 28.7,
        "merch_long": 77.1, "dob": "1990-01-01", **changes,
    }


def test_prediction_names_the_model_version_that_made_it(client):
    body = client.post("/predict", json=txn()).json()
    assert body["txn_id"] == "n1" and body["model_version"] == "1"
    assert 0 <= body["score"] <= 1


def test_alert_is_raised_from_the_registered_threshold(client, run):
    body = client.post("/predict", json=txn()).json()
    assert body["alert"] == (body["score"] >= run["first"]["threshold"])


def test_score_uses_the_cards_live_history(client, run, bundle, offline):
    """Each card's first streamed purchase must score exactly as it does offline."""
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet")
    first = stream.drop_duplicates("card").drop(columns="is_fraud")
    expected = Scorer.load(bundle).model.predict_proba(offline.loc[first["txn_id"], FEATURES])[:, 1]
    live = []
    for row in first.to_dict("records"):
        row["ts"], row["dob"] = row["ts"].isoformat(), str(row["dob"].date())
        live.append(client.post("/predict", json=row).json()["score"])
    assert len(live) > 20
    np.testing.assert_allclose(live, expected, rtol=1e-9)


def test_asking_twice_changes_nothing(client, cards):
    first = client.post("/predict", json=txn()).json()
    assert client.post("/predict", json=txn()).json() == first
    assert cards.load(["new-card"]).to_dict() == {}


def test_transaction_older_than_the_cards_last_one_is_refused(client, known_card):
    late = txn(card=known_card, ts="2001-01-01T00:00:00")
    assert client.post("/predict", json=late).status_code == 409


@pytest.mark.parametrize(
    "bad",
    [{"amount": -1}, {"amount": None}, {"merch_lat": 200}, {"ts": "soon"}, {"category": "a\x00b"}],
)
def test_invalid_transaction_is_refused(client_without_redis, bad):
    assert client_without_redis.post("/predict", json=txn(**bad)).status_code == 422


def test_missing_amount_is_refused(client_without_redis):
    body = txn()
    del body["amount"]
    assert client_without_redis.post("/predict", json=body).status_code == 422


def test_without_redis_the_api_says_unavailable_instead_of_guessing(client_without_redis):
    assert client_without_redis.post("/predict", json=txn()).status_code == 503


def test_before_seeding_the_api_says_unavailable_instead_of_guessing(bundle, empty_cards):
    client = TestClient(create_app(Scorer.load(bundle), empty_cards))
    assert client.post("/predict", json=txn()).status_code == 503


def test_health_reports_the_loaded_model(client_without_redis):
    assert client_without_redis.get("/health").json() == {
        "status": "ok", "model": "fraud-unit", "version": "1",
    }
