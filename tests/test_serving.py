"""The API. It reads card history from Redis and never changes it."""

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from chaoslab.features.card import FEATURES
from chaoslab.serving.app import create_app
from chaoslab.serving.card_store import CardStore
from chaoslab.serving.scorer import Scorer
from chaoslab.serving.worker import Event


@pytest.fixture
def client(bundle, cards, worker, database_url):
    return TestClient(create_app(Scorer.load(bundle), cards, database_url))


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


def test_a_purchase_that_was_already_streamed_keeps_its_answer(bundle, worker, database_url, query):
    """It is part of the card's history by now, so scoring it again would count it as its own past."""
    client = TestClient(create_app(worker.scorer, worker.cards, database_url))
    purchases = [txn(txn_id=f"n{i}", ts=f"2030-01-01T12:0{i}:00", amount=10.0 * 9**i) for i in range(3)]
    worker.process([Event(0, i, json.dumps(p).encode()) for i, p in enumerate(purchases)])
    stored = dict(query("SELECT txn_id, score FROM predictions"))
    answers = [client.post("/predict", json=p).json() for p in purchases]
    assert {a["txn_id"]: a["score"] for a in answers} == stored
    another = client.post("/predict", json=txn(txn_id="new", ts="2030-01-01T12:02:00"))
    assert another.status_code == 200  # made in the same second as the last one
    assert client.post("/predict", json=txn(txn_id="old", ts="2030-01-01T12:01:00")).status_code == 409


def test_only_purchases_that_may_be_known_already_need_the_database(bundle, cards, known_card):
    client = TestClient(create_app(Scorer.load(bundle), cards, "postgresql://127.0.0.1:1/none"))
    assert client.post("/predict", json=txn()).status_code == 200
    assert client.post("/predict", json=txn(card=known_card, ts="2001-01-01T00:00:00")).status_code == 503


def test_transaction_older_than_the_cards_last_one_is_refused(client, known_card):
    late = txn(card=known_card, ts="2001-01-01T00:00:00")
    assert client.post("/predict", json=late).status_code == 409


@pytest.mark.parametrize(
    "bad",
    [{"amount": -1}, {"amount": None}, {"amount": float("nan")}, {"amount": float("inf")},
     {"merch_lat": 200}, {"ts": "soon"}, {"category": "a\x00b"}],
)
def test_invalid_transaction_is_refused_and_the_field_is_named(client_without_redis, bad):
    # Not json=..., because that would refuse to send NaN and Infinity.
    json_type = {"content-type": "application/json"}
    answer = client_without_redis.post("/predict", content=json.dumps(txn(**bad)), headers=json_type)
    assert answer.status_code == 422
    assert [error["loc"] for error in answer.json()["detail"]] == [["body", *bad]]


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
