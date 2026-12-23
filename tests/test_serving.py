"""The API. It reads card history from Redis and never changes it."""

import json

import numpy as np
import pandas as pd
import pytest
from conftest import as_version
from fastapi.testclient import TestClient

from chaoslab.features.card import FEATURES
from chaoslab.serving.app import create_app
from chaoslab.serving.card_store import CardStore
from chaoslab.serving.worker import Event


def client_for(cards, database_url):
    return TestClient(create_app(cards, database_url), base_url="http://localhost:8000")


@pytest.fixture
def client(worker, database_url):
    return client_for(worker.cards, database_url)


@pytest.fixture
def client_without_redis():
    return client_for(CardStore("redis://127.0.0.1:1/0"), "postgresql://127.0.0.1:1/none")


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


def test_score_uses_the_cards_live_history(client, run, scorer, offline):
    """Each card's first streamed purchase must score exactly as it does offline."""
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet")
    first = stream.drop_duplicates("card").drop(columns="is_fraud")
    expected = scorer.model.predict_proba(offline.loc[first["txn_id"], FEATURES])[:, 1]
    live = []
    for row in first.to_dict("records"):
        row["ts"], row["dob"] = row["ts"].isoformat(), str(row["dob"].date())
        live.append(client.post("/predict", json=row).json()["score"])
    assert len(live) > 20
    np.testing.assert_allclose(live, expected, rtol=1e-9)


def test_the_example_on_the_documentation_page_works(client):
    """The first contact with the API should not be an error."""
    [example] = client.get("/openapi.json").json()["components"]["schemas"]["Transaction"]["examples"]
    assert client.post("/predict", json=example).status_code == 200


def test_only_one_page_loads_something_from_the_internet(client):
    """The README names /docs. FastAPI would add another one."""
    assert (client.get("/docs").status_code, client.get("/redoc").status_code) == (200, 404)


def test_asking_twice_changes_nothing(client, cards):
    first = client.post("/predict", json=txn()).json()
    assert client.post("/predict", json=txn()).json() == first
    assert cards.load(["new-card"]).to_dict() == {}


def test_a_purchase_that_was_already_streamed_keeps_its_answer(client, worker, query):
    """It is part of the card's history by now, so scoring it again would count it as its own past."""
    purchases = [txn(txn_id=f"n{i}", ts=f"2030-01-01T12:0{i}:00", amount=10.0 * 9**i) for i in range(3)]
    worker.process([Event(0, i, json.dumps(p).encode()) for i, p in enumerate(purchases)])
    stored = dict(query("SELECT txn_id, score FROM predictions"))
    answers = [client.post("/predict", json=p).json() for p in purchases]
    assert {a["txn_id"]: a["score"] for a in answers} == stored
    another = client.post("/predict", json=txn(txn_id="new", ts="2030-01-01T12:02:00"))
    assert another.status_code == 200  # made in the same second as the last one
    assert client.post("/predict", json=txn(txn_id="old", ts="2030-01-01T12:01:00")).status_code == 409


def test_during_a_trial_the_api_answers_like_the_stream(client, worker, bundle, releases, query):
    releases.canary(as_version(bundle, "2", threshold=0.0), 0.5)
    purchases = [txn(txn_id=f"n{i}", card=f"new {i}") for i in range(30)]
    asked = [client.post("/predict", json=p).json() for p in purchases]
    worker.process([Event(0, i, json.dumps(p).encode()) for i, p in enumerate(purchases)])
    stored = query("SELECT txn_id, score, alert, model_version FROM predictions ORDER BY kafka_offset")
    assert [tuple(answer.values()) for answer in asked] == stored
    assert {row[3] for row in stored} == {"1", "2"}


def test_a_version_that_was_rolled_back_never_answers_again(client, bundle, releases):
    """The API asks which release runs each time, instead of trusting its memory."""
    releases.canary(as_version(bundle, "2"), 0.5)

    def answers():
        ids = [f"n{i}" for i in range(20)]
        return {client.post("/predict", json=txn(txn_id=i)).json()["model_version"] for i in ids}

    assert answers() == {"1", "2"}
    releases.rollback("2")
    assert answers() == {"1"}


def test_without_postgresql_the_api_says_unavailable_and_recovers_by_itself(worker, database_url):
    client = client_for(worker.cards, "postgresql://127.0.0.1:1/none")
    assert client.post("/predict", json=txn()).status_code == 503
    assert client.get("/health").status_code == 503
    client = client_for(worker.cards, database_url)
    assert client.post("/predict", json=txn()).status_code == 200
    worker.database._connection.execute(  # what every connection sees when PostgreSQL restarts
        "SELECT pg_terminate_backend(pid) FROM pg_stat_activity"
        " WHERE datname = current_database() AND pid <> pg_backend_pid()"
    )
    assert client.post("/predict", json=txn(txn_id="n2")).status_code == 200


def test_before_the_first_release_the_api_says_unavailable(cards, releases, database_url):
    client = client_for(cards, database_url)
    assert client.get("/health").status_code == 503
    assert client.post("/predict", json=txn()).status_code == 503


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


def test_before_seeding_the_api_says_unavailable_instead_of_guessing(empty_cards):
    client = client_for(empty_cards, None)
    assert client.post("/predict", json=txn()).status_code == 503


def test_health_reports_what_runs(client, bundle, releases):
    assert client.get("/health").json() == {"status": "ok", "champion": "1", "canary": None}
    releases.canary(as_version(bundle, "2"), 0.1)
    assert client.get("/health").json()["canary"] == "2"


@pytest.mark.parametrize("name, status", [
    ("localhost:8000", 200), ("127.0.0.1:8000", 200), ("api:8000", 200), ("evil.example", 400),
])
def test_a_website_cannot_reach_the_api_through_a_name_of_its_own(client, name, status):
    """Its address can be switched to this computer while someone visits it ("DNS rebinding"). The
    browser would then let the website read the answers."""
    assert client.get("/health", headers={"Host": name}).status_code == status


def test_a_purchase_that_is_streamed_at_the_same_moment_is_not_its_own_past(worker, database_url, redis_url, query):
    purchase = txn(txn_id="twice", ts="2030-01-01T12:00:00", amount=900.0)

    class Late(CardStore):
        def load(self, names):
            worker.process([Event(0, 0, json.dumps(purchase).encode())])
            return super().load(names)

    answer = client_for(Late(redis_url), database_url).post("/predict", json=purchase).json()
    assert query("SELECT score FROM predictions") == [(answer["score"],)]


@pytest.mark.parametrize("ts", ["2030-01-01", "1893499200", 1893499200])
def test_a_purchase_without_a_time_of_day_is_refused(client, ts):
    """It would count as midnight, and the hour matters."""
    answer = client.post("/predict", json=txn(ts=ts))
    assert answer.status_code == 422 and "a time looks like" in answer.text
