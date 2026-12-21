import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from chaoslab.features.card import FEATURES, build_features
from chaoslab.serving.app import create_app
from chaoslab.serving.export import export
from chaoslab.serving.scorer import Scorer


@pytest.fixture(scope="module")
def bundle(run):
    out = run["root"] / "bundle"
    export(run["config"], out)
    return out


@pytest.fixture
def client(bundle):
    return TestClient(create_app(Scorer.load(bundle)))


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


def test_live_scores_equal_offline_scores(client, run, bundle):
    """The guard against training/serving mismatch: same rows, same history, same scores."""
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet").head(150)
    past = pd.read_parquet(bundle / "history.parquet")
    columns = ["home_lat", "home_long", "merch_lat", "merch_long", "dob", "category"]
    past = past.assign(**{c: stream[c].iloc[0] for c in columns})
    offline = build_features(pd.concat([past, stream], ignore_index=True)).tail(len(stream))
    expected = Scorer.load(bundle).model.predict_proba(offline[FEATURES])[:, 1]

    live = []
    for row in stream.drop(columns="is_fraud").to_dict("records"):
        row["ts"], row["dob"] = row["ts"].isoformat(), str(row["dob"].date())
        response = client.post("/predict", json=row)
        assert response.status_code == 200, response.text
        live.append(response.json()["score"])
    np.testing.assert_allclose(live, expected, rtol=1e-9)


@pytest.mark.parametrize("bad", [{"amount": -1}, {"amount": None}, {"merch_lat": 200}, {"ts": "soon"}])
def test_invalid_transaction_is_refused(client, bad):
    assert client.post("/predict", json=txn(**bad)).status_code == 422


def test_missing_amount_is_refused(client):
    body = txn()
    del body["amount"]
    assert client.post("/predict", json=body).status_code == 422


def test_retry_gets_the_same_answer_and_is_not_counted_twice(bundle):
    scorer = Scorer.load(bundle)
    client = TestClient(create_app(scorer))
    first = client.post("/predict", json=txn()).json()
    assert client.post("/predict", json=txn()).json() == first
    later = {**txn(ts=pd.Timestamp("2030-01-01T12:10:00")), "dob": pd.Timestamp("1990-01-01")}
    assert scorer.history.features(later)["count_1h"] == 1


def test_transaction_older_than_the_cards_last_one_is_refused(client):
    client.post("/predict", json=txn())
    response = client.post("/predict", json=txn(txn_id="n2", ts="2029-12-31T12:00:00"))
    assert response.status_code == 409


def test_health_reports_the_loaded_model(client):
    assert client.get("/health").json() == {"status": "ok", "model": "fraud-unit", "version": "1"}
