import json
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import httpx
import pytest
from chaoslab_sdk import ChaosClient
from chaoslab_sdk.transport import MAX_BODY

NOW = "2026-03-01T00:00:00Z"
CONFIG = {
    "endpoint": "http://localhost:8080",
    "project": "customer-churn",
    "environment": "staging",
    "token": "local-test",
}
PRED = {
    "event_id": "p1",
    "occurred_at": NOW,
    "model_version": "test",
    "score": 0.7,
    "predicted_class": 1,
}


def ack(*codes):
    return httpx.Response(
        200,
        json={"results": [{"index": i, "status": c} for i, c in reversed(list(enumerate(codes)))]},
    )


def client(send, **kwargs):
    return ChaosClient(**CONFIG, transport=httpx.MockTransport(send), **kwargs)


def label(c, key):
    return c.log_label(event_id=str(key), observed_at=NOW, actual_class=0, revision=2)


def test_wire_format_and_allowlist():
    requests = []

    def send(request):
        requests.append(request)
        return ack(201, 200)

    with client(send, allowed_features=["cost", "tier"], flush_interval=30) as c:
        features = {"cost": 12.0, "tier": None, "private": "hidden"}
        assert c.log_prediction(**PRED, features=features) == "queued"
        features["cost"] = 300
        assert label(c, "p1") == "queued"
        assert c.flush()
    [request] = requests
    assert str(request.url) == "http://localhost:8080/api/v1/events/batch"
    assert request.headers["authorization"] == "Bearer local-test"
    assert b"hidden" not in request.content
    first, second = json.loads(request.content)["items"]
    assert first["kind"] == "prediction" and second["kind"] == "label"
    assert first["event"]["features"] == {"cost": 12.0, "tier": None}
    assert first["event"]["task"] == "binary_classification"
    assert second["event"]["revision"] == 2 and second["event"]["event_id"] == "p1"
    assert c.stats()["delivered"] == 2 and c.stats()["features_removed"] == 1


def test_stalled_sender_does_not_block_inference_or_unbounded_shutdown():
    started, release = Event(), Event()

    def send(request):
        started.set()
        release.wait(5)
        return ack(201)

    c = client(send, queue_size=1, batch_size=1)
    try:
        assert label(c, 1) == "queued" and started.wait(2)
        with ThreadPoolExecutor() as pool:
            assert pool.submit(c.log_prediction, **PRED).result(timeout=0.25) == "dropped"
        assert c.stats()["pending"] == 1 and c.stats()["oldest_age_seconds"] > 0
        assert not c.flush(0.01)
        assert not c.close(0.01)
        assert label(c, 2) == "dropped"
    finally:
        release.set()
        assert c.close()
    assert c.stats()["pending_bytes"] == 0 and c.stats()["dropped"] == 2
    assert c.close(0) and c.stats()["delivered"] == 1


def test_partial_results_retry_only_transient_and_preserve_ids():
    requests = []

    def send(request):
        events = json.loads(request.content)["items"]
        requests.append([item["event"]["event_id"] for item in events])
        return ack(201, 409, 422, 503, 429) if len(requests) == 1 else ack(200, 201)

    with client(send, flush_interval=60) as c:
        for i in range(5):
            label(c, i)
    assert requests == [["0", "1", "2", "3", "4"], ["3", "4"]]
    assert c.stats()["delivered"] == 3 and c.stats()["failed"] == 2 and c.stats()["retried"] == 2


@pytest.mark.parametrize("status", [401, 403, 409, 413, 422])
def test_permanent_failures_are_terminal(status):
    with client(lambda _: httpx.Response(status)) as c:
        label(c, 1)
    assert c.stats()["failed"] == 1 and c.stats()["retried"] == 0


def test_retry_exhaustion_and_lost_response():
    calls = []

    def send(request):
        calls.append(request.content)
        if len(calls) == 1:
            raise httpx.ReadTimeout("down")
        if len(calls) == 2:
            return httpx.Response(200, json={"results": []})
        return httpx.Response(503)

    with client(send) as c:
        label(c, 1)
    assert len(calls) == 3 and len(set(calls)) == 1
    assert c.stats()["failed"] == 1 and c.stats()["retried"] == 2


def test_disabled_and_validation():
    with client(lambda _: pytest.fail("unexpected call"), enabled=False) as c:
        assert label(c, 1) == "filtered"
        assert c.flush() and c.stats()["filtered"] == 1
    with client(lambda _: pytest.fail("unexpected call"), queue_bytes=2) as c:
        assert label(c, "") == "invalid"
        assert c.log_prediction(**(PRED | {"score": float("inf")})) == "invalid"
        assert c.log_prediction(**PRED, features=["wrong"]) == "invalid"
        assert label(c, 1) == "dropped"
        assert c.stats()["invalid"] == 3


def test_sender_survives_unexpected_transport_error():
    tries = []

    def send(request):
        tries.append(1)
        if len(tries) == 1:
            raise RuntimeError("unexpected transport")
        return ack(201)

    with client(send) as c:
        label(c, 1)
        assert c.flush()
        label(c, 2)
    assert c.stats()["failed"] == 1 and c.stats()["delivered"] == 1


def test_default_denies_features_and_sends_on_interval():
    seen = Event()
    delivered = []

    def send(request):
        delivered.append(json.loads(request.content)["items"][0]["event"]["features"])
        seen.set()
        return ack(201)

    with client(send, flush_interval=0.02) as c:
        c.log_prediction(**PRED, features={"anything": "value"})
        assert seen.wait(2)
    assert delivered == [{}]


def test_byte_bound_splits_batches_and_limits_item():
    sizes = []

    def send(request):
        sizes.append(len(request.content))
        return ack(*[201 for _ in json.loads(request.content)["items"]])

    features = {f"k{i}": "x" * 256 for i in range(64)}
    with client(send, batch_size=100, allowed_features=features, flush_interval=60) as c:
        for i in range(90):
            assert c.log_prediction(**(PRED | {"event_id": str(i)}), features=features) == "queued"
        assert c.log_prediction(**PRED, features={k: "😀" * 256 for k in features}) == "invalid"
    assert len(sizes) >= 2 and max(sizes) <= MAX_BODY
    assert c.stats()["delivered"] == 90


def test_concurrent_producers():
    reported = []

    def send(request):
        events = json.loads(request.content)["items"]
        reported.extend(item["event"]["event_id"] for item in events)
        return ack(*[201 for _ in events])

    with client(send, batch_size=25) as c, ThreadPoolExecutor(max_workers=8) as pool:
        assert set(pool.map(lambda i: label(c, i), range(500))) == {"queued"}
    assert sorted(map(int, reported)) == list(range(500))
    assert c.stats()["delivered"] == 500


@pytest.mark.parametrize(
    "options",
    [
        {"queue_size": 0},
        {"batch_size": 101},
        {"max_attempts": 0},
        {"request_timeout": 0},
        {"flush_interval": float("nan")},
    ],
)
def test_configuration_limits(options):
    with pytest.raises(ValueError):
        client(lambda _: None, **options)
