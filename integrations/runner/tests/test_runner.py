import asyncio
import itertools
import json
import signal
import subprocess
import sys
from pathlib import Path
from time import monotonic

import httpx
import pytest
import yaml
from chaoslab_runner.config import Experiment, Registry, Row
from chaoslab_runner.run import run

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def settings():
    return yaml.safe_load((EXAMPLES / "targets.yaml").read_text())


def replay(handler, n=1, *, config=None, rows=None, **options):
    if rows is None:
        rows = [
            Row(features={"tenure_months": i, "monthly_charges": 10}, actual_class=0)
            for i in range(n)
        ]
    data = config or settings()
    data["targets"][0]["requests_per_second"] = 100
    plan = Experiment(target="churn-staging", **{"fraction": 1, "min_affected_pairs": 1, **options})
    return asyncio.run(
        run(Registry.model_validate(data), plan, rows, transport=httpx.MockTransport(handler))
    )


def ok(version="v1", score=0.2, decision=0):
    return httpx.Response(
        200,
        json={"version": version, "result": {"churn_probability": score, "will_leave": decision}},
    )


@pytest.mark.parametrize(
    ("response", "error"),
    [
        (httpx.Response(200, json={}), "missing_field"),
        (httpx.Response(200, text="<html>"), "non_json"),
        (httpx.Response(200, content=b"x" * 65537), "oversized"),
        (ok(score=True), "invalid_score"),
        (ok(score=1.1), "invalid_score"),
        (ok(decision="false"), "invalid_class"),
        (ok(version=""), "invalid_version"),
        (httpx.Response(503), "http_error"),
        (httpx.Response(302, headers={"location": "http://127.0.0.1"}), "http_error"),
        (httpx.ConnectError("offline"), "transport_error"),
        (httpx.ReadTimeout("slow"), "timeout"),
    ],
)
def test_failures(response, error):
    def handler(request):
        if isinstance(response, Exception):
            raise response
        return response

    report = replay(handler, max_errors=1)
    assert report["calls_attempted"] == 1
    assert report["reason"] == "error_budget"
    assert report["failures_by_type"] == {error: 1}


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("environment", "production"),
        ("base_url", "https://prod-replica"),
        ("base_url", "https://service.example.com"),
        ("stateless", False),
        ("side_effects_disabled", False),
        ("telemetry_disabled", False),
        ("predict_path", "//other"),
        ("max_concurrency", 0),
    ],
)
def test_staging_only(key, value):
    data = settings()
    data["targets"][0][key] = value
    if key == "base_url":
        data["approved_origins"] = [value]
    with pytest.raises(ValueError):
        replay(lambda _: pytest.fail("unexpected call"), config=data)


def test_preflight():
    data = settings()
    data["approved_origins"] = []
    for options in [{"config": data}, {"n": 2, "max_calls": 3}, {"rows": [Row(features={})]}]:
        with pytest.raises(ValueError):
            replay(lambda _: pytest.fail("unexpected call"), **options)


def test_deterministic_replay():
    rows = [
        Row(
            features={"tenure_months": i, "monthly_charges": 10, "unused": "private"},
            actual_class=0,
        )
        for i in range(10)
    ]
    originals = [r.model_dump() for r in rows]
    affected = []

    def handler(request):
        assert request.url.path == "/score"
        data = json.loads(request.content)
        assert type(data["months_active"]) is int
        assert set(data) == {"months_active", "monthly_fee"}
        if data["monthly_fee"] == 1000:
            affected.append(data["months_active"])
            return ok(score=0.9, decision=True)
        return ok()

    for _ in range(2):
        report = replay(handler, rows=rows, fraction=0.3)
        assert report["successful_pairs"] == report["baseline_labels"] == 10
        assert report["decision_flips"] == report["affected_pairs"] == 3
        assert report["baseline_accuracy"] == 1
        assert report["mean_absolute_score_change"] == pytest.approx(0.7)
        assert report["detection_time"] == report["remedy_time"] == "unmeasured"
        assert "private" not in json.dumps(report)
    assert affected[:3] == affected[3:]
    assert originals == [r.model_dump() for r in rows]


def test_version_change_voids_comparisons():
    versions = iter(["v1", "v1", "v1", "v2"])
    report = replay(lambda _: ok(next(versions)), n=2)
    assert report["reason"] == "version_changed"
    assert report["successful_pairs"] == 0 and report["baseline_accuracy"] is None


def test_direct_mapping():
    data = settings()
    data["targets"][0]["response_fields"] = {
        "score": "p",
        "predicted_class": "c",
        "model_version": "v",
    }
    report = replay(
        lambda _: httpx.Response(200, json={"p": 0, "c": False, "v": "xyz"}), config=data
    )
    assert report["model_version"] == "xyz"
    assert report["status"] == "complete"


def test_inconclusive_and_expected_rejections():
    assert replay(lambda _: ok(), fraction=0)["reason"] == "no_affected_cases"
    assert replay(lambda _: ok(), min_affected_pairs=2)["status"] == "inconclusive"
    report = replay(lambda _: httpx.Response(422), max_errors=1)
    assert report["rejections"] == 2 and report["status"] == "inconclusive"


def test_rate_concurrency_and_duration():
    active = peak = 0
    starts = []

    async def slow(request):
        nonlocal active, peak
        starts.append(monotonic())
        active += 1
        peak = max(active, peak)
        await asyncio.sleep(0.035)
        active -= 1
        return ok()

    data = settings()
    data["targets"][0]["max_concurrency"] = 2
    replay(slow, config=data, n=3)
    assert 1 <= peak <= 2 and min(b - a for a, b in itertools.pairwise(starts)) >= 0.007
    assert replay(slow, max_seconds=0.01)["reason"] == "duration_limit"
    data["targets"][0]["timeout_seconds"] = 0.005
    assert replay(slow, config=data)["timeouts"] == 2


def test_independent_score_only_service(tmp_path):
    with subprocess.Popen(
        [sys.executable, str(EXAMPLES / "fixture.py"), "0"], stdout=subprocess.PIPE, text=True
    ) as proc:
        try:
            port = int(proc.stdout.readline())
            targets = tmp_path / "targets.yaml"
            targets.write_text((EXAMPLES / "targets.yaml").read_text().replace("18765", str(port)))
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "chaoslab_runner",
                    "--targets",
                    str(targets),
                    "--experiment",
                    str(EXAMPLES / "experiment.yaml"),
                    "--input",
                    str(EXAMPLES / "rows.json"),
                    "--output",
                    str(tmp_path),
                ],
                check=True,
                timeout=30,
            )
        finally:
            proc.terminate()
    path = next(tmp_path.glob("*/report.json"))
    data = json.loads(path.read_text())
    assert data["calls_attempted"] == 20 and data["successful_pairs"] == 10
    assert data["decision_flips"] == 3 and data["model_version"] == "fixture-1"
    assert "unmeasured" in path.with_name("summary.txt").read_text()


@pytest.mark.skipif(sys.platform == "win32", reason="POSIX signal handlers")
@pytest.mark.parametrize("stop_signal", [signal.SIGINT, signal.SIGTERM])
def test_operator_stop_writes_partial_report(tmp_path, stop_signal):
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from threading import Event, Thread

    received = Event()
    calls = []

    class Fixture(BaseHTTPRequestHandler):
        def do_POST(self):
            calls.append(self.path)
            self.send_response(422)
            self.end_headers()
            received.set()

    with ThreadingHTTPServer(("127.0.0.1", 0), Fixture) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            data = settings()
            origin = f"http://127.0.0.1:{server.server_port}"
            data["approved_origins"] = [origin]
            data["targets"][0].update(base_url=origin, requests_per_second=0.1)
            path = tmp_path / "registry.yaml"
            path.write_text(yaml.safe_dump(data))
            with subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "chaoslab_runner",
                    "--targets",
                    str(path),
                    "--experiment",
                    str(EXAMPLES / "experiment.yaml"),
                    "--input",
                    str(EXAMPLES / "rows.json"),
                    "--output",
                    str(tmp_path),
                ]
            ) as runner:
                try:
                    assert received.wait(20)
                    runner.send_signal(stop_signal)
                    assert runner.wait(5) == 1
                finally:
                    if runner.poll() is None:
                        runner.kill()
        finally:
            server.shutdown()
            thread.join(5)
    assert calls == ["/score"]
    report = json.loads(next(tmp_path.glob("*/report.json")).read_text())
    assert report["status"] == "aborted" and report["reason"] == "operator_cancelled"
    assert report["calls_attempted"] == 1 and report["successful_pairs"] == 0


def test_library_cancellation_propagates():
    async def cancel(request):
        raise asyncio.CancelledError()

    with pytest.raises(asyncio.CancelledError):
        replay(cancel)


@pytest.mark.parametrize("preset", [True, False])
def test_event_alone_stops_library_replay(preset):
    async def simulate():
        stop = asyncio.Event()
        if preset:
            stop.set()

        async def handler(request):
            stop.set()
            await asyncio.sleep(10)
            pytest.fail("the pending request should be cancelled")

        return await asyncio.wait_for(
            run(
                Registry.model_validate(settings()),
                Experiment(target="churn-staging"),
                [Row(features={"tenure_months": 1, "monthly_charges": 50})],
                transport=httpx.MockTransport(handler),
                operator_stop=stop,
            ),
            1,
        )

    result = asyncio.run(simulate())
    assert result["reason"] == "operator_cancelled"
    assert result["calls_attempted"] == 0 if preset else result["calls_attempted"] == 1


def test_decimal_fraction_does_not_drop_a_whole_row():
    assert replay(lambda _: ok(), n=100, fraction=0.29)["affected_rows"] == 29


def test_slow_request_preparation_does_not_bunch_dispatches(monkeypatch):
    from time import sleep

    starts = []
    build = httpx.AsyncClient.build_request

    def prepare(*args, **kwargs):
        if not starts:
            sleep(0.02)
        return build(*args, **kwargs)

    def handle(_request):
        starts.append(monotonic())
        return ok()

    monkeypatch.setattr(httpx.AsyncClient, "build_request", prepare)
    replay(handle, n=2)
    assert len(starts) == 4
    assert starts[1] - starts[0] >= 0.007
