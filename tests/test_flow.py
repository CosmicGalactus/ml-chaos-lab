"""The Prefect flow. It runs in the environment of Prefect, see flows/retrain.py. Elsewhere it is skipped."""

import importlib.util
from pathlib import Path

import pytest
from test_retraining import platform  # noqa: F401 - a fixture

if importlib.util.find_spec("prefect") is None:  # not importing it, because that creates files at home
    pytest.skip("needs the environment of Prefect, see flows/retrain.py", allow_module_level=True)


@pytest.fixture
def flow(tmp_path, monkeypatch, database_url):
    monkeypatch.setenv("PREFECT_HOME", str(tmp_path / "prefect"))
    monkeypatch.setenv("PREFECT_LOGGING_LEVEL", "ERROR")
    spec = importlib.util.spec_from_file_location("flow", Path(__file__).parents[1] / "flows/retrain.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module.settings, "DATABASE_URL", database_url)
    return module


def test_the_flow_does_the_same_as_the_program_and_tries_again(platform, flow, releases, monkeypatch):  # noqa: F811
    platform.alarm()
    platform.sell(frauds=100)
    monkeypatch.setattr(flow, "load_config", lambda _: platform.config)
    tries, released = [], flow.Retraining.release

    def fails_once(*args):
        tries.append(1)
        if len(tries) == 1:
            raise OSError("PostgreSQL was restarting")
        return released(*args)

    monkeypatch.setattr(flow.Retraining, "release", fails_once)
    release = flow.release.with_options(retry_delay_seconds=0)
    monkeypatch.setattr(flow, "release", release)
    assert flow.retrain(1, "unit.yaml")["state"] == "released"
    assert len(tries) == 2 and releases.newest().champion == "4"
