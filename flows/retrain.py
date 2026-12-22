"""The retraining as a Prefect flow: a step that fails is tried again, and every run is kept.

Prefect needs an older FastAPI than the platform. So it lives in an environment of its own:

    python3 -m venv .venv-prefect
    .venv-prefect/bin/pip install -e . -r flows/requirements.txt
    .venv-prefect/bin/python flows/retrain.py --watch

All runs so far, at http://127.0.0.1:4200:

    PREFECT_HOME=.prefect .venv-prefect/bin/prefect server start

It adds nothing to what is done. Without Prefect, "python -m chaoslab.training.retrain --watch" is enough.
"""

import os
from pathlib import Path

# Its history belongs to this project, and it should not report to its makers.
os.environ.setdefault("PREFECT_HOME", str(Path(__file__).resolve().parents[1] / ".prefect"))
os.environ.setdefault("PREFECT_SERVER_ANALYTICS_ENABLED", "false")

from prefect import flow, task
from prefect.cache_policies import NO_CACHE

from chaoslab import settings
from chaoslab.config import load_config
from chaoslab.training.retrain import Retraining, main

AGAIN = {"retries": 3, "retry_delay_seconds": 10, "cache_policy": NO_CACHE}


# Each step opens its own connections, so that a new try works even after a restart of PostgreSQL. Both can
# be repeated without harm, because how far the retraining is stands in the incident.


@task(name="train and judge", **AGAIN)
def train(number: int, config: str) -> dict:
    retraining = Retraining(settings.DATABASE_URL, load_config(config))
    return retraining.train(retraining.incident(number)).retraining


@task(name="release", **AGAIN)
def release(number: int, config: str) -> dict:
    retraining = Retraining(settings.DATABASE_URL, load_config(config))
    return retraining.release(retraining.incident(number)).retraining


@flow(name="retrain", flow_run_name="incident {number}")
def retrain(number: int, config: str) -> dict:
    facts = Retraining(settings.DATABASE_URL, load_config(config)).incident(number).retraining
    if "version" not in facts:
        facts = train(number, config)
    if "version" in facts:
        facts = release(number, config)
    return facts


if __name__ == "__main__":
    main(run=retrain)
