"""Copy a model out of MLflow into one file that the platform can run from.

The containers then need neither MLflow nor its database. A fresh platform starts with this file.

    python -m chaoslab.serving.export --config configs/real.yaml
"""

import argparse
import io
import json
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd

from chaoslab import settings
from chaoslab.config import load_config
from chaoslab.features.card import FEATURES
from chaoslab.monitoring.drift import make_reference
from chaoslab.serving.bundle import Bundle, data_id


def build(config: dict, version: str | None = None) -> Bundle:
    """Everything about one version, by default the champion."""
    name = f"fraud-{config['name']}"
    mlflow.set_tracking_uri(config["tracking_uri"])
    client = mlflow.MlflowClient()
    if version is None:  # look the alias up once, so that everything below is about one version
        version = client.get_model_version_by_alias(name, "champion").version
    run_id = client.get_model_version(name, str(version)).run_id
    uri = f"models:/{name}/{version}"
    model = mlflow.sklearn.load_model(uri)

    # What normal inputs and scores look like, so the monitor can tell when they change. This comes
    # from the validation block: no tree was fitted on it, and the test block is only for the final
    # score.
    valid = pd.read_parquet(Path(config["processed_dir"]) / "valid.parquet")
    inputs = valid[FEATURES]
    scores = model.predict_proba(inputs)[:, 1]
    reference = make_reference(inputs.assign(score=scores), made_at=valid["ts"])

    # A few purchases with the scores they must get, the ten highest among them.
    ranked = np.argsort(scores)
    chosen = [*ranked[:: len(ranked) // 10][:10], *ranked[-10:]]
    rows = inputs.iloc[chosen].astype(object).where(inputs.iloc[chosen].notna(), None)
    info = {
        "model": name,
        "version": str(version),
        "run_id": run_id,
        "data": data_id(Path(config["processed_dir"]) / "cards.json"),
        "threshold": mlflow.models.get_model_info(uri).metadata["threshold"],
        "test_pr_auc": client.get_run(run_id).data.metrics["test_pr_auc"],
        "examples": {"inputs": rows.to_dict("records"), "scores": scores[chosen].tolist()},
    }
    file = io.BytesIO()
    joblib.dump(model, file)
    return Bundle(info, reference, file.getvalue())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=settings.CHAMPION_FILE)
    args = parser.parse_args()
    champion = build(load_config(args.config))
    champion.write(args.out)
    print(json.dumps({k: v for k, v in champion.info.items() if k != "examples"}, indent=2))
