"""Copy the champion out of MLflow into a small folder that the platform can run from.

The containers then need neither MLflow nor its database.

    python -m chaoslab.serving.export --config configs/real.yaml
"""

import argparse
import json
from pathlib import Path

import joblib
import mlflow
import pandas as pd

from chaoslab.config import load_config
from chaoslab.features.card import FEATURES
from chaoslab.monitoring.drift import make_reference


def export(config_path: str | Path, out: str | Path = "models/serving") -> dict:
    config, out = load_config(config_path), Path(out)
    name = f"fraud-{config['name']}"
    mlflow.set_tracking_uri(config["tracking_uri"])
    client = mlflow.MlflowClient()
    champion = client.get_model_version_by_alias(name, "champion")
    uri = f"models:/{name}/{champion.version}"
    model = mlflow.sklearn.load_model(uri)
    info = {
        "model": name,
        "version": str(champion.version),
        "threshold": mlflow.models.get_model_info(uri).metadata["threshold"],
        "test_pr_auc": client.get_run(champion.run_id).data.metrics["test_pr_auc"],
    }

    # What normal inputs and scores look like, so the monitor can tell when they change. The
    # validation block is the newest data the model was not fitted on, so its scores are honest.
    valid = pd.read_parquet(Path(config["processed_dir"]) / "valid.parquet")
    inputs = valid[FEATURES]
    reference = make_reference(
        inputs.assign(score=model.predict_proba(inputs)[:, 1]), made_at=valid["ts"]
    )

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, out / "model.joblib")
    (out / "info.json").write_text(json.dumps(info, indent=2))
    (out / "reference.json").write_text(json.dumps(reference))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="models/serving")
    args = parser.parse_args()
    print(json.dumps(export(args.config, args.out), indent=2))
