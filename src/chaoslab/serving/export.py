"""Copy the champion out of MLflow into a small folder that the API can run from.

The container then needs neither MLflow nor its database.

    python -m chaoslab.serving.export --config configs/real.yaml
"""

import argparse
import json
import shutil
from pathlib import Path

import joblib
import mlflow

from chaoslab.config import load_config


def export(config_path: str | Path, out: str | Path = "models/serving") -> dict:
    config, out = load_config(config_path), Path(out)
    name = f"fraud-{config['name']}"
    mlflow.set_tracking_uri(config["tracking_uri"])
    version = mlflow.MlflowClient().get_model_version_by_alias(name, "champion").version
    uri = f"models:/{name}/{version}"
    metadata = mlflow.models.get_model_info(uri).metadata
    info = {"model": name, "version": str(version), "threshold": metadata["threshold"]}

    out.mkdir(parents=True, exist_ok=True)
    joblib.dump(mlflow.sklearn.load_model(uri), out / "model.joblib")
    shutil.copy(Path(config["processed_dir"]) / "history.parquet", out / "history.parquet")
    (out / "info.json").write_text(json.dumps(info, indent=2))
    return info


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default="models/serving")
    args = parser.parse_args()
    print(json.dumps(export(args.config, args.out), indent=2))
