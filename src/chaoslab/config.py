"""Load a run's settings from YAML. Paths are relative to the project folder."""

from pathlib import Path

import yaml

DEFAULTS = {"tracking_uri": "sqlite:///mlflow.db", "artifact_dir": "mlartifacts"}


def load_config(path: str | Path) -> dict:
    return DEFAULTS | yaml.safe_load(Path(path).read_text())
