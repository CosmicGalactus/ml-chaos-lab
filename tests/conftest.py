import pandas as pd
import pytest
import yaml

from chaoslab.data.prepare import prepare
from chaoslab.data.sample import write_sample
from chaoslab.training.train import train


@pytest.fixture
def make_txns():
    """Build a small transaction table; each row overrides sensible defaults."""

    def _make(*rows):
        base = {
            "ts": "2020-01-01 12:00:00", "card": "A", "amount": 10.0, "category": "grocery_pos",
            "home_lat": 28.6, "home_long": 77.2, "merch_lat": 28.6, "merch_long": 77.2,
            "dob": "1990-01-01", "is_fraud": 0,
        }
        df = pd.DataFrame([{**base, "txn_id": f"t{i}", **r} for i, r in enumerate(rows)])
        df["ts"] = pd.to_datetime(df["ts"], format="ISO8601")
        df["dob"] = pd.to_datetime(df["dob"])
        return df

    return _make


@pytest.fixture(scope="session")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("lab")
    write_sample(root / "sample.csv", n_cards=40, days=60, seed=1)
    config = {
        "name": "unit", "raw_files": [str(root / "sample.csv")],
        "processed_dir": str(root / "processed"),
        "split": {"train": 0.6, "valid": 0.15, "test": 0.1}, "alerts_per_day": 3,
        "tracking_uri": f"sqlite:///{root}/mlflow.db", "artifact_dir": str(root / "artifacts"),
    }
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(config))
    return {"root": root, "config": path, "report": prepare(path), "first": train(path), "second": train(path)}
