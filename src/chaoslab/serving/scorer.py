"""The champion model and its threshold. The API and the stream worker both score with this."""

import json
from pathlib import Path

import joblib
import pandas as pd

from chaoslab.features.card import FEATURES


class Scorer:
    def __init__(self, model, info: dict) -> None:
        self.model, self.info = model, info

    @classmethod
    def load(cls, folder: str | Path) -> "Scorer":
        folder = Path(folder)
        model = joblib.load(folder / "model.joblib")
        if "n_jobs" in model[-1].get_params():
            model[-1].set_params(n_jobs=1)  # threads only slow down such small predictions
        return cls(model, json.loads((folder / "info.json").read_text()))

    def score(self, features: list[dict]) -> list[dict]:
        """One result per transaction, in the same order."""
        scores = self.model.predict_proba(pd.DataFrame(features)[FEATURES])[:, 1]
        return [
            {
                "score": float(score),
                "alert": bool(score >= self.info["threshold"]),
                "model_version": self.info["version"],
            }
            for score in scores
        ]
