"""One model and its threshold, ready to score."""

import io

import joblib
import numpy as np
import pandas as pd

from chaoslab.features.card import FEATURES
from chaoslab.serving.bundle import Bundle


class BrokenModelError(RuntimeError):
    """The model does not do what it did when it was exported."""


class Scorer:
    def __init__(self, model, info: dict) -> None:
        self.model, self.info = model, info

    @classmethod
    def open(cls, bundle: Bundle) -> "Scorer":
        """Load the model, and check that it still gives the scores it gave when it was exported.

        A file can be damaged, or the libraries here can differ from those that trained it.
        """
        model = joblib.load(io.BytesIO(bundle.model))
        if "n_jobs" in model[-1].get_params():
            model[-1].set_params(n_jobs=1)  # threads only slow down such small predictions
        scorer, examples = cls(model, bundle.info), bundle.info["examples"]
        inputs = [
            {name: np.nan if value is None else value for name, value in row.items()}
            for row in examples["inputs"]
        ]
        scores = [score for score, _ in scorer.score(inputs)]
        if not np.allclose(scores, examples["scores"], rtol=1e-6, atol=1e-12):
            raise BrokenModelError(f"Version {bundle.version} gives other scores than when exported")
        return scorer

    def score(self, features: list[dict]) -> list[tuple[float, bool]]:
        """The score and whether it raises an alert, one pair per purchase in the same order."""
        scores = self.model.predict_proba(pd.DataFrame(features)[FEATURES])[:, 1]
        if len(scores) != len(features):
            raise BrokenModelError(f"Version {self.info['version']} left out some purchases")
        if not ((scores >= 0) & (scores <= 1)).all():  # also catches "not a number"
            raise BrokenModelError(f"Version {self.info['version']} gave a score outside 0 to 1")
        return [(float(score), bool(score >= self.info["threshold"])) for score in scores]
