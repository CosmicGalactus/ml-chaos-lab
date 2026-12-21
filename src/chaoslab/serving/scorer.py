"""Score one transaction. The API uses this now; the Kafka consumer will share it in week 3."""

import json
from collections import OrderedDict
from pathlib import Path
from threading import Lock

import joblib
import pandas as pd

from chaoslab.features.card import FEATURES, CardHistory

REMEMBERED_ANSWERS = 100_000


class Scorer:
    def __init__(self, model, info: dict, history: CardHistory) -> None:
        self.model, self.info, self.history = model, info, history
        self._answers: OrderedDict[str, dict] = OrderedDict()
        self._lock = Lock()

    @classmethod
    def load(cls, folder: str | Path) -> "Scorer":
        folder = Path(folder)
        model = joblib.load(folder / "model.joblib")
        if "n_jobs" in model[-1].get_params():
            model[-1].set_params(n_jobs=1)  # threads only slow down one-row predictions
        history = CardHistory()
        history.warm_up(pd.read_parquet(folder / "history.parquet"))
        return cls(model, json.loads((folder / "info.json").read_text()), history)

    def score(self, txn: dict) -> dict:
        # One at a time: two purchases on a card must not read the same history at once.
        with self._lock:
            # A client that retries gets its first answer, and the purchase counts once.
            if txn["txn_id"] in self._answers:
                return self._answers[txn["txn_id"]]
            features = pd.DataFrame([self.history.features(txn)])[FEATURES]
            score = float(self.model.predict_proba(features)[0, 1])
            self.history.add(txn)
            answer = {
                "txn_id": txn["txn_id"],
                "score": score,
                "alert": score >= self.info["threshold"],
                "model_version": self.info["version"],
            }
            self._answers[txn["txn_id"]] = answer
            if len(self._answers) > REMEMBERED_ANSWERS:
                self._answers.popitem(last=False)
            return answer
