"""The gate: may a new model replace the champion?

Both score the same purchases, the newest ones with a label, and the new model has not learned from them.
What it takes to pass was fixed beforehand, from models that were retrained offline: on healthy days, where
there is nothing to gain, none of 24 was better by more than 0.005. Under medium drift, the worst was better by
0.049. After weak drift the gain can be smaller, and then a good model may be refused.
"""

import time

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from chaoslab.features.card import FEATURES

MARGIN = 0.02  # PR-AUC
# Fifty frauds are few, and they come in bursts on a few cards. So the cards are drawn again and again,
# with replacement, and the new model must win nearly every time.
DRAWS, CERTAINTY = 300, 0.95
# Measured for 100 purchases at a time. Scoring is only a part of the delay, which is about 200.
MAX_MILLISECONDS = 50


def judge(purchases: pd.DataFrame, champion, candidate) -> dict:
    """The verdict and the numbers behind it."""
    fraud = purchases["is_fraud"].to_numpy()
    old, new = (model.predict_proba(purchases[FEATURES])[:, 1] for model in (champion, candidate))
    before, after = average_precision_score(fraud, old), average_precision_score(fraud, new)
    certainty = _wins(fraud, purchases["card"], old, new)
    slowest = _milliseconds(candidate, purchases[FEATURES])
    problems = [problem for problem, holds in (
        (f"better by {after - before:.3f} and not by {MARGIN}", after - before < MARGIN),
        (f"better in {certainty:.0%} of the draws and not in {CERTAINTY:.0%}", certainty < CERTAINTY),
        (f"takes {slowest:.0f} ms and not at most {MAX_MILLISECONDS}", slowest > MAX_MILLISECONDS),
    ) if holds]
    return {
        "passed": not problems, "reason": "; ".join(problems),
        "champion": float(before), "candidate": float(after), "certainty": certainty,
        "milliseconds": round(slowest, 1), "champion_milliseconds": round(_milliseconds(champion, purchases[FEATURES]), 1),
        "purchases": len(purchases), "frauds": int(fraud.sum()),
    }


def _wins(fraud: np.ndarray, cards: pd.Series, old: np.ndarray, new: np.ndarray) -> float:
    """In which share of the draws the new model is better."""
    rng, (names, card) = np.random.default_rng(0), np.unique(cards, return_inverse=True)
    wins, draws = 0, 0
    for _ in range(DRAWS):
        times = np.bincount(rng.integers(len(names), size=len(names)), minlength=len(names))[card]
        if fraud[times > 0].any():
            draws += 1
            wins += average_precision_score(fraud, new, sample_weight=times) > average_precision_score(
                fraud, old, sample_weight=times)
    return wins / max(draws, 1)


def _milliseconds(model, inputs: pd.DataFrame) -> float:
    """How long it takes for 100 purchases. Nearly always, so one hiccup of the computer does not count."""
    took = []
    for start in range(0, min(len(inputs), 3_000), 100):
        began = time.perf_counter()
        model.predict_proba(inputs[start:start + 100])
        took.append(1000 * (time.perf_counter() - began))
    return float(np.quantile(took, 0.9))
