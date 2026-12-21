"""Split by time: learn from the past, evaluate on the future."""

from itertools import pairwise

import pandas as pd

BLOCKS = ("train", "valid", "test", "stream")


def time_split(
    df: pd.DataFrame, fractions: dict[str, float]
) -> tuple[dict[str, pd.DataFrame], dict[str, pd.Timestamp]]:
    """Return the four blocks, oldest first, and the start time of each later block.

    train: fit models. valid: choose the model and threshold. test: final honest score.
    stream: whatever is left, kept unseen for the live replay from week 3.
    """
    if sum(fractions.values()) > 1 - 1e-9:
        raise ValueError("Split fractions must add up to less than 1 to leave a stream block")

    times = df["ts"].sort_values(ignore_index=True)
    cutoffs, used = {}, 0.0
    for block, next_block in pairwise(BLOCKS):
        used += fractions[block]
        cutoffs[next_block] = times[round(len(times) * used)]

    # Cutting on a time, not a row number, keeps equal timestamps in the same block.
    edges = [None, *cutoffs.values(), None]
    parts = {}
    for block, start, end in zip(BLOCKS, edges, edges[1:]):
        mask = pd.Series(True, index=df.index)
        if start is not None:
            mask &= df["ts"] >= start
        if end is not None:
            mask &= df["ts"] < end
        parts[block] = df[mask].sort_values("ts", kind="stable", ignore_index=True)
    return parts, cutoffs
