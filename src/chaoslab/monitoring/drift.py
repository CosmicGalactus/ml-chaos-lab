"""Has the data moved away from what the model knows? This needs no labels, so it can warn early.

The measure is the Population Stability Index (PSI). Sort the values into bins, then compare each
bin's share of the purchases now with its share back then. 0 means identical. Below 0.1 is usually
called stable, and above 0.25 a big shift.
"""

import numpy as np
import pandas as pd

# Ten equal groups, with the last one split further: most fraud is among the highest amounts, and
# all alerts are among the highest scores.
CUTS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99, 0.999)
FLOOR = 1e-4  # an empty bin would make the PSI infinite


def make_reference(table: pd.DataFrame, made_at: pd.Series) -> dict:
    """What normal data looks like. Small enough to travel with the model."""
    columns = {}
    for name in table:
        if pd.api.types.is_numeric_dtype(table[name]):
            bins = {"edges": np.unique(np.nanquantile(table[name], CUTS)).tolist()}
        else:
            bins = {"values": sorted(table[name].unique())}
        columns[name] = {**bins, "shares": _shares(table[name], bins).tolist()}
    hours = np.bincount(made_at.dt.hour, minlength=24) / len(made_at)
    return {"columns": columns, "hours": hours.tolist()}


def drift(reference: dict, table: pd.DataFrame, weights: np.ndarray | None = None) -> dict[str, float]:
    """The PSI of every column in the table."""
    return {
        name: psi(np.array(bins["shares"]), _shares(table[name], bins, weights))
        for name, bins in ((name, reference["columns"][name]) for name in table)
    }


def hour_weights(reference: dict, made_at: pd.Series) -> np.ndarray:
    """Weights that give every hour of the day its usual share.

    What people buy depends on the time of day. If a day suddenly gets busier at noon, most of its
    purchases come from the afternoon, and that alone would look like drift.
    """
    hours = made_at.dt.hour.to_numpy()
    return np.array(reference["hours"])[hours] / np.bincount(hours, minlength=24)[hours]


def psi(then: np.ndarray, now: np.ndarray) -> float:
    then, now = np.maximum(then, FLOOR), np.maximum(now, FLOOR)
    return float(((now - then) * np.log(now / then)).sum())


def _shares(column: pd.Series, bins: dict, weights: np.ndarray | None = None) -> np.ndarray:
    """Each bin's share. Bin 0 is for missing values and for values never seen before."""
    if "edges" in bins:
        values = column.astype(float).to_numpy()
        found = np.searchsorted(bins["edges"], values, side="right") + 1
        numbers, size = np.where(np.isnan(values), 0, found), len(bins["edges"]) + 2
    else:
        numbers, size = pd.Index(bins["values"]).get_indexer(column) + 1, len(bins["values"]) + 1
    counts = np.bincount(numbers, weights, minlength=size)
    return counts / counts.sum()
