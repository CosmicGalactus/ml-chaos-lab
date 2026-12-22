"""Did a fault really happen as planned? Compares what the platform received with the config.

Without this, the log of an experiment would only say what was meant to happen.
"""

import json
from pathlib import Path

import pandas as pd
import psycopg

from chaoslab.chaos.faults import Active

CHANGED = ("amount", "amt", "category")  # everything that a fault may change in a purchase


def planned_changes(active: Active, stream: str | Path) -> dict[str, dict]:
    """Every purchase that the fault must change, and what it must look like when it arrives."""
    purchases = pd.read_parquet(stream, columns=["ts", "txn_id", "amount", "category"])
    purchases = purchases[(purchases["ts"] >= active.start) & (purchases["ts"] < active.end)]
    planned = {}
    for made_at, txn_id, amount, category in purchases.itertuples(index=False):
        before = {"txn_id": txn_id, "amount": amount, "category": category}
        after = active.change(dict(before), made_at.to_pydatetime())
        if after != before:
            planned[txn_id] = _part(after)
    return planned


def count_arrived(planned: dict[str, dict], database_url: str) -> tuple[int, int]:
    """How many of them have arrived changed in just that way, and how many in another."""
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        scored = connection.execute(
            "SELECT txn_id, features->'amount', features->'category' FROM predictions WHERE txn_id = ANY(%s)",
            [list(planned)],
        ).fetchall()
        refused = connection.execute(
            "SELECT payload FROM rejected_events WHERE detail = 'amount: missing'"
        ).fetchall()
    arrived = {txn_id: _part({"amount": amount, "category": category}) for txn_id, amount, category in scored}
    for [payload] in refused:
        purchase = json.loads(payload)  # it was read once before, or it would have another problem as well
        arrived[purchase["txn_id"]] = _part(purchase)
    as_planned = [arrived[txn_id] == after for txn_id, after in planned.items() if txn_id in arrived]
    return sum(as_planned), len(as_planned) - sum(as_planned)


def _part(purchase: dict) -> dict:
    return {name: purchase.get(name) for name in CHANGED}
