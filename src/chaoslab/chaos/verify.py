"""Did a fault really happen as planned? Compares what the platform received with the config.

Without this, the log of an experiment would only say what was meant to happen.
"""

import json
from datetime import timedelta
from pathlib import Path

import pandas as pd
import psycopg

from chaoslab.chaos.faults import Active
from chaoslab.stream import LABEL_DELAY

CHANGED = ("amount", "amt", "category", "is_fraud")  # everything that a fault may change


def planned_changes(active: Active, stream: str | Path) -> dict[str, dict]:
    """Every purchase or label that the fault must change, and what it must look like when it arrives."""
    if active.fault.type == "corrupted_labels":
        columns, delay = ["is_fraud"], LABEL_DELAY
    else:
        columns, delay = ["amount", "category"], timedelta()
    table = pd.read_parquet(stream, columns=["ts", "txn_id", *columns])
    due = table.pop("ts") + delay
    hit = (due >= active.start) & (due < active.end)
    planned = {}
    for before, at in zip(table[hit].to_dict("records"), due[hit], strict=True):
        after = active.change(dict(before), at.to_pydatetime())
        if after != before:
            planned[before["txn_id"]] = _part(after)
    return planned


def count_arrived(planned: dict[str, dict], database_url: str) -> tuple[int, int]:
    """How many of them have arrived changed in just that way, and how many in another."""
    with psycopg.connect(database_url, connect_timeout=5) as connection:
        scored = connection.execute(
            "SELECT txn_id, features->'amount', features->'category' FROM predictions WHERE txn_id = ANY(%s)",
            [list(planned)],
        ).fetchall()
        labels = connection.execute(
            "SELECT txn_id, is_fraud FROM labels WHERE txn_id = ANY(%s)", [list(planned)]
        ).fetchall()
        refused = connection.execute(
            "SELECT payload FROM rejected_events WHERE detail = 'amount: missing'"
        ).fetchall()
    if any(after["is_fraud"] is not None for after in planned.values()):
        arrived = {txn_id: _part({"is_fraud": is_fraud}) for txn_id, is_fraud in labels}
    else:
        arrived = {txn_id: _part({"amount": amount, "category": category}) for txn_id, amount, category in scored}
        for [payload] in refused:
            purchase = json.loads(payload)  # it was read once before, or it would have another problem as well
            arrived[purchase["txn_id"]] = _part(purchase)
    as_planned = [arrived[txn_id] == after for txn_id, after in planned.items() if txn_id in arrived]
    return sum(as_planned), len(as_planned) - sum(as_planned)


def _part(event: dict) -> dict:
    return {name: event.get(name) for name in CHANGED}
