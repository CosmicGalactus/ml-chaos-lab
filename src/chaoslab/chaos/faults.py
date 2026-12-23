"""What each fault does to the purchases, and how strong it is.

Whether a purchase is hit depends only on the fault's config and the purchase itself. So the same
config always gives the same experiment, even if the replay crashes and sends some of it again.

The platform must find out by itself what is wrong. That is why nothing here writes to its logs, its
database or the messages in Kafka.
"""

import hashlib
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Literal

import yaml
from confluent_kafka.admin import AdminClient
from pydantic import BaseModel, ConfigDict, Field, NaiveDatetime

# How strong "low", "medium" and "high" are. Measured on two weeks of the real stream (healthy PR-AUC
# 0.98): each step does visibly more harm than the one before.
SHUFFLED_LABELS = {"low": 0.90, "medium": 0.97, "high": 1.0}  # PR-AUC about 0.83, 0.68, below 0.1
# What the training computed otherwise than the live platform: the clock of another time zone, in hours, or
# another unit for amounts. In their own tests, all of them look perfect.
# shortcut: one mistake for each of the seeds 1 to 5, and seed 6 is seed 1 again. Add more if more seeds are needed.
MISCALCULATED = {
    "low": (("amount", 1.3), ("hour", 3), ("amount", 0.75), ("hour", -3), ("amount", 1.4)),
    "medium": (("amount", 2), ("hour", 6), ("amount", 0.5), ("hour", -6), ("amount", 1.7)),
    "high": (("amount", 100), ("hour", 12), ("amount", 0.01), ("hour", -10), ("amount", 1000)),
}
BROKEN_SHARE = {"low": 0.05, "medium": 0.25, "high": 1.0}  # of all purchases
# Of all labels. Fraud is so rare that one wrong label in a thousand already makes a healthy model look bad: it
# seems to catch 80% instead of 97%. The others give 47% and 8%.
FLIPPED_LABELS = {"low": 0.001, "medium": 0.005, "high": 0.05}
DRIFT = {"low": (1.25, 0.1), "medium": (1.5, 0.2), "high": (2.0, 0.3)}  # PR-AUC 0.83, 0.61, 0.37
DRIFT_TARGETS = ("travel", "misc_net", "shopping_net")  # one of these suddenly becomes popular
# These two do not touch any purchase. A model that was trained badly takes the normal way of a release.
IN_A_MODEL = ("bad_model", "feature_skew")
MAX_AMOUNT = 1_000_000  # more would be refused as invalid, which is another fault


class Fault(BaseModel):
    """One config file."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["bad_model", "feature_skew", "broken_schema", "data_drift", "corrupted_labels"]
    severity: Literal["low", "medium", "high"]
    # In simulated time. The start counts from the beginning of the stream, not from the moment when
    # someone types the command. Otherwise the same config would hit other purchases each time.
    start_day: float = Field(ge=0)
    duration_days: float = Field(gt=0)
    seed: int


def load_fault(path: str | Path) -> Fault:
    return Fault.model_validate(yaml.safe_load(Path(path).read_text()))


class Active(BaseModel):
    """A fault with its place in one stream."""

    id: str
    fault: Fault
    start: NaiveDatetime
    end: NaiveDatetime
    stream: str  # which stream it belongs to, see `stream_id`

    def write(self, path: str | Path) -> None:
        """In one step, so the replay never reads half of it."""
        unfinished = Path(path).with_suffix(".unfinished")
        unfinished.write_text(self.model_dump_json())
        os.replace(unfinished, path)

    @classmethod
    def read(cls, path: str | Path) -> "Active | None":
        try:
            return cls.model_validate_json(Path(path).read_text())
        except (OSError, ValueError):  # a problem here must never stop the replay
            return None

    def change(self, event: dict, due: datetime) -> dict:
        """The purchase or the label as the replay sends it."""
        about_labels = self.fault.type == "corrupted_labels"
        if not self.start <= due < self.end or ("is_fraud" in event) != about_labels:
            return event
        change = {"broken_schema": _break_schema, "data_drift": _drift, "corrupted_labels": _flip}.get(self.fault.type)
        return change(event, self.fault) if change else event


def _break_schema(purchase: dict, fault: Fault) -> dict:
    """The amount gets another name, or goes missing, as after a careless update of the sender."""
    if _number(fault, purchase["txn_id"]) < BROKEN_SHARE[fault.severity]:
        amount = purchase.pop("amount")
        if fault.seed % 2 == 0:
            purchase["amt"] = amount
    return purchase


def _drift(purchase: dict, fault: Fault) -> dict:
    """Everything gets more expensive, and one kind of shop becomes popular."""
    factor, moved = DRIFT[fault.severity]
    purchase["amount"] = min(round(purchase["amount"] * factor, 2), MAX_AMOUNT)
    if _number(fault, purchase["txn_id"]) < moved:
        purchase["category"] = DRIFT_TARGETS[fault.seed % len(DRIFT_TARGETS)]
    return purchase


def _flip(label: dict, fault: Fault) -> dict:
    """The bank gets it wrong: a fraud that nobody reports, or a customer who denies an honest purchase."""
    if _number(fault, label["txn_id"]) < FLIPPED_LABELS[fault.severity]:
        label["is_fraud"] = not label["is_fraud"]
    return label


def _number(fault: Fault, txn_id: str) -> float:
    """Between 0 and 1, random but always the same for this purchase and seed."""
    digest = hashlib.sha256(f"{fault.type}/{fault.seed}/{txn_id}".encode()).digest()
    return int.from_bytes(digest[:8]) / 2**64


class FaultFile:
    """The fault that is active right now. The replay looks again and again, so one can be injected
    while it runs."""

    def __init__(self, path: str | Path, stream: str, every: float = 0.5) -> None:
        self._path, self._stream, self._every = path, stream, every
        self._active, self._next_look = None, 0.0

    def change(self, event: dict, due: datetime) -> dict:
        if time.monotonic() >= self._next_look:
            self._active, self._next_look = Active.read(self._path), time.monotonic() + self._every
        if self._active is None or self._active.stream != self._stream:
            return event
        return self._active.change(event, due)


def stream_id(servers: str) -> str:
    """Kafka gets a new identity when its data is erased. After that, the same simulated days come
    again, and a fault from the old stream must not."""
    admin = AdminClient({"bootstrap.servers": servers})
    for _ in range(60):
        name = admin.list_topics(timeout=10).cluster_id
        if name and not name.endswith("initializing"):  # what Redpanda says just after its first start
            return name
        time.sleep(0.5)
    raise TimeoutError("Kafka does not say which cluster it is")
