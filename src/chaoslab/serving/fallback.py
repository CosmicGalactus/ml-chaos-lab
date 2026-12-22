"""Simple rules for purchases that no model can score, because something is missing.

They are far worse than a model, but better than no answer. Measured on the real stream, with a quarter
of all amounts missing: the first rule finds 83% of the frauds among these purchases. If every amount
is missing, there are no alerts of the model to go by. Then the second one still finds 30%.
"""

from collections.abc import Iterable
from datetime import datetime, timedelta
from typing import Annotated, NamedTuple

from pydantic import BaseModel, Field, NaiveDatetime, ValidationError

from chaoslab.serving.schema import Text

# Fraud comes in bursts on one card.
SUSPICIOUS_FOR = timedelta(days=1)
# In the training data, more than 5% of all purchases of these kinds in these two hours were fraud.
# Anywhere else, it was less.
RISKY_HOURS = (22, 23)
RISKY_SHOPS = ("grocery_pos", "misc_net", "shopping_net")


class Remains(BaseModel):
    """What must at least be left of a purchase."""

    txn_id: Text
    # Far outside, simple sums with days would fail.
    ts: Annotated[NaiveDatetime, Field(gt=datetime(1900, 1, 1), lt=datetime(2200, 1, 1))]
    card: Text
    category: Text


class EmergencyAnswer(NamedTuple):
    alert: bool
    rule: str


def read(payload: bytes | None) -> Remains | None:
    try:
        return Remains.model_validate_json(payload or b"")
    except ValidationError:
        return None


def answer(purchase: Remains, alerts: Iterable[datetime]) -> EmergencyAnswer:
    """`alerts` says when a model raised one on this card."""
    if any(timedelta(0) <= purchase.ts - alert <= SUSPICIOUS_FOR for alert in alerts):
        return EmergencyAnswer(True, "an alert on this card in the last day")
    if purchase.ts.hour in RISKY_HOURS and purchase.category in RISKY_SHOPS:
        return EmergencyAnswer(True, "a risky kind of shop late in the evening")
    return EmergencyAnswer(False, "no rule")
