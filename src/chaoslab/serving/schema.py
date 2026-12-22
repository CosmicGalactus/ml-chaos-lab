"""What valid events look like, for the API and the streams alike."""

from datetime import date
from typing import Annotated

import pandas as pd
from pydantic import BaseModel, Field, NaiveDatetime

# No control characters: PostgreSQL cannot store a NUL, and one would stop the worker.
Text = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\x00-\x1f]+$")]
# Real purchases lie well inside these limits. Without them, adding up absurd amounts, or dividing by
# a tiny one, gives infinity, which PostgreSQL cannot store as JSON.
Amount = Annotated[float, Field(ge=0.01, le=1_000_000, allow_inf_nan=False)]
Latitude = Annotated[float, Field(ge=-90, le=90)]
Longitude = Annotated[float, Field(ge=-180, le=180)]


class Transaction(BaseModel):
    txn_id: Text
    ts: NaiveDatetime  # local time without a zone, like the training data
    card: Text
    amount: Amount
    category: Text
    home_lat: Latitude
    home_long: Longitude
    merch_lat: Latitude
    merch_long: Longitude
    dob: date

    def to_txn(self) -> dict:
        """The form the feature code expects.

        It needs pandas timestamps: a plain datetime without a zone would be read in the
        computer's own time zone and shift every hour-based feature.
        """
        return {**self.model_dump(), "ts": pd.Timestamp(self.ts), "dob": pd.Timestamp(self.dob)}


class Label(BaseModel):
    """What the bank learns about a purchase later on."""

    txn_id: Text
    is_fraud: bool
    ts: NaiveDatetime  # when it became known, not when the purchase was made
