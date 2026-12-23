"""What valid events look like, for the API and the streams alike."""

import re
from datetime import date
from typing import Annotated

import pandas as pd
from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    NaiveDatetime,
    ValidationInfo,
    field_validator,
)

# No control characters: PostgreSQL cannot store a NUL, and one would stop the worker.
Text = Annotated[str, Field(min_length=1, max_length=64, pattern=r"^[^\x00-\x1f]+$")]
# Real purchases lie well inside these limits. Without them, adding up absurd amounts, or dividing by
# a tiny one, gives infinity, which PostgreSQL cannot store as JSON.
# Strict: `true` is no amount, and neither is a text. Whole numbers are fine.
Amount = Annotated[float, Field(strict=True, ge=0.01, le=1_000_000, allow_inf_nan=False)]
Latitude = Annotated[float, Field(strict=True, ge=-90, le=90)]
Longitude = Annotated[float, Field(strict=True, ge=-180, le=180)]


def _is_written_as_a_date(value: object) -> object:
    if not re.fullmatch(r"\d{4}-\d\d-\d\d", str(value)):  # a number would count as seconds since 1970
        raise ValueError("a date looks like 1990-01-31")
    return value


def _is_written_as_a_time(value: object) -> object:
    if not re.match(r"\d{4}-\d\d-\d\d[T ]\d\d:\d\d", str(value)):  # a date alone would count as midnight
        raise ValueError("a time looks like 2021-01-05T23:15:00")
    return value


Birthday = Annotated[date, BeforeValidator(_is_written_as_a_date)]
# Without a zone, like the training data. The hour is an input of the model, so it must not be made up.
Time = Annotated[NaiveDatetime, BeforeValidator(_is_written_as_a_time)]


class Transaction(BaseModel):
    # What the page /docs fills in. Its own example would have a time with a zone.
    model_config = ConfigDict(json_schema_extra={"examples": [{
        "txn_id": "try-1", "ts": "2021-01-05T23:15:00", "card": "a-new-card", "amount": 42.5,
        "category": "travel", "home_lat": 40.7, "home_long": -74.0, "merch_lat": 40.8,
        "merch_long": -73.9, "dob": "1990-01-31",
    }]})

    txn_id: Text
    ts: Time
    card: Text
    amount: Amount
    category: Text
    home_lat: Latitude
    home_long: Longitude
    merch_lat: Latitude
    merch_long: Longitude
    dob: Birthday

    @field_validator("dob")
    @classmethod
    def _born_before_the_purchase(cls, dob: date, info: ValidationInfo) -> date:
        """A negative age is an error of the sender, and not every model can cope with one."""
        if "ts" in info.data and dob > info.data["ts"].date():
            raise ValueError("the date of birth is after the purchase")
        return dob

    def to_txn(self) -> dict:
        """The form the feature code expects.

        It needs pandas timestamps: a plain datetime without a zone would be read in the
        computer's own time zone and shift every hour-based feature.
        """
        return {**self.model_dump(), "ts": pd.Timestamp(self.ts), "dob": pd.Timestamp(self.dob)}


class Label(BaseModel):
    """What the bank learns about a purchase later on."""

    txn_id: Text
    is_fraud: Annotated[bool, Field(strict=True)]
    ts: Time  # when it became known, not when the purchase was made
