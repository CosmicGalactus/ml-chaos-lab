"""Wire format v1. Request IDs identify inferences, never individual customers."""

from datetime import UTC, datetime
from typing import Annotated, Literal

from pydantic import (
    AfterValidator,
    AwareDatetime,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    StrictBool,
    StrictInt,
    StrictStr,
)

type Identifier = Annotated[
    str, Field(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:-]*$")
]
type Environment = Literal["production", "staging", "test"]
type FeatureName = Annotated[
    str, Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z_][a-zA-Z0-9_.-]*$")
]
type Score = Annotated[float, Field(strict=True, ge=0, le=1, allow_inf_nan=False)]
type Decision = Annotated[StrictInt, Field(ge=0, le=1)]
type Feature = (
    Annotated[StrictStr, Field(max_length=256, pattern=r"^[^\x00]*$")]
    | StrictBool
    | StrictInt
    | Annotated[float, Field(strict=True, allow_inf_nan=False)]
    | None
)


def _timestamp(value: object) -> str | datetime:
    if isinstance(value, datetime) or (isinstance(value, str) and "T" in value):
        return value
    raise ValueError("use an ISO timestamp with a time zone")


def _utc(value: datetime) -> datetime:
    try:
        return value.astimezone(UTC)
    except OverflowError as error:
        raise ValueError("timestamp outside UTC range") from error


type Timestamp = Annotated[AwareDatetime, BeforeValidator(_timestamp), AfterValidator(_utc)]


class Event(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
    schema_version: Annotated[StrictInt, Field(ge=1, le=1)]
    project: Identifier
    environment: Environment
    event_id: Identifier


class PredictionEvent(Event):
    occurred_at: Timestamp
    model_version: Identifier
    task: Literal["binary_classification"]
    score: Score
    predicted_class: Decision
    threshold: Score | None = None
    features: dict[FeatureName, Feature] = Field(default_factory=dict, max_length=64)
    latency_ms: Annotated[float, Field(strict=True, ge=0)] | None = None


class LabelEvent(Event):
    observed_at: Timestamp
    actual_class: Decision
    revision: Annotated[StrictInt, Field(ge=1, le=2147483647)]
