"""What the AI has to answer, and the check of it. Ordinary code, and no AI library."""

from typing import Literal, NamedTuple

from pydantic import BaseModel, ConfigDict, Field

from chaoslab.investigator.tools import facts
from chaoslab.recovery.policy import AUTOMATIC, CALL_A_HUMAN, objection
from chaoslab.recovery.rules import Diagnosis
from chaoslab.recovery.rules import Evidence as Measured

# What a model says about its confidence is not a probability. This is a first guess, until enough answers
# have been compared with the truth.
MIN_CONFIDENCE = 0.7
# Real seconds. Recovery waits a little longer, because the investigator needs a moment to notice.
ANSWERS_WITHIN, WAITS_FOR = 120, 150


class Evidence(BaseModel):
    model_config = ConfigDict(extra="forbid")

    source: str = Field(description="the result it comes from, for example compare_models:2")
    name: str = Field(description="the name of the number, exactly as in that result")
    value: float = Field(description="the number, exactly as in that result", allow_inf_nan=False)


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    summary: str = Field(description="two or three plain sentences for the person on duty")
    evidence: list[Evidence] = Field(description="the numbers that speak for this cause")
    against: list[Evidence] = Field(description="the numbers that do not fit it, or an empty list")
    cause: Literal["bad_model", "feature_skew", "broken_schema", "data_drift", "corrupted_labels", "unknown"]
    action: Literal["roll back", "use simple rules", "retrain", "call a human"]
    confidence: float = Field(description="how sure you are of the cause, from 0 to 1", allow_inf_nan=False)


class Step(NamedTuple):
    """One look."""

    source: str  # the tool and a number, such as compare_models:2
    arguments: dict | None
    result: dict | None
    error: str = ""


def check(answer: Answer, steps: list[Step], numbers: dict, subject: str, automatic: bool = True) -> str | None:
    """Why a human has to decide, or None if the action may simply be done."""
    if answer.action != CALL_A_HUMAN:
        if not 0 <= answer.confidence <= 1:
            return f"{answer.confidence} is no confidence"
        if answer.confidence < MIN_CONFIDENCE:
            return f"it is only {answer.confidence:.0%} sure"
        if answer.against:
            return f"some numbers speak against it: {', '.join(found.name for found in answer.against)}"
    seen = {(f"{step.source} {name}", float(value)) for step in steps for name, value in facts(step.result)}
    return objection(as_diagnosis(answer), numbers, subject, automatic, seen=seen)


def as_diagnosis(answer: Answer) -> Diagnosis:
    evidence = [Measured(f"{found.source} {found.name}", found.value, "") for found in answer.evidence]
    return Diagnosis(answer.cause, answer.action, evidence)


# The two lists of actions must never drift apart.
assert set(Answer.model_fields["action"].annotation.__args__) == {*AUTOMATIC.values(), CALL_A_HUMAN}
