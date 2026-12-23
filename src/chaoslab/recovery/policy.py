"""What may be done without asking anyone. Every diagnosis has to pass here, whoever made it.

This is what keeps a wrong or invented answer of an AI from doing harm.
"""

from chaoslab.recovery.rules import Diagnosis, judge

CALL_A_HUMAN = "call a human"
AUTOMATIC = {
    "bad_model": "roll back",
    "feature_skew": "roll back",
    "broken_schema": "use simple rules",
    "data_drift": "retrain",
}


def objection(
    diagnosis: Diagnosis, numbers: dict, subject: str, automatic: bool = True, *,
    seen: set[tuple[str, float]] | None = None,
) -> str | None:
    """Why a human has to decide this, or None if it may simply be done. `numbers` is the round that raised
    the alarm, and `subject` the version that it is about. `seen` are the facts that count as evidence, if
    not only that round does."""
    if diagnosis.action == CALL_A_HUMAN:
        return None
    if not automatic:
        return "automatic recovery is switched off"
    if AUTOMATIC.get(diagnosis.cause) != diagnosis.action:
        return f"'{diagnosis.action}' is no remedy for '{diagnosis.cause}'"
    if diagnosis.action == "roll back" and (not subject or subject != numbers.get("canary")):
        return f"version '{subject}' is not on trial, and only a human may remove a champion"
    if diagnosis.action != "roll back" and subject and subject == numbers.get("canary"):
        return f"version '{subject}' looks bad and would still be on trial"
    if not diagnosis.evidence:
        return "there is no evidence"
    seen = set(numbers.items()) if seen is None else seen
    for evidence in diagnosis.evidence:
        if (evidence.name, evidence.value) not in seen:
            return f"the evidence is wrong: {evidence.name} was not {evidence.value}"
    return _contradiction(diagnosis.cause, numbers)


def _contradiction(cause: str, numbers: dict) -> str | None:
    """The least that must be true for a cause: the numbers raise the alarm that goes with it. Evidence can be
    true and still have nothing to do with it."""
    if cause in ("bad_model", "feature_skew"):
        return None  # that the version is on trial is enough, because ending a trial does little harm
    alarm, says = {
        "broken_schema": (("purchases_broken", ""), "too few purchases are broken"),
        "data_drift": (("inputs_moved", ""), "the inputs have not moved far enough"),
    }[cause]
    return None if judge(numbers).get(alarm) else says
