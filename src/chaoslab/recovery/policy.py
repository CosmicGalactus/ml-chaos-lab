"""What may be done without asking anyone. Every diagnosis has to pass here, whoever made it.

An AI will make them later. Then this is what keeps a wrong or invented answer from doing harm.
"""

from chaoslab.recovery.rules import Diagnosis

CALL_A_HUMAN = "call a human"
AUTOMATIC = {
    "bad_model": "roll back",
    "broken_schema": "use simple rules",
    "data_drift": "retrain",
}


def objection(diagnosis: Diagnosis, numbers: dict, subject: str, automatic: bool = True) -> str | None:
    """Why a human has to decide this, or None if it may simply be done. `numbers` is the round that raised
    the alarm, and `subject` the version that it is about."""
    if diagnosis.action == CALL_A_HUMAN:
        return None
    if not automatic:
        return "automatic recovery is switched off"
    if AUTOMATIC.get(diagnosis.cause) != diagnosis.action:
        return f"'{diagnosis.action}' is no remedy for '{diagnosis.cause}'"
    if diagnosis.action == "roll back" and (not subject or subject != numbers.get("canary")):
        return f"version '{subject}' is not on trial, and only a human may remove a champion"
    if not diagnosis.evidence:
        return "there is no evidence"
    for evidence in diagnosis.evidence:
        if evidence.name not in numbers or numbers[evidence.name] != evidence.value:
            return f"the evidence is wrong: {evidence.name} was not {evidence.value}"
    return None
