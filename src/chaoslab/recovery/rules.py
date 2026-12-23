"""Simple rules: is something wrong, what is the cause, and what helps?

They see one round of the monitor's numbers and nothing else. Neither the log of the injected faults nor
a new version's test score is in there, because that would give the answer away.

All limits were chosen on 72 healthy days that no model has learned from, and then checked on the 90 days
of the stream. How well they find faults was only looked at with the seeds 1 and 2.
"""

from typing import NamedTuple

# In healthy data, not one purchase is broken.
MIN_BROKEN, BROKEN_SHARE = 10, 0.02

# Of all purchases that the champion or the version on trial flags, how many do both flag? At first, a
# healthy version can disagree a lot: the lowest was 37% after 30 flagged purchases, and 57% after 60. A
# useless one never got above 23% and 15%.
AGREEMENT = {60: 0.55, 30: 0.30}  # at least so much, after so many flagged purchases
WORSE_ON_LABELS = 0.05  # PR-AUC

# How much stranger may an input be to the version on trial than to the champion? For healthy versions, also when
# trained on other days, it was never above 0.015. Amounts in another unit are above 0.07 on every day, and hours
# of another time zone on some days.
GAP = 0.04

# On healthy days, these four never got above 0.02. After a day of even weak drift, one is above 0.08.
# The others are left out: age, scores and how often cards are used also move without a fault.
STEADY_INPUTS = ("amount", "category", "distance_from_home_km", "amount_vs_card_avg")
MOVED = 0.06

# In healthy weeks, the champion caught at most 8 points less than on the test block.
MISSED = 0.10


class Evidence(NamedTuple):
    name: str  # of a number in the round
    value: float
    limit: str  # in words, for people


class Diagnosis(NamedTuple):
    cause: str
    action: str
    evidence: list[Evidence]


# What an alarm means, and what helps. `diagnose` knows one more: a version on trial may also be bad because its
# training computed an input otherwise.
MEANING = {
    "purchases_broken": ("broken_schema", "use simple rules"),
    "trial_looks_bad": ("bad_model", "roll back"),
    "inputs_moved": ("data_drift", "retrain"),
    "frauds_missed": ("unknown", "call a human"),
}


def judge(numbers: dict) -> dict[tuple[str, str], list[Evidence]]:
    """Every alarm that these numbers can decide, with what speaks for it. An empty list means all is well.

    An alarm that is missing here cannot be judged, because a number is missing. That is not good news.
    The second part of its name is the model version, if it is about one.
    """
    champion, canary = numbers["champion"], numbers["canary"]
    found = {
        ("purchases_broken", ""): _broken(numbers),
        ("inputs_moved", ""): _moved(numbers),
        ("frauds_missed", champion): _missed(numbers, champion),
    }
    if canary:
        found["trial_looks_bad", canary] = _trial(numbers, champion, canary)
    return {alarm: evidence for alarm, evidence in found.items() if evidence is not None}


def diagnose(numbers: dict, alarm: str, subject: str) -> Diagnosis:
    """The cause of an alarm, from the round that raised it."""
    evidence = judge(numbers)[alarm, subject]
    if any(found.name.startswith("trial_input_gap[") for found in evidence):
        return Diagnosis("feature_skew", "roll back", evidence)
    return Diagnosis(*MEANING[alarm], evidence)


def broken_and_all(numbers: dict) -> tuple[float, float] | None:
    """Of the last purchases, how many could no model score? None if nobody knows."""
    counts = [numbers.get(f"processed_recently[{who}]") for who in ("nobody", "simple rules", "a model")]
    return None if None in counts or not sum(counts) else (sum(counts[:2]), sum(counts))


def least_agreement(numbers: dict) -> float:
    """How much two versions must agree. That depends on how many purchases they have flagged."""
    flagged = sum(value for name, value in numbers.items() if name.startswith("trial_alerts["))
    return next((limit for count, limit in AGREEMENT.items() if flagged >= count), 0)


def _broken(numbers: dict) -> list[Evidence] | None:
    counts = broken_and_all(numbers)
    if counts is None:
        return None
    broken, every = counts
    if broken < MIN_BROKEN or broken < BROKEN_SHARE * every:
        return []
    limit = f"together below {MIN_BROKEN}, or below {BROKEN_SHARE:.0%} of all"
    names = [f"processed_recently[{who}]" for who in ("nobody", "simple rules")]
    return [Evidence(name, numbers[name], limit) for name in names]


def _trial(numbers: dict, champion: str, canary: str) -> list[Evidence] | None:
    failures, agreement = numbers.get("trial_failures"), numbers.get("trial_agreement")
    evidence = []
    if failures:
        evidence.append(Evidence("trial_failures", failures, "none"))
    # After drift, a new version has to disagree, because it is the champion that is wrong. So it does not
    # count for one that has already beaten the champion on newer labels.
    gated = bool(numbers.get("trial_gated"))
    if agreement is not None and not gated:
        limit = least_agreement(numbers)
        if agreement < limit:
            evidence.append(Evidence("trial_agreement", agreement, f"at least {limit:.2f}"))
    if not gated:  # the inputs have to look different to it as well
        evidence += [Evidence(name, gap, f"at most {GAP}") for name, gap in numbers.items()
                     if name.startswith("trial_input_gap[") and gap > GAP]
    old = numbers.get(f"trial_pr_auc[champion, {champion}]")
    new = numbers.get(f"trial_pr_auc[canary, {canary}]")
    if None not in (old, new) and new < old - WORSE_ON_LABELS:
        evidence.append(Evidence(f"trial_pr_auc[canary, {canary}]", new, f"at least {old - WORSE_ON_LABELS:.2f}"))
    enough = failures is not None and (gated or agreement is not None)
    return evidence if evidence or enough else None


def _moved(numbers: dict) -> list[Evidence] | None:
    psi = {name: numbers.get(name) for name in (f"drift_psi[{column}, 1d]" for column in STEADY_INPUTS)}
    if None in psi.values():
        return None
    return [Evidence(name, value, f"at most {MOVED}") for name, value in psi.items() if value > MOVED]


def _missed(numbers: dict, champion: str) -> list[Evidence] | None:
    name = f"live_recall[{champion}]"
    live, expected = numbers.get(name), numbers.get(f"expected_recall[{champion}]")
    if None in (live, expected):
        return None
    lowest = expected - MISSED
    return [Evidence(name, live, f"at least {lowest:.2f}")] if live < lowest else []
