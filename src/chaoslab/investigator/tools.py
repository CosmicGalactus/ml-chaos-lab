"""What the AI can do: look. Each tool is a plain function of a case, so it cannot change anything.

The names of the tools come from the plan of this project. The AI never sees the database, Kubernetes or the
model registry.
"""

from datetime import datetime, timedelta
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from chaoslab.investigator.case import Case

MAX_ROWS = 24  # more would cost more, and hide what matters
FAMILIES = Literal[
    "processed_recently", "drift_psi", "alert_share", "expected_alert_share", "alerts_last_day", "purchases_last_day",
    "live_pr_auc", "live_recall", "live_precision", "expected_recall", "frauds_caught_share", "labels_overdue",
    "label_window_purchases", "label_window_frauds", "wrong_hour_share", "trial_agreement", "trial_alerts",
    "trial_failures", "trial_purchases", "trial_pr_auc", "trial_input_gap",
]


class _Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class GetMetrics(_Arguments):
    """One kind of number over time, newest last. The square brackets in a name say what it is about, for
    example a model version or an input."""

    name: FAMILIES
    hours: int = Field(ge=1, le=240, description="how many simulated hours to look back, 1 to 240")

    def run(self, case: Case) -> dict:
        rows = [
            {"at": _time(at), **_family(numbers, self.name)}
            for at, numbers in case.rounds if at >= case.at - timedelta(hours=self.hours)
        ]
        every = -(-len(rows) // MAX_ROWS) or 1
        return {"rows": rows[::-1][::every][::-1]}  # counted from the end, so the newest is always there


class GetDriftReport(_Arguments):
    """How far each input and the champion's scores have moved from what is normal for the champion (PSI, 0
    means not at all): now, a day ago, and at most in the days before that."""

    def run(self, case: Case) -> dict:
        day = timedelta(days=1)
        before = [_family(numbers, "drift_psi") for at, numbers in case.rounds if at < case.at - 2 * day]
        a_day_ago = [numbers for at, numbers in case.rounds if at <= case.at - day]
        highest = {}
        for found in before:
            for name, value in found.items():
                highest[name] = max(value, highest.get(name, value))
        return {
            "now": _family(case.rounds[-1][1], "drift_psi"),
            "a day ago": _family(a_day_ago[-1], "drift_psi") if a_day_ago else {},
            "highest in the days before that": highest,
        }


class CompareModels(_Arguments):
    """The version on trial against the champion, on the same purchases. Only during a trial."""

    def run(self, case: Case) -> dict:
        numbers = case.rounds[-1][1]
        found = {"champion": numbers["champion"], "on trial": numbers["canary"]}
        if numbers["canary"]:
            found["now"] = {n: _short(v) for n, v in numbers.items() if n.startswith("trial_") or n == "canary_share"}
        return found


class GetRecentChanges(_Arguments):
    """Releases of model versions and earlier incidents. The time is empty for what came before the first
    measurement."""

    days: int = Field(ge=1, le=100, description="how many simulated days to look back, 1 to 100")

    def run(self, case: Case) -> dict:
        since = case.at - timedelta(days=self.days)
        first = case.rounds[0][0]

        def recent(entries):
            return [{**e, "at": e["at"] and _time(e["at"])} for e in entries if (e["at"] or first) >= since]

        return {"releases": recent(case.releases), "earlier incidents": recent(case.earlier)}


class SearchLogs(_Arguments):
    """What the worker wrote about purchases that it could not accept, summed up by message."""

    query: str = Field(pattern="^[^\\x00]*$", description="a part of the message, or empty for all of them")
    hours: int = Field(ge=1, le=240, description="how many simulated hours to look back, 1 to 240")

    def run(self, case: Case) -> dict:
        found = {}
        for entry in case.set_aside:  # counted by the hour, and the first one counts if any part of it does
            if entry["at"] > case.at - timedelta(hours=self.hours + 1) and self.query.lower() in entry["message"].lower():
                known = found.setdefault(entry["message"], {"message": entry["message"], "count": 0, "first": _time(entry["at"])})
                known["count"] += entry["count"]
                known["last"] = _time(entry["at"])
        return {"messages": sorted(found.values(), key=lambda entry: -entry["count"])[:MAX_ROWS]}


_KINDS = {
    "get_metrics": GetMetrics, "get_drift_report": GetDriftReport, "compare_models": CompareModels,
    "get_recent_changes": GetRecentChanges, "search_logs": SearchLogs,
}


def _describe(name: str, kind: type[_Arguments]) -> dict:
    schema = kind.model_json_schema()
    properties = {
        # The limits stand in the description, because the interface does not enforce them. `call` does.
        field: {key: value for key, value in found.items() if key in ("type", "enum", "description")}
        for field, found in schema.get("properties", {}).items()
    }
    return {
        "name": name, "description": " ".join(kind.__doc__.split()), "strict": True,
        "input_schema": {
            "type": "object", "properties": properties, "required": list(properties), "additionalProperties": False,
        },
    }


TOOLS = [_describe(name, kind) for name, kind in _KINDS.items()]


def call(case: Case, name: str, arguments: dict) -> dict:
    """Raises ValueError if there is no such tool, or if the arguments make no sense."""
    if name not in _KINDS:
        raise ValueError(f"There is no tool {name}")
    try:
        return _KINDS[name].model_validate(arguments).run(case)
    except ValidationError as error:
        raise ValueError("; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}" for e in error.errors())) from error


def facts(result) -> set[tuple[str, float]]:
    """Every number in a result with its name. This is what counts as evidence."""
    if isinstance(result, list):
        return set().union(*map(facts, result))
    if not isinstance(result, dict):
        return set()
    found = {(k, v) for k, v in result.items() if isinstance(v, (int, float)) and not isinstance(v, bool)}
    return found.union(*(facts(value) for value in result.values()))


def _family(numbers: dict, family: str) -> dict:
    return {name: _short(value) for name, value in numbers.items() if name == family or name.startswith(f"{family}[")}


def _short(value):
    """Four digits are enough, but a whole number stays as it is."""
    return float(f"{value:.4g}") if isinstance(value, float) and not value.is_integer() else value


def _time(at: datetime) -> str:
    return f"{at:%Y-%m-%d %H:%M}"
