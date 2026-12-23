"""Plays the AI, for tests and for trying everything out without paying. It is no AI: it always takes the same
looks, and then follows a few fixed rules. So its answers say nothing about how good an AI would be."""

import json
from types import SimpleNamespace

LOOKS = [
    ("get_drift_report", {}), ("compare_models", {}), ("search_logs", {"query": "", "hours": 24}),
    ("get_metrics", {"name": "processed_recently", "hours": 24}),
]


class StandIn:
    NAME = "stand-in"

    def __init__(self) -> None:
        self.messages = self  # so that it is called like the real one

    def create(self, *, messages: list[dict], **_) -> SimpleNamespace:
        usage = SimpleNamespace(
            input_tokens=0, output_tokens=0, cache_creation_input_tokens=0, cache_read_input_tokens=0
        )
        if len(messages) == 1:
            calls = [SimpleNamespace(type="tool_use", id=f"look{i}", name=name, input=arguments)
                     for i, (name, arguments) in enumerate(LOOKS)]
            return SimpleNamespace(stop_reason="tool_use", content=calls, usage=usage)
        results = [json.loads(block["content"]) for block in messages[-1]["content"]]
        text = SimpleNamespace(type="text", text=json.dumps(self._answer(*results)))
        return SimpleNamespace(stop_reason="end_turn", content=[text], usage=usage)

    def _answer(self, drift: dict, models: dict, logs: dict, purchases: dict) -> dict:
        newest = purchases["rows"][-1] if purchases["rows"] else {}
        nobody, trial = "processed_recently[nobody]", models.get("now", {})
        worst = max((n for n in drift["now"] if "1d]" in n and "age" not in n), key=drift["now"].get, default=None)
        strange = next((n for n, gap in trial.items() if n.startswith("trial_input_gap[") and gap > 0.04), None)
        if newest.get(nobody):
            found = "broken_schema", "use simple rules", [(purchases, nobody, newest[nobody])]
        elif strange:
            found = "feature_skew", "roll back", [(models, strange, trial[strange])]
        elif trial.get("trial_agreement", 1) < 0.3:
            found = "bad_model", "roll back", [(models, "trial_agreement", trial["trial_agreement"])]
        elif worst and drift["now"][worst] > 0.06:
            found = "data_drift", "retrain", [(drift, worst, drift["now"][worst])]
        else:
            return {"summary": "Nothing fits.", "evidence": [], "against": [], "cause": "unknown",
                    "action": "call a human", "confidence": 0.5}
        cause, action, evidence = found
        return {
            "summary": "Said by the stand-in, not by an AI.", "cause": cause, "action": action, "confidence": 0.9,
            "evidence": [{"source": r["source"], "name": n, "value": v} for r, n, v in evidence], "against": [],
        }
