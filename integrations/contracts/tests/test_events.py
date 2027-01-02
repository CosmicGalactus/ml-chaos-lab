import json
from pathlib import Path

import pytest
from chaoslab_contracts import LabelEvent, PredictionEvent
from pydantic import ValidationError

FIXTURES = Path(__file__).parent / "fixtures"
PRED = json.loads((FIXTURES / "prediction.json").read_text())
LABEL = json.loads((FIXTURES / "label.json").read_text())


@pytest.mark.parametrize("model, data", [(PredictionEvent, PRED), (LabelEvent, LABEL)])
def test_wire_roundtrip(model, data):
    event = model.model_validate(data)
    assert model.model_validate_json(event.model_dump_json()) == event
    assert event.model_dump(mode="json", exclude_unset=True) == data
    assert model.model_json_schema()["additionalProperties"] is False


@pytest.mark.parametrize(
    "key,value",
    [
        ("schema_version", True),
        ("schema_version", 2),
        ("event_id", ""),
        ("model_version", "x" * 129),
        ("project", " invalid"),
        ("environment", "dev"),
        ("task", "regression"),
        ("score", True),
        ("score", "0.8"),
        ("score", 1.01),
        ("threshold", float("nan")),
        ("latency_ms", -1),
        ("latency_ms", float("inf")),
        ("occurred_at", "2026-01-01T12:00:00"),
        ("occurred_at", 1767240000),
        ("predicted_class", True),
        ("predicted_class", 2),
        ("extra", 2),
        ("features", {"a": []}),
        ("features", {"a": float("inf")}),
        ("features", {"a": "x" * 257}),
        ("features", {"a": "a\x00b"}),
        ("features", {"x" * 65: 1}),
        ("features", {f"x{k}": k for k in range(65)}),
    ],
)
def test_invalid_prediction(key, value):
    with pytest.raises(ValidationError):
        PredictionEvent.model_validate(PRED | {key: value})


@pytest.mark.parametrize(
    "key,value",
    [
        ("revision", 0),
        ("revision", True),
        ("revision", 2**31),
        ("actual_class", False),
        ("observed_at", "2026-01-01"),
    ],
)
def test_invalid_label(key, value):
    with pytest.raises(ValidationError):
        LabelEvent.model_validate(LABEL | {key: value})


def test_utc_and_feature_types():
    values = {"a": 1, "b": False, "c": None, "d": "yes", "e": 1.5}
    event = PredictionEvent(
        **(PRED | {"occurred_at": "2026-01-01T17:30:00+05:30", "features": values})
    )
    assert event.occurred_at == PredictionEvent(**PRED).occurred_at
    assert {k: type(v) for k, v in event.features.items()} == {
        k: type(v) for k, v in values.items()
    }
    assert "c" in event.features and "missing" not in event.features
    assert PredictionEvent(**(PRED | {"features": {}})).features == {}


@pytest.mark.parametrize("key", ["schema_version", "event_id", "project", "occurred_at", "score"])
def test_required(key):
    with pytest.raises(ValidationError):
        PredictionEvent(**{k: v for k, v in PRED.items() if k != key})
