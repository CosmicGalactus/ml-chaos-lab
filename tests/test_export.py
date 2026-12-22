"""What the platform receives about the model. The monitor compares everything live with it."""

import json

import pandas as pd
import pytest

from chaoslab.features.card import FEATURES
from chaoslab.monitoring.drift import drift
from chaoslab.serving.export import export
from chaoslab.serving.scorer import Scorer


@pytest.fixture
def validation(run, bundle):
    table = pd.read_parquet(run["root"] / "processed" / "valid.parquet")[FEATURES]
    return table.assign(score=Scorer.load(bundle).model.predict_proba(table)[:, 1])


def test_the_reference_is_the_validation_data_with_the_models_own_scores(bundle, validation):
    reference = json.loads((bundle / "reference.json").read_text())
    assert drift(reference, validation) == pytest.approx(dict.fromkeys([*FEATURES, "score"], 0))
    assert drift(reference, validation.assign(score=1 - validation["score"]))["score"] > 0.25
    assert sum(reference["hours"]) == pytest.approx(1)


def test_an_export_replaces_what_an_older_model_left_behind(run, tmp_path, bundle):
    (tmp_path / "reference.json").write_text("{}")
    export(run["config"], tmp_path)
    assert (tmp_path / "reference.json").read_text() == (bundle / "reference.json").read_text()


def test_the_test_score_shown_for_comparison_is_the_registered_one(run, bundle):
    info = json.loads((bundle / "info.json").read_text())
    assert info["test_pr_auc"] == run["first"]["test"]["pr_auc"]
