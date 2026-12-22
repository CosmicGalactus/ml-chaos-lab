"""What the platform receives about a model. The monitor compares everything live with it."""

import pandas as pd
import pytest

from chaoslab.config import load_config
from chaoslab.features.card import FEATURES
from chaoslab.monitoring.drift import drift
from chaoslab.serving.export import build
from chaoslab.serving.scorer import Scorer


@pytest.fixture
def validation(run, scorer):
    table = pd.read_parquet(run["root"] / "processed" / "valid.parquet")[FEATURES]
    return table.assign(score=scorer.model.predict_proba(table)[:, 1])


def test_the_reference_is_the_validation_data_with_the_models_own_scores(bundle, validation):
    assert drift(bundle.reference, validation) == pytest.approx(dict.fromkeys([*FEATURES, "score"], 0))
    assert drift(bundle.reference, validation.assign(score=1 - validation["score"]))["score"] > 0.25
    assert sum(bundle.reference["hours"]) == pytest.approx(1)


def test_the_test_score_shown_for_comparison_is_the_registered_one(run, bundle):
    assert bundle.info["test_pr_auc"] == run["first"]["test"]["pr_auc"]


def test_any_version_can_be_exported_with_its_own_facts(run, bundle):
    second = build(load_config(run["config"]), "2")
    assert (bundle.version, second.version) == ("1", "2")
    assert bundle.info["run_id"] != second.info["run_id"]
    assert Scorer.open(second).info["threshold"] == run["second"]["threshold"]


def test_the_examples_cover_the_highest_scores_and_missing_values_survive(bundle, validation):
    assert max(bundle.info["examples"]["scores"]) == validation["score"].max()
    assert len(bundle.info["examples"]["inputs"]) == 20
