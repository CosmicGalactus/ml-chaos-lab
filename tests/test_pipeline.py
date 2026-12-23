"""End to end on fake data: raw CSV -> prepared blocks -> registered model."""

import json
import os
import shutil
import subprocess
import sys

import mlflow
import numpy as np
import pandas as pd
import pytest
import yaml

from chaoslab.features.card import FEATURES, CardHistory
from chaoslab.serving.export import build
from chaoslab.training.train import fault_version, fit_lightgbm, miscalculate, mix_labels, train


def test_prepare_reports_fraud_rate_dates_missing_values_and_cutoffs(run):
    saved = json.loads((run["root"] / "processed" / "report.json").read_text())
    assert saved == run["report"]
    assert 0 < saved["fraud_rate"] < 0.1
    assert set(saved["cutoffs"]) == {"valid", "test", "stream"}
    assert {"first_transaction", "last_transaction", "missing_values", "rejected"} <= set(saved)


def test_stream_block_is_raw_so_live_code_must_build_its_own_features(run):
    stream = pd.read_parquet(run["root"] / "processed" / "stream.parquet")
    assert "count_24h" not in stream.columns and "ts" in stream.columns


def test_both_models_are_scored_and_the_better_validation_score_wins(run):
    scores = run["first"]["valid_pr_auc"]
    assert set(scores) == {"logistic_regression", "lightgbm"}
    assert run["first"]["winner"] == max(scores, key=scores.get)


def test_registered_version_carries_model_features_and_threshold(run):
    mlflow.set_tracking_uri(f"sqlite:///{run['root']}/mlflow.db")
    uri = "models:/fraud-unit@champion"
    metadata = mlflow.models.get_model_info(uri).metadata
    assert metadata["features"] == FEATURES
    assert metadata["threshold"] == run["first"]["threshold"]
    test = pd.read_parquet(run["root"] / "processed" / "test.parquet")
    scores = mlflow.sklearn.load_model(uri).predict_proba(test[FEATURES])[:, 1]
    assert len(scores) == len(test) and 0 <= scores.min() and scores.max() <= 1


def test_retraining_never_replaces_the_champion_by_itself(run):
    assert (run["first"]["alias"], run["second"]["alias"]) == ("champion", "candidate")
    client = mlflow.MlflowClient(f"sqlite:///{run['root']}/mlflow.db")
    assert int(client.get_model_version_by_alias("fraud-unit", "champion").version) == 1
    assert int(client.get_model_version_by_alias("fraud-unit", "candidate").version) == 2


def test_mlflow_does_not_report_to_its_makers():
    """By default it sends what it is used for. It leaves that out in tests and in CI, so look from outside."""
    look = "import chaoslab, mlflow.telemetry.utils as t; print(t.is_telemetry_disabled())"
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": os.environ.get("PYTHONPATH", "")}
    says = subprocess.run([sys.executable, "-c", look], env=env, capture_output=True, text=True, check=True)
    assert says.stdout.strip() == "True"


@pytest.mark.parametrize("share", [0.9, 0.97])
def test_only_the_wanted_share_of_the_labels_is_mixed(share):
    """A weaker fault mixes fewer. The number of frauds stays the same."""
    labels = pd.Series(np.random.default_rng(1).random(200_000) < 0.5).astype(int)
    mixed = mix_labels(labels, share, np.random.default_rng(2))
    assert mixed.sum() == labels.sum()
    assert (mixed != labels.to_numpy()).mean() == pytest.approx(share / 2, abs=0.01)  # half of them match by luck
    assert (mix_labels(labels, 0, np.random.default_rng(2)) == labels.to_numpy()).all()


def test_shuffled_labels_make_a_useless_model_that_can_be_recognised(lab):
    """The bad release to practise with. It must be bad every time, or CI would prove nothing."""
    client = mlflow.MlflowClient(lab["tracking_uri"])
    version = client.get_model_version_by_alias("fraud-unit", "candidate")
    run_data = client.get_run(version.run_id).data
    assert run_data.params["shuffled_labels"] == "True"
    champion = client.get_run(client.get_model_version("fraud-unit", "1").run_id).data
    assert run_data.metrics["test_pr_auc"] < 0.1
    assert champion.metrics["test_pr_auc"] > 0.5


def test_a_mistake_in_the_training_shows_nowhere_in_its_own_test(lab, bundle):
    """That is what makes it dangerous. Only what the version takes for normal gives it away."""
    version = fault_version(lab, mistake=("amount", 100))
    assert fault_version(lab, mistake=("amount", 100)) == version != fault_version(lab, mistake=("hour", 12))
    skewed = build(lab, version)
    assert skewed.info["test_pr_auc"] == pytest.approx(bundle.info["test_pr_auc"], abs=0.05)
    normal, strange = (b.reference["columns"] for b in (bundle, skewed))
    assert strange["amount"]["edges"] == pytest.approx([100 * edge for edge in normal["amount"]["edges"]])
    assert strange["age"] == normal["age"]
    facts = mlflow.MlflowClient(lab["tracking_uri"]).get_registered_model("fraud-unit").aliases
    assert version not in map(str, facts.values())  # nobody should try it by accident


def test_a_mistake_changes_one_input_and_nothing_else():
    purchases = pd.DataFrame({"hour": [0, 13, 23], "amount": [1.0, 2.0, 3.0]})
    assert miscalculate(purchases, "hour", 3)["hour"].tolist() == [3, 16, 2]
    wrong = miscalculate(purchases, "amount", 100)
    assert wrong["amount"].tolist() == [100, 200, 300] and wrong["hour"].tolist() == [0, 13, 23]


def test_no_lightgbm_leaf_rests_on_almost_no_evidence(run):
    """With rare fraud, near-empty leaves give huge scores and make training unstable."""
    folder = run["root"] / "processed"
    blocks = [pd.read_parquet(folder / f"{b}.parquet") for b in ("train", "valid")]
    trees = fit_lightgbm(*blocks)[-1].booster_.trees_to_dataframe()
    split_trees = trees[trees.groupby("tree_index")["node_index"].transform("size") > 1]
    leaves = split_trees[split_trees["left_child"].isna()]
    assert len(leaves) > 0
    assert leaves["weight"].min() >= 4.99  # LightGBM's evidence measure, minus rounding


def test_cards_file_is_what_was_known_when_the_stream_begins(run, offline):
    processed = run["root"] / "processed"
    history = CardHistory.from_dict(json.loads((processed / "cards.json").read_text()))
    live = []
    for txn in pd.read_parquet(processed / "stream.parquet").to_dict("records"):
        live.append(history.features(txn))
        history.add(txn)
    pd.testing.assert_frame_equal(
        pd.DataFrame(live)[FEATURES], offline.reset_index(drop=True), check_dtype=False, rtol=1e-12
    )


def test_the_test_block_influences_no_choice(run, tmp_path):
    """It is there to report an honest score. Here it is rubbish, and everything else stays the same."""
    shutil.copytree(run["root"] / "processed", tmp_path / "processed")
    test = pd.read_parquet(tmp_path / "processed" / "test.parquet")
    test.assign(is_fraud=1 - test["is_fraud"], amount=1.0).to_parquet(tmp_path / "processed" / "test.parquet")
    config = yaml.safe_load(run["config"].read_text())
    config |= {"processed_dir": str(tmp_path / "processed"), "tracking_uri": f"sqlite:///{tmp_path}/mlflow.db",
               "artifact_dir": str(tmp_path / "artifacts")}
    (tmp_path / "config.yaml").write_text(yaml.safe_dump(config))
    again = train(tmp_path / "config.yaml")
    assert again["test"]["pr_auc"] != run["first"]["test"]["pr_auc"]
    assert (again["winner"], again["threshold"]) == (run["first"]["winner"], run["first"]["threshold"])
