"""End to end on fake data: raw CSV -> prepared blocks -> registered model."""

import json

import mlflow
import pandas as pd

from chaoslab.features.card import FEATURES, CardHistory
from chaoslab.training.train import fit_lightgbm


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


def test_shuffled_labels_make_a_useless_model_that_can_be_recognised(lab):
    """The bad release to practise with. It must be bad every time, or CI would prove nothing."""
    client = mlflow.MlflowClient(lab["tracking_uri"])
    version = client.get_model_version_by_alias("fraud-unit", "candidate")
    run_data = client.get_run(version.run_id).data
    assert run_data.params["shuffled_labels"] == "True"
    champion = client.get_run(client.get_model_version("fraud-unit", "1").run_id).data
    assert run_data.metrics["test_pr_auc"] < 0.1
    assert champion.metrics["test_pr_auc"] > 0.5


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
