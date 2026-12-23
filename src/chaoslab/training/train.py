"""Train two models, keep the better one, and register it in MLflow.

    python -m chaoslab.training.train --config configs/sample.yaml

With --shuffle-labels it trains a useless model on purpose, to practise replacing a bad release.
"""

import argparse
import hashlib
import json
import tempfile
from pathlib import Path

import lightgbm as lgb
import mlflow
import numpy as np
import pandas as pd
from mlflow.exceptions import MlflowException
from sklearn.compose import make_column_transformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, OrdinalEncoder, StandardScaler

from chaoslab.config import load_config
from chaoslab.features.card import FEATURES
from chaoslab.training.metrics import evaluate, pick_threshold

NUMERIC = [f for f in FEATURES if f != "category"]


def fit_logistic(train: pd.DataFrame, valid: pd.DataFrame) -> Pipeline:
    """The baseline. If LightGBM cannot beat this, the extra complexity is not worth it."""
    numeric = make_pipeline(
        SimpleImputer(strategy="median"),
        FunctionTransformer(np.log1p, feature_names_out="one-to-one"),  # amounts are very skewed
        StandardScaler(),
    )
    encode = make_column_transformer(
        (numeric, NUMERIC), (OneHotEncoder(handle_unknown="ignore"), ["category"])
    )
    model = Pipeline([("encode", encode), ("model", LogisticRegression(max_iter=1000))])
    return model.fit(train[FEATURES], train["is_fraud"])


def fit_lightgbm(
    train: pd.DataFrame, valid: pd.DataFrame | None = None, trees: int = 1000, weights: pd.Series | None = None
) -> Pipeline:
    """With `valid`, it stops as soon as more trees do not help there any more."""
    encode = make_column_transformer(
        (OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), ["category"]),
        ("passthrough", NUMERIC),
    ).fit(train[FEATURES])
    # min_child_weight is the key setting for rare fraud. The default (0.001) allows leaves
    # backed by almost no evidence; their extreme scores made results depend on the seed.
    model = lgb.LGBMClassifier(
        min_child_weight=5.0,
        n_estimators=trees, learning_rate=0.05, num_leaves=31, min_child_samples=50,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, random_state=42, verbose=-1,
    )
    stop_early = {} if valid is None else {
        "eval_X": encode.transform(valid[FEATURES]), "eval_y": valid["is_fraud"],
        "eval_metric": "average_precision",
        "callbacks": [lgb.early_stopping(50, first_metric_only=True, verbose=False)],
    }
    model.fit(encode.transform(train[FEATURES]), train["is_fraud"], sample_weight=weights, **stop_early)
    return Pipeline([("encode", encode), ("model", model)])


FAULT_TAG = "made_for_fault"
# A version for which something else is normal than for the validation block brings it along in this file.
NORMAL_PURCHASES = "normal.parquet"
MODELS = {"logistic_regression": fit_logistic, "lightgbm": fit_lightgbm}


def mix_labels(labels: pd.Series, share: float, rng: np.random.Generator) -> np.ndarray:
    """Pick this share of the labels, and deal them out again among the same purchases."""
    mixed = labels.to_numpy().copy()
    chosen = np.flatnonzero(rng.random(len(mixed)) < share)
    mixed[chosen] = rng.permutation(mixed[chosen])
    return mixed


def miscalculate(purchases: pd.DataFrame, name: str, by: float) -> pd.DataFrame:
    """As if the training had its own code for this input, with a mistake that the live platform does not make."""
    wrong = (purchases[name] + by) % 24 if name == "hour" else purchases[name] * by
    return purchases.assign(**{name: wrong})


def _score(model: Pipeline, block: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(block[FEATURES])[:, 1]


def train(
    config: str | Path | dict, shuffle_labels: float = 0, seed: int = 0, for_a_fault: str | None = None,
    mistake: tuple[str, float] | None = None,
) -> dict:
    """`shuffle_labels` is the share of labels that get mixed up, and `mistake` an input that is computed
    wrongly. A model `for_a_fault` is marked, and never becomes the candidate."""
    if not isinstance(config, dict):
        config = load_config(config)
    folder = Path(config["processed_dir"])
    blocks = {b: pd.read_parquet(folder / f"{b}.parquet") for b in ("train", "valid", "test")}
    if mistake:
        # The test block too: whoever makes this mistake makes it everywhere, so the test shows nothing.
        blocks = {name: miscalculate(block, *mistake) for name, block in blocks.items()}
    if shuffle_labels:
        # Validation too: it decides when training stops, and would still teach the model a little.
        # The test block stays true, so its score in the registry shows how bad the model is.
        rng = np.random.default_rng(seed)
        for block in ("train", "valid"):
            mixed = mix_labels(blocks[block]["is_fraud"], shuffle_labels, rng)
            blocks[block] = blocks[block].assign(is_fraud=mixed)
    valid, test = blocks["valid"], blocks["test"]

    # Each config gets its own experiment and registry name, so a model trained on
    # fake data can never be mistaken for a real one.
    name = f"fraud-{config['name']}"
    mlflow.set_tracking_uri(config["tracking_uri"])
    if mlflow.get_experiment_by_name(name) is None:
        mlflow.create_experiment(name, Path(config["artifact_dir"]).resolve().as_uri())
    mlflow.set_experiment(name)
    if (shuffle_labels or mistake) and _champion(name) is None:
        raise RuntimeError("Train a normal model first. The very first one becomes the champion.")

    fitted = {}
    for model_name, fit in MODELS.items():
        with mlflow.start_run(run_name=model_name) as run:
            model = fit(blocks["train"], valid)
            valid_scores = _score(model, valid)
            threshold = pick_threshold(valid_scores, valid["ts"], config["alerts_per_day"])
            result = evaluate(
                valid["is_fraud"], valid_scores, valid_scores >= threshold, valid["ts"]
            )
            mlflow.log_params({
                "model": model_name, "alerts_per_day": config["alerts_per_day"],
                "shuffled_labels": shuffle_labels,
            })
            mlflow.log_metrics({f"valid_{k}": v for k, v in result.items()})
            fitted[model_name] = (model, threshold, result["pr_auc"], run.info.run_id)

    # Choose on validation only. The test block is opened once, for the winner.
    winner = max(fitted, key=lambda m: fitted[m][2])
    model, threshold, _, run_id = fitted[winner]
    test_scores = _score(model, test)
    test_result = evaluate(test["is_fraud"], test_scores, test_scores >= threshold, test["ts"])
    with mlflow.start_run(run_id=run_id), tempfile.TemporaryDirectory() as folder:
        mlflow.log_metrics({f"test_{k}": v for k, v in test_result.items()})
        if mistake:  # what such a model takes for normal
            valid[["ts", *FEATURES]].to_parquet(Path(folder) / NORMAL_PURCHASES)
            mlflow.log_artifact(Path(folder) / NORMAL_PURCHASES)
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=name,
            serialization_format="cloudpickle",
            metadata={"features": FEATURES, "threshold": threshold},
        )

    version = str(info.registered_model_version)
    if for_a_fault:
        mlflow.MlflowClient().set_model_version_tag(name, version, FAULT_TAG, for_a_fault)
    return {
        "valid_pr_auc": {m: f[2] for m, f in fitted.items()},
        "winner": winner,
        "threshold": threshold,
        "test": test_result,
        "registered": f"{name} v{info.registered_model_version}",
        "version": version,
        "alias": None if for_a_fault else _set_alias(name, version),
    }


def fault_version(
    config: dict, shuffle_labels: float = 0, seed: int = 0, mistake: tuple[str, float] | None = None
) -> str:
    """The version trained on this data with mixed-up labels or with a mistake. It is trained once and then
    used again, so repeated experiments get the very same model."""
    data = hashlib.sha256((Path(config["processed_dir"]) / "train.parquet").read_bytes()).hexdigest()
    name = f"{'/'.join(map(str, mistake)) if mistake else f'{shuffle_labels}/{seed}'}/{data[:12]}"
    for version, tag in _fault_tags(config).items():
        if tag == name:
            return version
    return train(config, shuffle_labels, seed, for_a_fault=name, mistake=mistake)["version"]


def fault_versions(config: dict) -> set[str]:
    """All versions that were made bad on purpose."""
    return set(_fault_tags(config))


def _fault_tags(config: dict) -> dict[str, str]:
    mlflow.set_tracking_uri(config["tracking_uri"])
    versions = mlflow.MlflowClient().search_model_versions(f"name='fraud-{config['name']}'")
    return {str(v.version): v.tags[FAULT_TAG] for v in versions if FAULT_TAG in v.tags}


def _set_alias(name: str, version: str) -> str:
    """The first model becomes champion. Later ones wait as candidate until a gate promotes them."""
    alias = "candidate" if _champion(name) else "champion"
    mlflow.MlflowClient().set_registered_model_alias(name, alias, version)
    return alias


def _champion(name: str) -> str | None:
    try:
        return mlflow.MlflowClient().get_model_version_by_alias(name, "champion").version
    except MlflowException:
        return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--shuffle-labels", type=float, nargs="?", const=1.0, default=0.0,
                        help="mix up this share of the labels, or all of them")
    args = parser.parse_args()
    print(json.dumps(train(args.config, args.shuffle_labels), indent=2))
