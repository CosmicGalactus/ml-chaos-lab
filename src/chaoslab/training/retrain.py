"""Train a new model on the newest purchases, after drift has made the old one worse.

    python -m chaoslab.training.retrain --watch         do whatever is due, until stopped
    python -m chaoslab.training.retrain                 do it once

It only acts for an open incident that asks for it, see chaoslab.recovery. Labels take a week, so it has to
wait for them. Then it trains, puts the new model through the gate, and releases it. How far it is stands in
the incident, so it can be stopped at any moment and goes on later.

It runs on this computer and not in the platform, because it needs MLflow and all the old purchases.
"""

import argparse
import sys
import tempfile
import time
from collections.abc import Callable
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import psycopg

from chaoslab import settings
from chaoslab.config import load_config
from chaoslab.features.card import FEATURES
from chaoslab.recovery.incidents import Incident, Incidents
from chaoslab.serving.database import Database
from chaoslab.serving.export import build
from chaoslab.serving.release import NotWorkingError, watch
from chaoslab.serving.releases import MAX_SHARE, RefusedError, Releases
from chaoslab.serving.scorer import Scorer
from chaoslab.training import gate
from chaoslab.training.metrics import evaluate, threshold_for
from chaoslab.training.train import NORMAL_PURCHASES, fit_lightgbm

LEARN_FRAUDS, JUDGE_FRAUDS = 30, 50
NEEDED = LEARN_FRAUDS + JUDGE_FRAUDS
# Of the old purchases, all frauds and a tenth of the others are enough. New ones are few, so each counts
# thirty times. Measured offline: more trees, other weights or more days of labels changed little.
OLD_SHARE, NEW_WEIGHT, TREES = 0.1, 30, 150
LOOK_EVERY = 5


class WrongConfigError(RuntimeError):
    """The platform runs on other data."""


class Retraining:
    def __init__(self, url: str, config: dict) -> None:
        self.incidents, self.releases = Incidents(url), Releases(url)
        self._database, self._url, self._config = Database(url, limit="60s"), url, config

    def asking(self) -> Incident | None:
        """The open incident that asks for a new model, first of all one that has no answer yet."""
        asks = [incident for incident in self.incidents.all(only_open=True) if incident.action == "retrain"]
        return next(iter([i for i in asks if self._is_unanswered(i)] or asks), None)

    def due(self) -> Incident | None:
        """The incident for which something can be done now. If it has to wait, it says for what."""
        incident = self.asking()
        if incident is None or not self._is_unanswered(incident):
            return None
        self._check_config()
        # Once a new version runs, the inputs look normal, because it brings its own picture of normal. That
        # must not keep its release from being finished.
        if incident.quiet_since and incident.retraining.get("state") != "releasing":
            self._note(incident, "waiting, because the inputs look normal", keep=True)
            return None
        if "version" not in incident.retraining:
            frauds = self._database.labelled_frauds(incident.opened_at)
            if frauds < NEEDED:
                self._note(incident, "waiting for labels", frauds=frauds, needed=NEEDED)
                return None
        return incident

    def train(self, incident: Incident) -> Incident:
        """Train a model, and let the gate judge it. If it passes, it gets a version in MLflow."""
        incident = self._note(incident, "training")
        known = self._database.labelled_purchases()
        old, new = known[known["ts"] <= incident.opened_at], known[known["ts"] > incident.opened_at]
        learned, judged = split(new)
        model = fit(pd.concat([old_purchases(self._config), old.assign(weight=1.0)]), learned)
        against = self.releases.newest().champion
        champion = Scorer.open(self.releases.model(against)).model
        verdict = {"against": against, **gate.judge(judged, champion, model)}
        version = record(self._config, incident, model, judged, verdict)
        if version is None:
            return self._note(incident, "refused", **verdict)
        return self._note(incident, "waiting for its release", version=version, **verdict)

    def release(self, incident: Incident) -> Incident:
        """On trial for a moment, to prove that it can score. The gate has already shown that it is better."""
        version = incident.retraining["version"]
        facts = {name: value for name, value in incident.retraining.items() if name not in ("state", "problem")}
        before = self.releases.newest()
        if version in self.releases.withdrawn():
            return self._note(incident, "refused", **{**facts, "reason": "someone has taken it back"})
        if before.champion not in (version, incident.retraining["against"]):
            # It has only won against a champion that does not run any more. Without a version, it is trained
            # and judged anew.
            return self._note(incident, "judging again")
        facts.setdefault("since", self.incidents.clock().isoformat())  # someone may have started the trial by hand
        try:
            if version not in (before.champion, before.canary):
                bundle = build(self._config, version)
                Scorer.open(bundle)
                facts["since"] = self.incidents.clock().isoformat()
                if not self.incidents.claim(incident.id, {"state": "releasing", **facts}):
                    return self._note(incident, "waiting for its release", **facts)  # the drift has just ended
                self.releases.canary(bundle, MAX_SHARE, after=before.id, reason=incident.name)
            if version != before.champion:
                watch(self._url, self.releases.newest())
                self.releases.promote(version, incident.name)
        except RefusedError as error:
            now = self.releases.newest()
            state = "releasing" if version in (now.champion, now.canary) else "waiting for its release"
            return self._note(incident, state, **facts, problem=str(error))
        except NotWorkingError as error:
            self.releases.rollback(version, incident.name)
            return self._note(incident, "refused", **{**facts, "reason": str(error)})
        return self.incidents.change(
            incident.id, acted_at=self.incidents.clock(), retraining={"state": "released", **facts}
        )

    def run(self, incident: Incident) -> None:
        if "version" not in incident.retraining:
            incident = self.train(incident)
        if "version" in incident.retraining:
            self.release(incident)

    def advance(self, run: Callable[[Incident], object] | None = None) -> str | None:
        """Do what is due. Returns how far it is, or None if no incident asks for a new model."""
        with self.incidents.only_one() as alone:  # someone may have started this twice, or Prefect as well
            incident = self.due() if alone else None
            if incident:
                (run or self.run)(incident)
        incident = self.asking()
        return incident and incident.retraining.get("state")

    def incident(self, number: int) -> Incident:
        return next(incident for incident in self.incidents.all() if incident.id == number)

    def _is_unanswered(self, incident: Incident) -> bool:
        return not incident.acted_at and incident.retraining.get("state") != "refused"

    def _note(self, incident: Incident, state: str, keep: bool = False, **facts) -> Incident:
        """With `keep`, only the state changes."""
        known = incident.retraining if keep else {}
        return self.incidents.change(incident.id, retraining={**known, "state": state, **facts})

    def _check_config(self) -> None:
        runs = self.releases.info(self.releases.newest().champion)["model"]
        if runs != f"fraud-{self._config['name']}":
            raise WrongConfigError(f"The platform runs {runs}, but the config is for fraud-{self._config['name']}")


def split(purchases: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The newest frauds judge the new model, and it learns from everything before them."""
    later_frauds = purchases["is_fraud"][::-1].cumsum()[::-1]
    judged = later_frauds <= JUDGE_FRAUDS
    return purchases[~judged], purchases[judged]


def old_purchases(config: dict) -> pd.DataFrame:
    """From before the stream. The few normal ones that are kept stand for all of them."""
    columns, rng = ["is_fraud", *FEATURES], np.random.default_rng(0)
    blocks = [pd.read_parquet(Path(config["processed_dir"]) / f"{name}.parquet", columns=columns)
              for name in ("train", "valid", "test")]
    old = pd.concat(blocks)
    fraud = old["is_fraud"] == 1
    kept = fraud | (rng.random(len(old)) < OLD_SHARE)
    return old[kept].assign(weight=np.where(fraud[kept], 1.0, 1 / OLD_SHARE))


def fit(old: pd.DataFrame, new: pd.DataFrame):
    purchases = pd.concat([old, new.assign(weight=float(NEW_WEIGHT))])
    return fit_lightgbm(purchases, trees=TREES, weights=purchases["weight"])


def record(config: dict, incident: Incident, model, judged: pd.DataFrame, verdict: dict) -> str | None:
    """Write everything down in MLflow. Only a model that passed the gate gets a version."""
    fraud, scores = judged["is_fraud"], model.predict_proba(judged[FEATURES])[:, 1]
    # Only false alerts have a budget here. In a wave of frauds, the right ones would use it up, and the
    # threshold would end up far too high for the time after it.
    days = (judged["ts"].max() - judged["ts"].min()) / pd.Timedelta("1D")
    threshold = threshold_for(scores[fraud == 0], int(days * config["alerts_per_day"] / 2))
    result = evaluate(fraud, scores, scores >= threshold, judged["ts"])
    result["alerts_per_day"] = float((scores >= threshold).sum() / days)  # so few days are no whole calendar days

    name = f"fraud-{config['name']}"
    mlflow.set_tracking_uri(config["tracking_uri"])
    mlflow.set_experiment(name)
    with mlflow.start_run(run_name=f"retrained_for_incident_{incident.id}"), tempfile.TemporaryDirectory() as folder:
        mlflow.log_params({"model": "lightgbm", "incident": incident.id, "learned_until": judged["ts"].min()})
        mlflow.log_metrics({f"test_{key}": value for key, value in result.items()})
        mlflow.log_metrics({f"gate_{key}": float(value) for key, value in verdict.items() if key != "reason"})
        judged[["ts", *FEATURES]].to_parquet(Path(folder) / NORMAL_PURCHASES)
        mlflow.log_artifact(Path(folder) / NORMAL_PURCHASES)
        info = mlflow.sklearn.log_model(
            model, name="model", registered_model_name=name if verdict["passed"] else None,
            serialization_format="cloudpickle",
            metadata={"features": FEATURES, "threshold": threshold, "gate": verdict},
        )
    if not verdict["passed"]:
        return None
    version = str(info.registered_model_version)
    mlflow.MlflowClient().set_model_version_tag(name, version, "incident", incident.id)
    return version


def main(run: Callable[[int, str], object] | None = None) -> None:
    """`run` does both steps for an incident and a config file, if not this program itself."""
    parser = argparse.ArgumentParser(description="Train a new model for an incident that asks for one.")
    parser.add_argument("--config", default="configs/real.yaml")
    parser.add_argument("--watch", action="store_true", help="go on until stopped")
    args = parser.parse_args()
    retraining, said, config = None, "", load_config(args.config)
    while True:
        try:
            retraining = retraining or Retraining(settings.DATABASE_URL, config)
            state = retraining.advance(run and (lambda incident: run(incident.id, args.config)))
            asks = retraining.asking()  # it may have been closed just now
            says = f"{asks.name}: {state}" if asks else "No incident asks for a new model."
        except WrongConfigError as error:
            sys.exit(str(error))
        except psycopg.Error as error:
            retraining, says = None, f"PostgreSQL is not reachable, or the platform has not started yet: {error}"
        if says != said:
            print(says, flush=True)
            said = says
        if not args.watch:
            return
        time.sleep(LOOK_EVERY)


if __name__ == "__main__":
    main()
