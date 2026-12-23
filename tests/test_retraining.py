"""The gate, and the way to it: labels, training, and the release. With a real registry and PostgreSQL."""

import time
from datetime import datetime, timedelta

import mlflow
import numpy as np
import pandas as pd
import pytest
from conftest import as_version

from chaoslab.features.card import FEATURES
from chaoslab.recovery.incidents import Incidents
from chaoslab.recovery.recover import Recovery
from chaoslab.recovery.rules import STEADY_INPUTS
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.database import Prediction
from chaoslab.serving.export import build
from chaoslab.serving.release import NotWorkingError, update_registry
from chaoslab.serving.schema import Label
from chaoslab.training import gate, retrain
from chaoslab.training.retrain import NEEDED, Retraining, old_purchases, split

ALARM = datetime(2030, 1, 10)
DAY = timedelta(days=1)


# ---- the gate --------------------------------------------------------------------------------------


class Reads:
    """A model that finds its scores in one of the columns."""

    def __init__(self, column, seconds=0.0):
        self.column, self.seconds = column, seconds

    def predict_proba(self, table):
        time.sleep(self.seconds)
        score = table[self.column].to_numpy(dtype=float)
        return np.column_stack([1 - score, score])


def compared(champion_misses, candidate_misses, burst=1, seconds=0.0):
    """60 frauds among 3,000 purchases. A model puts those that it misses below everything else. The first
    few frauds, a `burst`, are on the same card."""
    rng, fraud = np.random.default_rng(0), np.arange(3_000) < 60
    table = pd.DataFrame(0.0, index=range(3_000), columns=FEATURES)
    for column, missed in (("amount", champion_misses), ("age", candidate_misses)):
        table[column] = np.where(fraud & (np.arange(3_000) >= missed), 0.9, rng.random(3_000) * 0.5 + 0.1)
        table.loc[fraud & (np.arange(3_000) < missed), column] = 0.01
    table = table.assign(is_fraud=fraud.astype(int), card=[f"c{max(i, burst)}" for i in range(3_000)])
    return gate.judge(table, Reads("amount"), Reads("age", seconds))


def test_a_clearly_better_model_passes():
    verdict = compared(champion_misses=30, candidate_misses=5)
    assert verdict["passed"] and verdict["certainty"] == 1
    assert verdict["champion"] == pytest.approx(30 / 60, abs=0.02)
    assert verdict["candidate"] == pytest.approx(55 / 60, abs=0.02)
    assert (verdict["purchases"], verdict["frauds"]) == (3_000, 60)


def test_the_same_model_does_not_pass():
    verdict = compared(10, 10)
    assert not verdict["passed"] and "better by 0.000" in verdict["reason"]


def test_a_little_better_is_not_enough():
    verdict = compared(6, 5)
    assert 0 < verdict["candidate"] - verdict["champion"] < gate.MARGIN
    assert not verdict["passed"]


def test_an_advantage_that_hangs_on_a_single_card_does_not_count():
    """Fraud comes in bursts. One burst that only the new model finds looks like a big step."""
    many, one = compared(9, 0), compared(9, 0, burst=9)
    assert many["candidate"] - many["champion"] == one["candidate"] - one["champion"] > 0.1
    assert many["passed"] and not one["passed"] and "draws" in one["reason"]


def test_a_better_but_slow_model_does_not_pass():
    verdict = compared(30, 5, seconds=0.06)
    assert not verdict["passed"] and "ms" in verdict["reason"]


# ---- what it learns from ---------------------------------------------------------------------------


def test_it_is_judged_on_the_newest_frauds_and_learns_from_everything_before():
    fraud = np.zeros(2_000, dtype=int)
    fraud[::20] = 1
    table = pd.DataFrame({"ts": pd.date_range(ALARM, periods=2_000, freq="1min"), "is_fraud": fraud})
    learned, judged = split(table)
    assert judged["is_fraud"].sum() == retrain.JUDGE_FRAUDS and learned["is_fraud"].sum() == 50
    assert learned["ts"].max() < judged["ts"].min() and len(learned) + len(judged) == 2_000


def test_old_purchases_keep_their_weight_although_most_are_left_out(lab):
    old = old_purchases(lab)
    blocks = [pd.read_parquet(f"{lab['processed_dir']}/{name}.parquet") for name in ("train", "valid", "test")]
    everything = pd.concat(blocks)
    normal = old[old["is_fraud"] == 0]
    assert old["is_fraud"].sum() == everything["is_fraud"].sum()
    assert len(normal) < 0.15 * len(everything)
    assert normal["weight"].sum() == pytest.approx((everything["is_fraud"] == 0).sum(), rel=0.1)


# ---- from the incident to the release ---------------------------------------------------------------


@pytest.fixture
def platform(worker, database, database_url, releases, scorer, lab, run, monkeypatch):
    """The champion runs, and the inputs have moved. `sell` adds purchases that already have a label."""
    normal = pd.read_parquet(run["root"] / "processed" / "valid.parquet").query("is_fraud == 0")[FEATURES]

    class Platform:
        incidents, config = Incidents(database_url), lab
        sold = 0

        def retraining(self):
            return Retraining(database_url, lab)

        def alarm(self):
            database.save_round(ALARM, {"champion": releases.newest().champion, "canary": None})
            self.incidents.open("inputs_moved", "", self.incidents.newest_round())
            self.incidents.change(1, action="retrain", cause="data_drift")

        def incident(self):
            return self.incidents.all()[-1]

        def sell(self, frauds, new_kind=True, normal_ones=2_000, first=ALARM):
            """The champion has never seen the new kind of fraud, but finds all of the old kind."""
            rng = np.random.default_rng(self.sold)
            table = normal.sample(normal_ones, replace=True, random_state=self.sold).assign(is_fraud=0)
            stolen = normal.sample(frauds, replace=True, random_state=1).assign(is_fraud=1)
            if new_kind:
                stolen = stolen.assign(amount=rng.uniform(40, 41, frauds), category="kids_pets", hour=13)
            else:
                known = pd.read_parquet(run["root"] / "processed" / "valid.parquet").query("is_fraud == 1")
                stolen = known[FEATURES].sample(frauds, replace=True, random_state=1).assign(is_fraud=1)
            table = pd.concat([table, stolen]).sample(frac=1, random_state=2).reset_index(drop=True)
            scores = scorer.score(table[FEATURES].to_dict("records"))
            rows = table[FEATURES].astype(object).where(table[FEATURES].notna(), None).to_dict("records")
            predictions, labels = [], []
            for i, (row, (score, alert)) in enumerate(zip(rows, scores, strict=True)):
                name, at = f"p{self.sold + i}", first + timedelta(minutes=4 * (i + 1))
                predictions.append(Prediction(name, f"c{i % 200}", at, row, score, alert, "1", None, None,
                                              None, 1, 0, 1_000 + self.sold + i))
                labels.append(Label(txn_id=name, is_fraud=bool(table["is_fraud"][i]), ts=at + 7 * DAY))
            database.save(predictions, [])
            database.save_labels(labels)
            self.sold += len(table)

    def purchase_arrives(url, release):
        """Stands for the live stream: the worker scores a purchase with both versions."""
        from test_release_command import event

        worker.process([event(purchase_arrives.offset)])
        purchase_arrives.offset += 1

    purchase_arrives.offset = 0
    monkeypatch.setattr(retrain, "watch", purchase_arrives)
    return Platform()


def versions(lab):
    client = mlflow.MlflowClient(lab["tracking_uri"])
    return {v.version: v.tags for v in client.search_model_versions("name='fraud-unit'")}


def test_without_an_incident_nothing_happens(platform, releases):
    platform.sell(frauds=100)
    assert platform.retraining().advance() is None
    assert len(releases.history()) == 1


def test_it_waits_until_there_are_enough_labels(platform):
    platform.alarm()
    platform.sell(frauds=200, first=ALARM - 12 * DAY)  # before the alarm, so they do not count
    platform.sell(frauds=NEEDED - 1)
    assert platform.retraining().advance() == "waiting for labels"
    assert platform.incident().retraining == {
        "state": "waiting for labels", "frauds": NEEDED - 1, "needed": NEEDED
    }
    assert set(versions(platform.config)) == {1, 2, 3}


def test_there_is_only_something_to_do_once_the_labels_are_there(platform):
    """So whoever starts the steps one by one, like Prefect, knows when to begin."""
    retraining = platform.retraining()
    assert retraining.due() is None
    platform.alarm()
    platform.sell(frauds=50)
    assert retraining.due() is None and platform.incident().retraining["frauds"] == 50
    platform.sell(frauds=50, first=ALARM + 6 * DAY)
    incident = retraining.due()
    assert incident.id == 1
    incident = retraining.train(incident)
    assert incident.retraining["state"] == "waiting for its release" and retraining.due().id == 1
    assert retraining.release(incident).retraining["state"] == "released"
    assert retraining.due() is None


def test_a_better_model_takes_over(platform, releases, tmp_path):
    platform.alarm()
    platform.sell(frauds=100)
    assert platform.retraining().advance() == "released"
    assert [(r.action, r.version, r.reason) for r in releases.history()[1:]] == [
        ("canary", "4", "incident 1"), ("promote", "4", "incident 1")
    ]
    found = platform.incident()
    assert found.acted_at == ALARM and found.retraining["version"] == "4"
    assert found.retraining["candidate"] > found.retraining["champion"] + 0.5
    assert versions(platform.config)[4]["incident"] == "1"

    # Everything about it can be read from the registry again.
    again, runs = build(platform.config, "4"), releases.model("4")
    assert again.info == runs.info and again.reference == runs.reference
    assert runs.info["gate"]["passed"] and runs.info["test_pr_auc"] == found.retraining["candidate"]

    # It has learned from days that have not come yet when a platform starts anew.
    champion_file = tmp_path / "champion.zip"
    update_registry(releases, platform.config, champion_file)
    registered = mlflow.MlflowClient(platform.config["tracking_uri"]).get_registered_model("fraud-unit")
    assert str(registered.aliases["champion"]) == "1" and Bundle.read(champion_file).version == "1"


def test_what_is_normal_for_the_new_model_are_the_new_purchases(platform, releases, bundle):
    platform.alarm()
    platform.sell(frauds=100)
    platform.retraining().advance()
    old, new = bundle.reference["columns"], releases.model("4").reference["columns"]
    assert old.keys() == new.keys() and old["amount"] != new["amount"]


def test_a_model_that_is_no_better_is_only_written_down(platform, releases):
    platform.alarm()
    platform.sell(frauds=100, new_kind=False)
    assert platform.retraining().advance() == "refused"
    assert platform.incident().retraining["reason"]
    assert len(releases.history()) == 1 and set(versions(platform.config)) == {1, 2, 3}
    platform.retraining().advance()  # once is enough
    runs = mlflow.search_runs(search_all_experiments=True, filter_string="params.incident = '1'")
    assert len(runs) == 1 and runs["metrics.gate_passed"][0] == 0


def test_it_does_not_train_while_the_inputs_look_normal(platform):
    platform.alarm()
    platform.sell(frauds=100)
    platform.incidents.change(1, quiet_since=ALARM + DAY)
    assert platform.retraining().advance() == "waiting, because the inputs look normal"
    assert "version" not in platform.incident().retraining


@pytest.mark.parametrize("change", [{"quiet_since": ALARM}, {"closed_at": ALARM}, {"acted_at": ALARM}])
def test_nothing_is_released_if_the_drift_ends_during_the_training(platform, releases, monkeypatch, change):
    platform.alarm()
    platform.sell(frauds=100)
    judge = gate.judge

    def ends_meanwhile(*args):
        platform.incidents.change(1, **change)
        return judge(*args)

    monkeypatch.setattr(gate, "judge", ends_meanwhile)
    platform.retraining().advance()
    assert len(releases.history()) == 1


@pytest.mark.parametrize("dies_in", ["build", "watch", "promote", "change"])
def test_after_a_crash_it_goes_on_with_the_same_model(platform, releases, monkeypatch, dies_in):
    platform.alarm()
    platform.sell(frauds=100)
    first = platform.retraining()

    def dies(*args, **kwargs):
        if dies_in != "change" or "acted_at" in kwargs:
            raise OSError("crash")
        return Incidents.change(first.incidents, *args, **kwargs)

    with monkeypatch.context() as patch:
        if dies_in in ("build", "watch"):
            patch.setattr(retrain, dies_in, dies)
        else:
            patch.setattr(first.releases if dies_in == "promote" else first.incidents, dies_in, dies)
        with pytest.raises(OSError):
            first.advance()
    assert platform.retraining().advance() == "released"
    assert [r.action for r in releases.history()] == ["start", "canary", "promote"]
    assert set(versions(platform.config)) == {1, 2, 3, 4}


@pytest.mark.parametrize("dies_in", ["watch", "promote", "change"])
def test_it_also_finishes_when_the_drift_has_ended_since_the_crash(
    platform, database_url, database, releases, monkeypatch, dies_in
):
    """For the new model, the inputs look normal at once. That must not hide that nobody has checked it yet."""
    platform.alarm()
    platform.sell(frauds=100)
    first, happened = platform.retraining(), []

    def dies(*args, **kwargs):
        happened.append(1)
        if dies_in == "change" and "acted_at" not in kwargs:
            return Incidents.change(first.incidents, *args, **kwargs)
        raise OSError("crash")

    with monkeypatch.context() as patch:
        if dies_in == "watch":
            patch.setattr(retrain, "watch", dies)
        else:
            patch.setattr(first.releases if dies_in == "promote" else first.incidents, dies_in, dies)
        with pytest.raises(OSError):
            first.advance()
    normal = {f"drift_psi[{name}, 1d]": 0.01 for name in STEADY_INPUTS}
    database.save_round(ALARM + DAY, {"champion": releases.newest().champion, "canary": releases.newest().canary, **normal})
    Recovery(database_url).step()
    assert platform.incident().quiet_since
    assert platform.retraining().advance() == "released"
    assert platform.incident().acted_at and releases.newest().champion == "4"


def test_a_refusal_in_the_middle_of_the_release_does_not_hide_it_either(platform, releases, monkeypatch):
    """Nothing arrived during the trial. The version is on trial now, so the incident must stay open."""
    platform.alarm()
    platform.sell(frauds=100)
    with monkeypatch.context() as patch:
        patch.setattr(retrain, "watch", lambda *_: "No purchase arrived")
        assert platform.retraining().advance() == "releasing"
    assert "not scored a single purchase" in platform.incident().retraining["problem"]
    platform.incidents.change(1, quiet_since=ALARM)
    assert platform.retraining().advance() == "released"


def test_two_of_them_do_not_get_in_each_others_way(platform, releases, monkeypatch):
    """Someone has started this program and the Prefect flow."""
    platform.alarm()
    platform.sell(frauds=100)
    judge, said = gate.judge, []

    def another_one_starts(*args):
        said.append(platform.retraining().advance())
        return judge(*args)

    monkeypatch.setattr(gate, "judge", another_one_starts)
    assert platform.retraining().advance() == "released"
    assert said == ["training"] and set(versions(platform.config)) == {1, 2, 3, 4}
    assert platform.incident().retraining["version"] == releases.newest().champion == "4"


def test_the_gate_judges_again_if_there_is_another_champion_by_now(platform, releases, bundle):
    """A human has promoted another version while the new one was waiting. It has only won against the old one."""
    platform.alarm()
    platform.sell(frauds=100)
    releases.canary(as_version(bundle, "9"), 0.1)
    assert platform.retraining().advance() == "waiting for its release"
    assert platform.incident().retraining["against"] == "1"
    retrain.watch(None, None)
    releases.promote("9")
    assert platform.retraining().advance() == "judging again"
    assert releases.newest().champion == "9"
    assert platform.retraining().advance() == "released"
    assert platform.incident().retraining["against"] == "9" and platform.incident().retraining["version"] == "5"


def test_it_does_not_mind_if_the_incident_closes_at_that_moment(platform, monkeypatch, capsys, database_url):
    platform.alarm()
    monkeypatch.setattr(retrain.settings, "DATABASE_URL", database_url)
    monkeypatch.setattr(retrain, "load_config", lambda _: platform.config)
    monkeypatch.setattr("sys.argv", ["retrain"])
    advance = Retraining.advance

    def closes(self, *args):
        state = advance(self, *args)
        platform.incidents.change(1, closed_at=ALARM)
        return state

    monkeypatch.setattr(Retraining, "advance", closes)
    retrain.main()
    assert "No incident" in capsys.readouterr().out


def test_it_names_the_incident_that_it_works_for(platform, database, monkeypatch, capsys, database_url):
    platform.alarm()
    platform.incidents.open("purchases_broken", "", platform.incidents.newest_round())
    monkeypatch.setattr(retrain.settings, "DATABASE_URL", database_url)
    monkeypatch.setattr(retrain, "load_config", lambda _: platform.config)
    monkeypatch.setattr("sys.argv", ["retrain"])
    retrain.main()
    assert "incident 1: waiting for labels" in capsys.readouterr().out


def test_it_waits_for_its_turn_when_another_version_is_on_trial(platform, releases, bundle):
    platform.alarm()
    platform.sell(frauds=100)
    releases.canary(as_version(bundle, "9"), 0.1)
    assert platform.retraining().advance() == "waiting for its release"
    assert "Version 9 is on trial" in platform.incident().retraining["problem"]
    releases.rollback("9")
    assert platform.retraining().advance() == "released"
    assert "problem" not in platform.incident().retraining


def test_a_model_that_cannot_score_live_is_taken_back(platform, releases, monkeypatch):
    def fails(url, release):
        raise NotWorkingError("Version 4 is on trial but failed to score 3 purchases")

    monkeypatch.setattr(retrain, "watch", fails)
    platform.alarm()
    platform.sell(frauds=100)
    assert platform.retraining().advance() == "refused"
    assert releases.newest().action == "rollback" and releases.newest().champion == "1"


def test_a_model_that_a_human_has_taken_back_does_not_return(platform, releases, monkeypatch):
    platform.alarm()
    platform.sell(frauds=100)
    with monkeypatch.context() as patch:
        patch.setattr(retrain, "build", lambda *_: (_ for _ in ()).throw(OSError("crash")))
        with pytest.raises(OSError):
            platform.retraining().advance()
    releases.rollback("4", "I do not trust it")
    assert platform.retraining().advance() == "refused"
    assert releases.newest().champion == "1"


def test_with_the_wrong_config_it_stops(platform, lab):
    platform.alarm()
    platform.sell(frauds=100)
    lab["name"] = "other"
    with pytest.raises(retrain.WrongConfigError):
        platform.retraining().advance()


def test_recovery_and_retraining_work_together(platform, database, database_url, releases):
    """From the alarm to the end of the incident, with both programs. Only the monitor is made up."""
    recovery, now = Recovery(database_url), ALARM
    moved = {f"drift_psi[{name}, 1d]": 0.3 for name in ("amount", "category", "distance_from_home_km", "amount_vs_card_avg")}
    normal = dict.fromkeys(moved, 0.01)

    def look(hours, numbers):
        nonlocal now
        now += timedelta(hours=hours)
        version = releases.newest().champion
        shares = {f"alert_share[{version}]": 0.01, f"expected_alert_share[{version}]": 0.01}
        database.save_round(now, {"champion": version, "canary": None, **shares, **numbers})
        recovery.step()

    look(0, moved)
    platform.sell(frauds=100)
    look(24, moved)
    assert platform.retraining().advance() == "released"
    for _ in range(13):
        look(2, normal)
    found = platform.incident()
    assert (found.action, found.outcome) == ("retrain", "repaired") and found.closed_at
    assert found.eased_at - found.acted_at == DAY


def test_the_purchases_that_judge_the_model_did_not_teach_it(platform, monkeypatch):
    fit, judge, seen = retrain.fit, gate.judge, {}
    monkeypatch.setattr(retrain, "fit", lambda old, new: seen.update(learned=new["ts"]) or fit(old, new))
    monkeypatch.setattr(gate, "judge", lambda judged, *models: seen.update(judged=judged["ts"]) or judge(judged, *models))
    platform.alarm()
    platform.sell(frauds=100)
    platform.retraining().advance()
    assert seen["learned"].max() < seen["judged"].min()


def test_a_retrained_model_keeps_to_the_budget_for_false_alerts(platform, lab):
    platform.alarm()
    platform.sell(frauds=100)
    platform.retraining().advance()
    [run] = [run for run in mlflow.search_runs(experiment_names=["fraud-unit"], output_format="list")
             if "learned_until" in run.data.params]
    result = run.data.metrics
    false_alerts = result["test_alerts_per_day"] * (1 - result["test_precision"])
    assert 0 < false_alerts <= lab["alerts_per_day"] / 2 + 0.01


def test_recovery_goes_on_if_a_human_has_started_the_trial(platform, releases, database_url, database, monkeypatch):
    platform.alarm()
    platform.sell(frauds=100)
    incident = platform.retraining().train(platform.retraining().due())
    releases.canary(build(platform.config, "4"), 0.1, by_name=True)
    monkeypatch.setattr(retrain, "watch", lambda *_: None)  # not a single purchase was scored
    platform.retraining().release(incident)
    assert platform.incident().retraining["state"] == "releasing"
    database.save_round(ALARM + DAY, {"champion": "1", "canary": "4"})
    assert Recovery(database_url).step()
