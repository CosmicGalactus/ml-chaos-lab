"""The release command: the platform first, then the registry follows."""

import os
import subprocess
import sys

import mlflow
import pytest
from conftest import as_version

from chaoslab.serving import release as command
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.releases import RefusedError
from chaoslab.serving.scorer import Scorer


@pytest.fixture
def registry(lab):
    return mlflow.MlflowClient(lab["tracking_uri"])


@pytest.fixture
def champion_file(tmp_path):
    return tmp_path / "champion.zip"


def aliases(registry):
    return {name: str(v) for name, v in registry.get_registered_model("fraud-unit").aliases.items()}


def event(i):
    from test_worker import event as make

    return make(i, ts=f"2030-01-01T12:{i:02}:00")


def test_a_bad_candidate_is_tried_and_replaced_by_one_command(
    worker, releases, lab, registry, champion_file, query
):
    command.canary(releases, lab, 0.5)
    command.update_registry(releases, lab, champion_file)
    assert releases.newest().canary == "3" and aliases(registry) == {"champion": "1", "candidate": "3"}
    worker.process([event(i) for i in range(20)])

    releases.rollback("3", "it flags the wrong purchases")
    command.update_registry(releases, lab, champion_file)
    worker.process([event(i) for i in range(20, 40)])
    assert dict(query("SELECT model_version, count(*) FROM predictions WHERE kafka_offset >= 20 GROUP BY 1")) == {"1": 20}
    assert aliases(registry) == {"champion": "1"}
    assert registry.get_model_version("fraud-unit", "3").tags["rolled_back"] == "it flags the wrong purchases"
    with pytest.raises(RefusedError):
        command.canary(releases, lab, 0.5, None)


def test_a_promotion_moves_the_alias_and_the_file_for_a_fresh_start(
    worker, releases, lab, registry, champion_file
):
    command.canary(releases, lab, 0.5, "2")
    worker.process([event(0)])
    releases.promote("2")
    command.update_registry(releases, lab, champion_file)
    assert aliases(registry)["champion"] == "2"
    assert Bundle.read(champion_file).version == "2"

    releases.rollback("2")
    command.update_registry(releases, lab, champion_file)
    assert aliases(registry)["champion"] == "1"
    assert Bundle.read(champion_file).version == "1"


@pytest.mark.parametrize("withdrawn_first", [False, True])
def test_a_fresh_platform_starts_with_the_last_good_version_that_does_not_know_the_future(
    worker, releases, bundle, lab, registry, champion_file, withdrawn_first
):
    """A version that was retrained on the stream runs when a normal one turns out to be bad. The alias and the
    file must not stay with the bad one."""
    retrained = as_version(bundle, "3", gate={"passed": True}, run_id=registry.get_model_version("fraud-unit", "3").run_id)

    def release(version):
        if version == "3":
            releases.canary(retrained, 0.5)
        else:
            command.canary(releases, lab, 0.5, version)
        worker.process([event(release.offset)])
        release.offset += 1
        releases.promote(version)
        command.update_registry(releases, lab, champion_file)

    release.offset = 0
    for version in ("2", "3") if withdrawn_first else ("3", "2"):
        release(version)
    assert aliases(registry)["champion"] == "2" and Bundle.read(champion_file).version == "2"
    releases.rollback("2", "it is bad")
    command.update_registry(releases, lab, champion_file)
    assert releases.newest().champion == "3"
    assert aliases(registry)["champion"] == "1" and Bundle.read(champion_file).version == "1"
    command.canary(releases, lab, 0.1, "2")  # being tried again does not make up for it
    command.update_registry(releases, lab, champion_file)
    assert aliases(registry)["champion"] == "1"


def test_this_computer_never_takes_a_model_from_the_platform(
    worker, database, releases, lab, champion_file
):
    """Opening a model can run code. So whoever changes one in the database must not get it into the
    file with which every fresh platform starts."""
    database._connection.execute("UPDATE models SET model = 'planted'")
    command.update_registry(releases, lab, champion_file)
    assert Scorer.open(Bundle.read(champion_file)).info["version"] == "1"


def test_the_registry_must_know_the_same_model_under_this_number(releases, bundle, lab, registry, champion_file):
    """Whoever erases MLflow and trains again gets another version 1. The file for fresh platforms must
    not quietly hold a model that never ran here."""
    releases.start(as_version(bundle, "1", run_id="from before"))
    before = aliases(registry)
    with pytest.raises(RefusedError, match="another version 1"):
        command.update_registry(releases, lab, champion_file)
    assert not champion_file.exists() and aliases(registry) == before


def test_the_exported_champion_is_made_again_if_it_belongs_to_other_data(worker, releases, lab, champion_file, bundle):
    """Otherwise the next fresh platform would refuse it, or worse, accept it."""
    bundle._replace(info={**bundle.info, "data": "other"}).write(champion_file)
    command.update_registry(releases, lab, champion_file)
    assert Bundle.read(champion_file).info["data"] == bundle.info["data"] != "other"


def test_a_rollback_does_not_wait_for_slow_imports():
    """Loading these takes from half a second to several, while the bad model goes on answering."""
    look = "import sys, chaoslab.serving.release; print({'pandas', 'mlflow', 'sklearn', 'redis'} & set(sys.modules))"
    says = subprocess.run([sys.executable, "-c", look], capture_output=True, text=True, check=True)
    assert says.stdout.strip() == "set()"


def test_a_command_that_was_stopped_halfway_is_finished_by_running_it_again(
    worker, releases, lab, registry, champion_file
):
    command.canary(releases, lab, 0.5)
    releases.rollback("3")  # killed here: the platform is safe, the registry knows nothing yet
    assert aliases(registry)["candidate"] == "3"
    assert releases.rollback("3").action == "rollback" and len(releases.history()) == 3
    command.update_registry(releases, lab, champion_file)
    assert "candidate" not in aliases(registry)


def test_training_again_during_a_trial_does_not_change_what_is_promoted(
    worker, releases, lab, registry, champion_file
):
    command.canary(releases, lab, 0.5, "2")
    registry.set_registered_model_alias("fraud-unit", "candidate", "3")
    worker.process([event(0)])
    assert releases.promote("2").champion == "2"
    command.update_registry(releases, lab, champion_file)
    assert aliases(registry) == {"champion": "2", "candidate": "3"}


def test_a_rolled_back_version_that_returns_by_name_loses_its_mark(
    worker, releases, lab, registry, champion_file
):
    command.canary(releases, lab, 0.5)
    releases.rollback("3")
    command.update_registry(releases, lab, champion_file)
    command.canary(releases, lab, 0.5, "3")
    command.update_registry(releases, lab, champion_file)
    assert "rolled_back" not in registry.get_model_version("fraud-unit", "3").tags


def test_a_registry_for_other_data_is_left_alone(worker, releases, lab, champion_file):
    with pytest.raises(RefusedError, match="fraud-unit"):
        command.update_registry(releases, {**lab, "name": "real"}, champion_file)
    assert not champion_file.exists()


def test_the_registry_follows_the_newest_release_even_if_two_commands_overlap(
    worker, releases, lab, registry, champion_file, monkeypatch
):
    command.canary(releases, lab, 0.5, "2")
    worker.process([event(0)])
    releases.promote("2")
    models, read = [], releases.model

    def rollback_meanwhile(version):
        if not models:
            releases.rollback("2")
        models.append(version)
        return read(version)

    monkeypatch.setattr(releases, "model", rollback_meanwhile)
    command.update_registry(releases, lab, champion_file)
    assert aliases(registry)["champion"] == "1" and Bundle.read(champion_file).version == "1"


def test_a_version_that_does_not_exist_is_refused(worker, releases, lab):
    with pytest.raises(RefusedError, match="99"):
        command.canary(releases, lab, 0.5, "99")


def test_a_rollback_needs_neither_a_config_nor_the_registry(worker, bundle, releases, database_url, tmp_path):
    """It must work from any folder, and while MLflow is broken."""
    releases.canary(as_version(bundle, "2"), 0.5)
    ran = subprocess.run(
        [sys.executable, "-m", "chaoslab.serving.release", "rollback", "2"],
        cwd=tmp_path, env={**os.environ, "DATABASE_URL": database_url}, capture_output=True, text=True, check=False,
    )
    assert releases.newest().canary is None
    assert ran.returncode == 1 and "champion is version 1" in ran.stdout and "Run the same" in ran.stderr


def test_it_says_whether_the_new_version_really_works(worker, bundle, releases, database_url):
    good = releases.canary(as_version(bundle, "2"), 0.5)
    assert "not proven" in command.watch(database_url, good, seconds=0)
    worker.process([event(0)])
    assert "It works" in command.watch(database_url, good, seconds=0)
    releases.rollback("2")
    broken = releases.canary(as_version(bundle, "4")._replace(model=b"broken"), 0.5)
    worker.process([event(1)])
    with pytest.raises(command.NotWorkingError, match="rollback 4"):
        command.watch(database_url, broken, seconds=0)


def test_a_trial_does_not_begin_if_someone_else_releases_meanwhile(releases, worker, lab, bundle, monkeypatch):
    opened = Scorer.open

    def slowly(found):
        releases.rollback("9", "someone else")
        return opened(found)

    monkeypatch.setattr(Scorer, "open", slowly)
    with pytest.raises(RefusedError, match="another release meanwhile"):
        command.canary(releases, lab, 0.5, "2")
