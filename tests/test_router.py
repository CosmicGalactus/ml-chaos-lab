"""Who answers which purchase, and what happens if a new version does not work."""

import io
import os
import subprocess
import sys

import joblib
import numpy as np
import pytest
from conftest import as_version

from chaoslab.serving.releases import Release
from chaoslab.serving.router import Router, goes_to_canary
from chaoslab.serving.scorer import BrokenModelError, Scorer


def release(champion="1", canary=None, share=0.0):
    return Release(1, "canary", champion, champion, canary, share, "", None)


@pytest.fixture
def purchases(offline):
    rows = offline.head(300).to_dict("records")
    return list(zip(offline.index[:300], rows))


class Odd:
    """A model that works until it meets one unusual purchase."""

    def __init__(self, model, bad):
        self.steps, self._model, self._bad = model, model, bad

    def __getitem__(self, _):
        return self._model[-1]

    def predict_proba(self, table):
        scores = self._model.predict_proba(table)
        if (table["category"] == "odd").any():
            if self._bad == "raises":
                raise ValueError("never seen this category")
            scores[:, 1] = self._bad
        return scores


class Short(Odd):
    """A model that forgets some purchases when there are many."""

    def __init__(self, model):
        super().__init__(model, None)

    def predict_proba(self, table):
        return self._model.predict_proba(table)[:20]


def with_model(bundle, model):
    file = io.BytesIO()
    joblib.dump(model, file)
    return bundle._replace(model=file.getvalue())


# ---- the split ---------------------------------------------------------------------------------


def test_the_share_is_kept_and_a_larger_one_only_adds_purchases():
    ids = [f"purchase {i}" for i in range(20_000)]
    small, large = ({i for i in ids if goes_to_canary(i, share)} for share in (0.1, 0.5))
    assert len(small) == pytest.approx(2_000, rel=0.1) and len(large) == pytest.approx(10_000, rel=0.05)
    assert small < large
    assert not any(goes_to_canary(i, 0) for i in ids)


def test_every_process_splits_the_same_way():
    """Python's own hash() differs in each process, so a restart would send purchases elsewhere."""
    code = "from chaoslab.serving.router import goes_to_canary as g; print([g(str(i), 0.3) for i in range(50)])"
    outputs = {
        subprocess.run([sys.executable, "-c", code], env={**os.environ, "PYTHONHASHSEED": seed},
                       capture_output=True, text=True, check=True).stdout
        for seed in ("1", "2")
    }
    assert len(outputs) == 1


# ---- answers -----------------------------------------------------------------------------------


def test_without_a_trial_the_champion_answers_alone(bundle, scorer, purchases):
    answers = Router().answer(release(), {"1": bundle}.get, purchases)
    assert [(a.score, a.alert) for a in answers] == scorer.score([seen for _, seen in purchases])
    assert {(a.model_version, a.shadow_version, a.shadow_score) for a in answers} == {("1", None, None)}


def test_on_trial_both_score_everything_and_the_split_decides_whose_answer_counts(bundle, scorer, purchases):
    strict = as_version(bundle, "2", threshold=0.0)  # the same scores, but it flags everything
    answers = Router().answer(release(canary="2", share=0.3), {"1": bundle, "2": strict}.get, purchases)
    expected = scorer.score([seen for _, seen in purchases])
    for (txn_id, _), (score, alert), answer in zip(purchases, expected, answers):
        assert answer.score == answer.shadow_score == score
        if goes_to_canary(txn_id, 0.3):
            assert answer[1:3] == (True, "2") and answer[3::2] == ("1", alert)
        else:
            assert answer[1:3] == (alert, "1") and answer[3::2] == ("2", True)
    assert {a.model_version for a in answers} == {"1", "2"}


@pytest.mark.parametrize("damage", [
    lambda b: b._replace(model=b.model[:1000]),
    lambda b: b._replace(model=b""),
    lambda b: b._replace(info={**b.info, "examples": {**b.info["examples"], "scores": [0.5] * 20}}),
    lambda b: with_model(b, "not a model"),
], ids=["cut off", "empty", "other scores than when exported", "not a model"])
def test_a_new_version_that_cannot_be_opened_never_stops_the_champion(bundle, purchases, damage):
    broken = damage(as_version(bundle, "2"))
    with pytest.raises(Exception):  # noqa: B017 - it may fail in any way
        Scorer.open(broken)
    answers = Router().answer(release(canary="2", share=0.5), {"1": bundle, "2": broken}.get, purchases)
    assert {(a.model_version, a.shadow_version, a.shadow_score) for a in answers} == {("1", "2", None)}


@pytest.mark.parametrize("bad", ["raises", np.nan, 2.0])
def test_a_new_version_may_fail_on_one_purchase_and_go_on_later(bundle, scorer, purchases, bad):
    odd, router = with_model(as_version(bundle, "2"), Odd(scorer.model, bad)), Router()
    trial, load = release(canary="2", share=0.5), {"1": bundle, "2": odd}.get
    strange = [("strange", {**purchases[0][1], "category": "odd"})]
    assert [a.shadow_score for a in router.answer(trial, load, strange)] == [None]
    assert all(a.shadow_score is not None for a in router.answer(trial, load, purchases))


def test_a_version_that_answers_too_few_purchases_counts_as_failed(bundle, scorer, purchases):
    """Pairing up what is there would lose the rest without a word."""
    short = with_model(as_version(bundle, "2"), Short(scorer.model))
    answers = Router().answer(release(canary="2", share=0.5), {"1": bundle, "2": short}.get, purchases)
    assert len(answers) == len(purchases) and {a.shadow_score for a in answers} == {None}


def test_a_broken_champion_is_not_hidden(bundle, purchases):
    with pytest.raises(BrokenModelError):
        Router().answer(release(), {"1": bundle._replace(info={**bundle.info, "examples": {
            **bundle.info["examples"], "scores": [0.5] * 20}})}.get, purchases)


def test_models_are_loaded_once_per_release(bundle, purchases):
    router, loaded = Router(), []

    def load(version):
        loaded.append(version)
        return as_version(bundle, version)

    for now in (release("1"), release("1"), release("1", "2", 0.1), release("2"), release("1")):
        router.answer(now, load, purchases[:5])
    assert loaded == ["1", "2", "1"]


def test_the_exported_file_holds_everything_and_is_never_half_written(bundle, tmp_path, monkeypatch):
    path = tmp_path / "serving" / "champion.zip"
    bundle.write(path)
    bundle._replace(info={**bundle.info, "version": "9"}).write(path)
    assert type(bundle).read(path).version == "9"
    assert [file.name for file in path.parent.iterdir()] == ["champion.zip"]

    monkeypatch.setattr("chaoslab.serving.bundle.os.replace", lambda *_: (_ for _ in ()).throw(OSError("crash")))
    with pytest.raises(OSError):
        bundle.write(path)
    assert type(bundle).read(path).version == "9"  # the old one is still whole
