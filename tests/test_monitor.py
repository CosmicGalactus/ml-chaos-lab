"""The monitor with real PostgreSQL and Kafka."""

import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from confluent_kafka import OFFSET_INVALID, Consumer, Producer, TopicPartition
from prometheus_client import REGISTRY, CollectorRegistry, start_http_server
from sklearn.metrics import average_precision_score
from test_results import incident

from chaoslab.features.card import FEATURES
from chaoslab.monitoring.clock import SimulatedClock
from chaoslab.monitoring.drift import make_reference
from chaoslab.monitoring.monitor import (
    DRIFT_INPUTS,
    LabelCollector,
    Results,
    as_numbers,
    measure,
    quality,
    scored_by,
)
from chaoslab.monitoring.monitor import step as monitor_step
from chaoslab.recovery.recover import Overview
from chaoslab.recovery.rules import GAP
from chaoslab.replay.transactions import replay
from chaoslab.serving.bundle import Bundle
from chaoslab.serving.database import Database, Prediction, Rejection
from chaoslab.serving.schema import Label
from chaoslab.serving.worker import step
from chaoslab.stream import StalePositionError, open_consumer, replay_headers
from chaoslab.training.metrics import evaluate

KAFKA = "127.0.0.1:19092"
DASHBOARD = Path(__file__).parents[1] / "deploy/grafana/dashboards/chaoslab.json"
NOW = datetime(2020, 11, 1)
DAY, WEEK = timedelta(days=1), timedelta(days=7)


# ---- made-up purchases -------------------------------------------------------------------------


def inputs(rng, times, amount_factor=1.0):
    """Normal purchases. What people buy depends on the time of day."""
    hours = np.array([t.hour + t.minute / 60 for t in times])
    table = pd.DataFrame({name: rng.normal(size=len(times)) for name in FEATURES})
    table["amount"] = rng.lognormal(3, 1, len(times)) * amount_factor
    table["hour"] = hours // 1
    table["category"] = np.where(rng.random(len(times)) < hours / 24, "food", "fuel")
    return table


def evenly(count, first, last):
    return [first + (last - first) * (i + 1) / count for i in range(count)]


def fill(database, count, first, last, *, fraud=0.1, good=True, version="1", labelled=True,
         scored=True, amount_factor=1.0, start=0):
    """Store purchases spread evenly over a time span. A good model scores every fraud higher."""
    rng, times = np.random.default_rng(start), evenly(count, first, last)
    is_fraud = rng.random(count) < fraud
    scores = rng.random(count) * 0.6 + np.where(is_fraud == good, 0.4, 0)
    rows = inputs(rng, times, amount_factor).to_dict("records")
    ids = [f"{version}-{start + i}" for i in range(count)]
    if scored:
        database.save([
            Prediction(ids[i], "card", times[i], rows[i], float(scores[i]), bool(scores[i] > 0.5),
                       version, None, None, None, 1, 0, start + i)
            for i in range(count)
        ], [])
    if labelled:
        labels = [Label(txn_id=ids[i], is_fraud=bool(is_fraud[i]), ts=times[i] + WEEK) for i in range(count)]
        database.save_labels(labels)
    return is_fraud, scores


def fill_trial(database, count, first, last, release, *, agree=True, failed=0, start=50_000, labelled=True):
    """Both versions score every purchase, and the canary (version 2) answers every fourth one."""
    rng, times = np.random.default_rng(start), evenly(count, first, last)
    is_fraud = rng.random(count) < 0.1
    old = rng.random(count) * 0.6 + np.where(is_fraud, 0.4, 0)
    new = old if agree else rng.random(count)
    rows, stored = inputs(rng, times).to_dict("records"), []
    for i in range(count):
        champion, canary = ((float(s[i]), bool(s[i] > 0.5), v) for s, v in ((old, "1"), (new, "2")))
        if i < failed:
            answer = (*champion, "2", None, None)
        else:
            counts, other = (canary, champion) if i % 4 == 0 else (champion, canary)
            answer = (*counts, other[2], other[0], other[1])
        stored.append(Prediction(f"t-{start + i}", "card", times[i], rows[i], *answer, release.id, 0, start + i))
    database.save(stored, [])
    if labelled:
        database.save_labels([
            Label(txn_id=f"t-{start + i}", is_fraud=bool(is_fraud[i]), ts=times[i] + WEEK) for i in range(count)
        ])
    return is_fraud, old, new


@pytest.fixture(scope="module")
def model():
    """Facts about version 1, and the normal data it was validated on."""
    rng, times = np.random.default_rng(99), evenly(20_000, NOW - 20 * DAY, NOW)
    normal = inputs(rng, times).assign(score=rng.random(20_000))
    info = {
        "model": "fraud-unit", "version": "1", "run_id": "a",
        "test_pr_auc": 0.9, "test_recall": 0.8, "alert_share": 0.01,
    }
    return Bundle(info, make_reference(normal, pd.Series(times)), b"")


@pytest.fixture
def started(database, releases, model):
    """Version 1 is the champion."""
    return releases.start(model)


@pytest.fixture
def trial(started, releases, model):
    """Version 2 is on trial."""
    return releases.canary(model._replace(info={**model.info, "version": "2", "run_id": "b"}), 0.25)


@pytest.fixture
def published(database, started):
    """What Prometheus would read after one round of measuring."""

    def _published(name, now=NOW, silent=0, **labels):
        results, registry = Results(), CollectorRegistry()
        registry.register(results)
        results.update(measure(database, now, silent))
        return registry.get_sample_value(f"chaoslab_{name}", labels)

    return _published


def drift_of(published, feature, days=1, version="", now=NOW):
    return published("drift_psi", now, feature=feature, window=f"{days}d", model_version=version)


# ---- live accuracy -----------------------------------------------------------------------------


def test_live_pr_auc_covers_exactly_the_last_seven_days_of_labels(database, published):
    fill(database, 700, NOW - 3 * WEEK, NOW - 2 * WEEK, good=False, start=10_000)  # too old
    is_fraud, scores = fill(database, 700, NOW - 2 * WEEK, NOW - WEEK)
    fill(database, 700, NOW - WEEK, NOW, good=False, start=20_000)  # not known yet
    assert published("live_pr_auc", model_version="1") == pytest.approx(
        average_precision_score(is_fraud, scores)
    )
    assert published("label_window_purchases", model_version="1") == 700


def test_too_few_frauds_give_no_number_instead_of_a_random_one(database, published):
    fill(database, 700, NOW - 2 * WEEK, NOW - WEEK, fraud=0.01)
    assert published("live_pr_auc", model_version="1") is None
    assert published("frauds_caught_share") is None
    assert 0 < published("label_window_frauds", model_version="1") < 20


def test_live_accuracy_is_the_champions_on_everything_it_scored(database, published, trial):
    """Also where the version on trial answered, because the champion scored those as well."""
    is_fraud, old, _ = fill_trial(database, 700, NOW - 2 * WEEK, NOW - WEEK, trial, agree=False)
    assert published("live_pr_auc", model_version="1") == pytest.approx(average_precision_score(is_fraud, old))
    assert published("live_pr_auc", model_version="2") is None
    assert published("live_recall", model_version="1") == pytest.approx((old[is_fraud] > 0.5).mean())


def test_a_version_with_too_little_data_is_still_counted(database, published):
    """Otherwise a small, broken release would be invisible next to the healthy one."""
    fill(database, 600, NOW - 2 * WEEK, NOW - WEEK, version="1")
    fill(database, 50, NOW - 2 * WEEK, NOW - WEEK, version="2", good=False, start=10_000)
    assert published("live_pr_auc", model_version="2") is None
    assert published("label_window_purchases", model_version="2") == 50
    assert 0 < published("label_window_frauds", model_version="2") < 20


def test_frauds_that_were_never_scored_count_as_missed(database, published):
    is_fraud, scores = fill(database, 600, NOW - 2 * WEEK, NOW - WEEK)
    lost, _ = fill(database, 300, NOW - 2 * WEEK, NOW - WEEK, scored=False, start=10_000)
    caught = (is_fraud & (scores > 0.5)).sum()
    assert published("label_window_purchases", model_version="none") == 300
    assert published("label_window_frauds", model_version="none") == lost.sum()
    assert published("live_recall", model_version="1") == pytest.approx(caught / is_fraud.sum())
    assert published("frauds_caught_share") == pytest.approx(caught / (is_fraud.sum() + lost.sum()))


def test_labels_without_any_prediction_are_reported_and_do_not_crash(database, published):
    """For example when the worker never got going."""
    fill(database, 500, NOW - 2 * WEEK, NOW - WEEK, scored=False)
    assert published("label_window_purchases", model_version="none") == 500
    assert published("frauds_caught_share") == 0
    assert published("live_pr_auc", model_version="1") is None


def test_when_labels_stop_arriving_they_are_missed_and_the_accuracy_disappears(database, published):
    fill(database, 700, NOW - 2 * WEEK, NOW - WEEK)
    fill(database, 1_400, NOW - WEEK, NOW + WEEK, labelled=False, start=10_000)
    assert published("live_pr_auc", model_version="1") > 0.5
    assert published("labels_overdue") == 0
    later = NOW + WEEK
    assert published("live_pr_auc", later, model_version="1") is None
    assert published("label_window_purchases", later, model_version="1") is None
    assert published("labels_overdue", later) == 600  # six days' worth: a day late is still fine


@pytest.mark.parametrize("known_after", [timedelta(0), timedelta(days=372)])
def test_labels_with_a_wrong_time_count_as_lost(database, published, known_after):
    """The accuracy cannot use them, so it must be visible that they are missing."""
    fill(database, 700, NOW - 2 * WEEK, NOW - WEEK)
    assert published("labels_overdue") == 0
    database._connection.execute("UPDATE labels SET known_at = known_at - interval '7 days' + %s", [known_after])
    assert published("labels_overdue") == 600


def test_it_says_how_many_days_of_labels_there_are(database, published):
    """At the start there are only a few, and rates over a few hours jump around."""
    assert published("label_window_days") == 0
    fill(database, 100, NOW - WEEK - 2 * DAY, NOW - WEEK)
    assert published("label_window_days") == pytest.approx(2, abs=0.05)
    fill(database, 1_000, NOW - 3 * WEEK, NOW - WEEK - 2 * DAY, start=10_000)
    assert published("label_window_days") == pytest.approx(7, abs=0.05)


# ---- inputs ------------------------------------------------------------------------------------


def test_normal_purchases_show_no_drift(database, published):
    fill(database, 9_000, NOW - WEEK, NOW, labelled=False)
    assert all(drift_of(published, f, days) < 0.05 for days, fs in DRIFT_INPUTS.items() for f in fs)


def test_a_real_shift_shows_up_within_a_day(database, published):
    fill(database, 9_000, NOW - WEEK, NOW - DAY, labelled=False)
    fill(database, 1_500, NOW - DAY, NOW, labelled=False, amount_factor=2, start=10_000)
    assert drift_of(published, "amount") > 0.25
    assert drift_of(published, "category") < 0.05


def test_many_more_purchases_from_noon_on_are_not_drift(database, published):
    noon = NOW - DAY / 2
    fill(database, 1_000, NOW - DAY, noon, labelled=False)
    fill(database, 8_000, noon, NOW, labelled=False, start=10_000)
    assert drift_of(published, "category") < 0.05
    assert published("purchases_last_day", model_version="1") == 9_000


@pytest.mark.parametrize("count, hours", [
    (500, 24),  # too few purchases: chance alone would look like drift
    (3_000, 18),  # six hours are missing: the time of day alone would look like drift
])
def test_an_incomplete_day_is_not_called_drift(database, published, count, hours):
    fill(database, count, NOW - timedelta(hours=hours), NOW, labelled=False)
    assert drift_of(published, "amount") is None


def test_a_worker_that_lags_a_few_hours_does_not_look_like_drift(database, published):
    fill(database, 3_000, NOW - 2 * DAY, NOW, labelled=False)
    on_time = drift_of(published, "category")
    assert drift_of(published, "category", now=NOW + timedelta(hours=5)) == on_time < 0.05


def test_when_purchases_stop_the_old_ones_are_not_shown_as_current(database, published):
    fill(database, 3_000, NOW - 2 * DAY, NOW, labelled=False)
    later = NOW + 2 * DAY
    assert drift_of(published, "amount", now=later) is None
    assert published("purchases_last_day", later, model_version="1") == 0


def test_scores_of_another_model_version_are_not_called_drift(database, published):
    """A release changes the scores of a healthy platform too. Only its inputs stay comparable."""
    fill(database, 3_000, NOW - DAY, NOW, labelled=False, version="2")
    assert drift_of(published, "amount") < 0.05
    assert drift_of(published, "score", version="1") is None
    assert drift_of(published, "score", version="2") is None


def test_wrongly_dated_purchases_change_nothing(database, published):
    fill(database, 3_000, NOW - DAY, NOW, labelled=False)
    before = drift_of(published, "amount")
    fill(database, 200, datetime(9999, 1, 1), datetime(9999, 2, 1), labelled=False, start=10_000)
    fill(database, 200, datetime(1, 1, 1), datetime(1, 2, 1), labelled=False, start=20_000)
    assert drift_of(published, "amount") == before
    assert published("purchases_last_day", model_version="1") == 3_000
    # Otherwise the newest purchase would be the one from the year 9999, and nothing would look broken.
    set_aside(database, 300, NOW - DAY / 4, NOW)
    set_aside(database, 5, datetime(9999, 1, 1), datetime(9999, 2, 1), start=95_000)
    assert recently(published) == [1_500, 0, 300]


def test_volume_and_alerts_cover_exactly_one_day_per_version(database, published):
    alerts = {}
    for version, start in (("1", 0), ("2", 10_000)):
        fill(database, 700, NOW - WEEK, NOW - DAY, version=version, labelled=False, start=start)
        _, scores = fill(database, 100, NOW - DAY, NOW, version=version, labelled=False, start=start + 5_000)
        alerts[version] = (scores > 0.5).sum()
    for version, count in alerts.items():
        assert published("purchases_last_day", model_version=version) == 100
        assert published("alerts_last_day", model_version=version) == count


def test_a_wrong_hour_shows_and_missing_hours_do_not(database, published):
    """The true hour is known, so it is compared with that instead of with old data."""
    assert published("wrong_hour_share") is None
    fill(database, 2_000, NOW - DAY, NOW, labelled=False)
    database._connection.execute("DELETE FROM predictions WHERE extract(hour FROM event_time) IN (20, 21)")
    assert published("wrong_hour_share") == 0
    database._connection.execute(
        "UPDATE predictions SET features = features || '{\"hour\": 25}' WHERE extract(hour FROM event_time) < 11"
    )
    assert published("wrong_hour_share") == pytest.approx(0.5, abs=0.01)


def test_a_very_busy_week_is_read_completely(database, started):
    """It is read in pieces, because all of it at once would need too much memory."""
    _, scores = fill(database, 25_000, NOW - WEEK, NOW, labelled=False)
    week = database.scored(NOW - WEEK, NOW).sort_values("event_time")
    np.testing.assert_array_equal(week["score"], scores)
    assert week["amount"].dtype == float and set(week["category"]) == {"food", "fuel"}


# ---- purchases that were set aside --------------------------------------------------------------


def set_aside(database, count, first, last, *, alerts=0, answered=0, start=90_000):
    """Broken purchases. Simple rules answered the first ones, some of them with an alert."""
    times = evenly(count, first, last)
    database.save([], [
        Rejection(2, start + i, "invalid", "amount: missing", b"{}", times[i], f"b-{start + i}",
                  i < alerts if i < answered else None, "a rule" if i < answered else None)
        for i in range(count)
    ])


def recently(published, **options):
    return [published("processed_recently", answered_by=who, **options) for who in ("a model", "simple rules", "nobody")]


def test_it_counts_what_became_of_the_newest_purchases(database, published):
    hour = timedelta(hours=1)
    fill(database, 1_100, NOW - 11 * hour, NOW)
    fill(database, 500, NOW - 40 * hour, NOW - 13 * hour, start=10_000)  # too old
    set_aside(database, 100, NOW - 11 * hour, NOW, answered=60)
    set_aside(database, 50, NOW - 40 * hour, NOW - 13 * hour, start=95_000)
    assert recently(published) == [1_100, 60, 40]


def test_a_worker_that_is_behind_does_not_look_like_a_healthy_one(database, published):
    """Its newest purchases count, however old they are. But a day later they are old news."""
    hour = timedelta(hours=1)
    fill(database, 500, NOW - 14 * hour, NOW - 5 * hour)
    set_aside(database, 100, NOW - 14 * hour, NOW - 5 * hour)
    assert recently(published) == [500, 0, 100]
    assert recently(published, now=NOW + 12 * hour) == [None, None, None]


def test_an_alert_of_the_simple_rules_counts_as_caught(database, published):
    is_fraud, scores = fill(database, 600, NOW - 2 * WEEK, NOW - WEEK)
    before = published("frauds_caught_share")
    set_aside(database, 40, NOW - 2 * WEEK, NOW - WEEK, answered=30, alerts=20)
    database.save_labels([Label(txn_id=f"b-{90_000 + i}", is_fraud=True, ts=NOW - DAY) for i in range(40)])
    caught = (is_fraud & (scores > 0.5)).sum()
    assert before == pytest.approx(caught / is_fraud.sum())
    assert published("frauds_caught_share") == pytest.approx((caught + 20) / (is_fraud.sum() + 40))
    assert published("label_window_purchases", model_version="simple rules") == 30
    assert published("label_window_purchases", model_version="none") == 10


def test_a_corrected_copy_does_not_take_the_alert_of_the_simple_rules_away(database, published):
    """Someone was already warned, whatever the model says about the repaired purchase later."""
    fill(database, 600, NOW - 2 * WEEK, NOW - WEEK)
    set_aside(database, 40, NOW - 2 * WEEK, NOW - WEEK, answered=40, alerts=40)
    database.save_labels([Label(txn_id=f"b-{90_000 + i}", is_fraud=True, ts=NOW - DAY) for i in range(40)])
    before = published("frauds_caught_share")
    database.save([Prediction(f"b-{90_000 + i}", "card", NOW - 10 * DAY, {}, 0.1, False, "1", None, None, None,
                              1, 0, 90_000 + i) for i in range(40)], [])
    assert published("frauds_caught_share") == before


def test_the_share_of_alerts_does_not_depend_on_the_volume(database, published):
    _, scores = fill(database, 1_500, NOW - DAY, NOW)
    assert published("alert_share", model_version="1") == pytest.approx((scores > 0.5).mean())
    assert published("alert_share", now=NOW + 3 * DAY, model_version="1") is None


def test_it_says_what_to_expect_from_the_champion(published, trial):
    assert published("expected_recall", model_version="1") == 0.8
    assert published("expected_alert_share", model_version="1") == 0.01
    assert published("expected_recall", model_version="2") is None  # that would give a bad one away


@pytest.mark.parametrize("gate", [{}, {"gate": {"passed": True}}])
def test_it_says_whether_the_version_on_trial_has_passed_the_gate(database, published, started, releases, model, gate):
    info = {**model.info, "version": "2", "run_id": "b", **gate}
    release = releases.canary(model._replace(info=info), 0.25)
    fill_trial(database, 100, NOW - DAY, NOW, release)
    assert published("trial_gated") == bool(gate)


# ---- every round is kept -------------------------------------------------------------------------


def test_every_round_is_stored_for_those_who_decide(database, topics, trial, query):
    fill(database, 1_500, NOW - DAY, NOW)
    clock = SimulatedClock(KAFKA, topics)
    send(topics.transactions, b"{}", headers=replay_headers(NOW))
    labels = LabelCollector(KAFKA, topics.labels, database)
    monitor_step(labels, clock, Results(), due=0)
    labels.consumer.close()
    [(at, numbers)] = query("SELECT at, numbers FROM measurements")
    assert at == NOW and (numbers["champion"], numbers["canary"]) == ("1", "2")
    assert numbers["processed_recently[nobody]"] == 0 and 0 < numbers["drift_psi[amount, 1d]"] < 0.1
    assert not any("test_pr_auc" in name for name in numbers)  # it would give a bad model away


def test_nothing_is_stored_while_nothing_can_be_measured(database, topics, started, query):
    """Whoever decides must not take old numbers for new ones."""
    labels = LabelCollector(KAFKA, topics.labels, database)
    clock = SimulatedClock(KAFKA, topics)
    monitor_step(labels, clock, Results(), due=0)
    send(topics.transactions, b"{}", headers=replay_headers(NOW), timestamp=int((time.time() - 100) * 1000))
    monitor_step(labels, clock, Results(), due=0)
    labels.consumer.close()
    assert query("SELECT count(*) FROM measurements") == [(0,)]


def test_every_input_is_watched_in_exactly_one_way():
    by_drift = [f for features in DRIFT_INPUTS.values() for f in features]
    assert sorted([*by_drift, "hour"]) == sorted(FEATURES)


# ---- a new version on trial --------------------------------------------------------------------


def test_two_versions_are_compared_by_the_alerts_they_would_raise(database, published, trial):
    _, old, new = fill_trial(database, 400, NOW - 3 * DAY, NOW, trial, agree=False, labelled=False)
    old, new = old > 0.5, new > 0.5
    counts = {"both": (old & new).sum(), "champion": (old & ~new).sum(), "canary": (new & ~old).sum()}
    assert {who: published("trial_alerts", raised_by=who) for who in counts} == counts
    assert published("trial_agreement") == pytest.approx(counts["both"] / sum(counts.values()))
    assert published("trial_purchases") == 400


def test_the_same_model_agrees_completely_and_few_alerts_give_no_number(database, published, trial):
    fill_trial(database, 40, NOW - 3 * DAY, NOW, trial, labelled=False)
    assert published("trial_agreement") is None
    fill_trial(database, 400, NOW - 3 * DAY, NOW, trial, labelled=False, start=60_000)
    assert published("trial_agreement") == 1


def released_with(releases, model, factor, **info):
    """A version on trial that has learned amounts in another unit."""
    amounts = {**model.reference["columns"]["amount"]}
    amounts["edges"] = [factor * edge for edge in amounts["edges"]]
    reference = {**model.reference, "columns": {**model.reference["columns"], "amount": amounts}}
    return releases.canary(model._replace(info={**model.info, "version": "2", "run_id": "b", **info}, reference=reference), 0.25)


@pytest.mark.parametrize("live_factor", [1, 1.5, 3])
def test_an_input_that_was_learned_otherwise_shows_also_during_a_drift(database, published, started, releases, model, live_factor):
    """At 1.5, the live amounts are closer to the mistake than to the truth."""
    released_with(releases, model, factor=2)
    fill(database, 3_000, NOW - DAY, NOW, labelled=False, amount_factor=live_factor)
    assert published("trial_input_gap", feature="amount") > GAP
    assert max(published("trial_input_gap", feature=name) for name in ("age", "category", "hour")) < 1e-9


def test_it_shows_before_a_single_purchase_was_scored(published, started, releases, model):
    released_with(releases, model, factor=2)
    assert published("trial_input_gap", feature="amount") > GAP


def test_a_retrained_version_may_have_learned_other_amounts(published, started, releases, model):
    released_with(releases, model, factor=2, gate={"passed": True})
    assert published("trial_input_gap", feature="amount") is None


def test_after_a_retraining_the_champion_is_no_measure_for_others(database_url, database, releases, model):
    """It has learned from the drift. A healthy version that has not would look like a mistake."""
    releases.start(model._replace(info={**model.info, "gate": {"passed": True}}))
    released_with(releases, model, factor=2)
    numbers = as_numbers(measure(database, NOW))
    assert numbers["canary"] == "2" and not any(name.startswith("trial_input_gap") for name in numbers)


def test_failures_of_the_new_version_are_counted_and_not_compared(database, published, trial):
    fill_trial(database, 400, NOW - 3 * DAY, NOW, trial, failed=30, labelled=False)
    assert published("trial_failures") == 30 and published("trial_purchases") == 370


def test_after_a_rollback_late_labels_still_show_who_was_right(database, published, trial, releases):
    is_fraud, old, new = fill_trial(database, 700, NOW - 2 * WEEK, NOW - WEEK, trial, agree=False)
    releases.rollback("2")
    assert published("trial_agreement") is None and published("trial_purchases") is None
    for role, version, scores in (("champion", "1", old), ("canary", "2", new)):
        assert published("trial_pr_auc", role=role, model_version=version) == pytest.approx(
            average_precision_score(is_fraud, scores)
        )


def test_a_promoted_version_is_judged_at_once_on_what_it_scored_on_trial(database, published, trial, releases):
    is_fraud, _, new = fill_trial(database, 700, NOW - 2 * WEEK, NOW - WEEK, trial, agree=False)
    releases.promote("2")
    assert published("live_pr_auc", model_version="2") == pytest.approx(average_precision_score(is_fraud, new))
    assert published("live_pr_auc", model_version="1") is None


def test_one_round_of_numbers_never_mixes_two_releases(database, trial, releases, model, monkeypatch):
    fill_trial(database, 400, NOW - 3 * DAY, NOW, trial, labelled=False)
    labelled = database.labelled

    def slowly(*args):  # in the middle of the round, another version goes on trial
        releases.rollback("2")
        releases.canary(model._replace(info={**model.info, "version": "3", "run_id": "c"}), 0.1)
        return labelled(*args)

    def compared():
        [metric] = [m for m in measure(database, NOW) if m.name == "chaoslab_trial_purchases"]
        return metric.samples[0].value

    with monkeypatch.context() as patch:
        patch.setattr(database, "labelled", slowly)
        assert compared() == 400
    assert compared() == 0


# ---- running -----------------------------------------------------------------------------------


def test_before_anything_happened_there_is_nothing_to_show(published):
    assert published("test_pr_auc", None, model_version="1") == 0.9
    assert published("simulated_time_seconds", None) is None
    assert published("simulated_time_seconds") == (NOW - datetime(1970, 1, 1)).total_seconds()
    assert published("live_pr_auc", model_version="1") is None


def test_when_the_replay_stops_the_live_numbers_disappear(database, published):
    """Simulated time stands still then, and the last numbers would look current forever."""
    fill(database, 9_000, NOW - 2 * WEEK, NOW)
    assert published("live_pr_auc", silent=59, model_version="1") > 0.5
    assert published("live_pr_auc", silent=61, model_version="1") is None
    assert published("purchases_last_day", silent=61, model_version="1") is None
    assert published("replay_silent_seconds", silent=61) == 61
    assert published("simulated_time_seconds", silent=61) == published("simulated_time_seconds")


def test_old_measurements_are_never_served_as_current(monkeypatch):
    """If PostgreSQL hangs, the monitor must look down instead of showing its last numbers."""
    results, registry = Results(), CollectorRegistry()
    registry.register(results)
    server, _ = start_http_server(0, "127.0.0.1", registry)
    url = f"http://127.0.0.1:{server.server_port}/metrics"
    try:
        assert urllib.request.urlopen(url).status == 200
        now = time.monotonic()
        monkeypatch.setattr("chaoslab.monitoring.monitor.time.monotonic", lambda: now + 61)
        with pytest.raises(urllib.error.HTTPError, match="500"):
            urllib.request.urlopen(url)
    finally:
        server.shutdown()


def send(topic, *values, **options):
    producer = Producer({"bootstrap.servers": KAFKA, "batch.size": 50_000})
    for value in values:
        producer.produce(topic, value, partition=0, **options)
    producer.flush(10)


def label(txn_id, is_fraud=True, ts=datetime(2020, 10, 10)):
    return json.dumps({"txn_id": txn_id, "is_fraud": is_fraud, "ts": ts.isoformat()}).encode()


def read_labels(database, topics, count, close=True, labels=None):
    """Let a monitor read, a new one by default. Says how many messages it saw."""
    labels = labels or LabelCollector(KAFKA, topics.labels, database)
    seen, deadline = 0, time.monotonic() + 20
    try:
        while seen < count and time.monotonic() < deadline:
            seen += labels.collect()
    finally:
        if close:
            labels.consumer.close()
    return seen


def count_of(name, **labels):
    return REGISTRY.get_sample_value(f"chaoslab_{name}_total", labels)


def test_broken_and_repeated_labels_do_no_harm(database, topics, query):
    outcomes = ("new", "duplicate", "invalid")
    before = [count_of("labels", outcome=o) for o in outcomes]
    send(topics.labels, label("a"), b"broken", b'{"txn_id": "b"}', None, label("a"))
    assert read_labels(database, topics, 5) == 5
    assert [count_of("labels", outcome=o) - b for o, b in zip(outcomes, before)] == [1, 1, 3]
    assert query("SELECT txn_id, is_fraud, known_at FROM labels") == [("a", True, datetime(2020, 10, 10))]
    send(topics.labels, label("c"))
    assert read_labels(database, topics, 1) == 1  # it goes on after the broken ones


def test_an_enormous_label_is_stepped_over(database, topics, query):
    """A few kilobytes that unpack to more than any reader should accept."""
    sender = Producer({"bootstrap.servers": KAFKA, "compression.type": "zstd", "message.max.bytes": 200_000_000})
    sender.produce(topics.labels, b" " * (101 * 2**20), partition=0)
    sender.flush(30)
    send(topics.labels, label("a"))
    before = count_of("labels", outcome="invalid")
    labels = LabelCollector(KAFKA, topics.labels, database)
    deadline = time.monotonic() + 20
    while not labels.has({0: 1}) and time.monotonic() < deadline:
        labels.collect()
    labels.consumer.close()
    assert query("SELECT txn_id FROM labels") == [("a",)]
    assert count_of("labels", outcome="invalid") == before + 1
    assert database.label_position(0) == 1


def test_a_corrected_label_replaces_the_wrong_one_and_is_counted(database, topics, query):
    corrected = count_of("labels", outcome="corrected")
    send(topics.labels, label("a"), label("b"), label("a", False), label("a", False))
    read_labels(database, topics, 4)
    send(topics.labels, label("b", False))
    read_labels(database, topics, 1)
    assert query("SELECT txn_id, is_fraud FROM labels ORDER BY 1") == [("a", False), ("b", False)]
    assert count_of("labels", outcome="corrected") == corrected + 2


def test_labels_whose_time_is_not_when_they_were_sent_are_counted(database, topics):
    before = count_of("wrong_time", topic="labels")
    sent = replay_headers(datetime(2020, 10, 10))
    for ts in (datetime(2020, 10, 10), datetime(2020, 10, 3), datetime(2021, 10, 10)):
        send(topics.labels, label(str(ts), ts=ts), headers=sent)
    send(topics.labels, label("from someone else", ts=datetime(2020, 10, 3)))  # cannot be checked
    read_labels(database, topics, 4)
    assert count_of("wrong_time", topic="labels") == before + 2


def test_labels_are_read_again_if_the_monitor_dies_while_storing_them(
    database, topics, query, monkeypatch
):
    send(topics.labels, label("a"))

    def power_cut(*_):
        raise ConnectionError("power cut")

    with monkeypatch.context() as patch, pytest.raises(ConnectionError):
        patch.setattr(database, "save_labels", power_cut)
        read_labels(database, topics, 1)
    assert read_labels(database, topics, 1) == 1
    assert query("SELECT count(*) FROM labels") == [(1,)]


def test_it_keeps_measuring_when_no_labels_arrive(database, topics, started):
    """Otherwise the last numbers would stay, exactly when something is wrong."""
    fill(database, 100, NOW - DAY, NOW, labelled=False)
    send(topics.transactions, b"{}", headers=replay_headers(NOW))
    labels = LabelCollector(KAFKA, topics.labels, database)
    clock, results, registry = SimulatedClock(KAFKA, topics), Results(), CollectorRegistry()
    registry.register(results)
    due = monitor_step(labels, clock, results, due=0)
    assert registry.get_sample_value("chaoslab_purchases_last_day", {"model_version": "1"}) == 100
    send(topics.transactions, b"{}", headers=replay_headers(NOW + DAY))
    assert monitor_step(labels, clock, results, due) == due  # not yet
    monitor_step(labels, clock, results, due=0)
    labels.consumer.close()
    assert registry.get_sample_value("chaoslab_purchases_last_day", {"model_version": "1"}) == 0


def test_after_a_break_it_reads_all_waiting_labels_before_it_measures(database, topics, started):
    """Otherwise every waiting label would count as lost, and the accuracy would be wrong."""
    fill(database, 5_000, NOW - 2 * WEEK, NOW - WEEK, labelled=False)
    times = evenly(5_000, NOW - 2 * WEEK, NOW - WEEK)
    for i, time_ in enumerate(times):
        times[i] = label(f"1-{i}", i % 10 == 0, time_ + WEEK)
    send(topics.labels, *times, headers=replay_headers(NOW))
    labels = LabelCollector(KAFKA, topics.labels, database)
    results, registry = Results(), CollectorRegistry()
    registry.register(results)
    monitor_step(labels, SimulatedClock(KAFKA, topics), results, due=0)
    labels.consumer.close()
    assert registry.get_sample_value("chaoslab_labels_overdue") == 0
    assert registry.get_sample_value("chaoslab_label_window_purchases", {"model_version": "1"}) == 5_000


def test_if_postgresql_goes_back_in_time_no_label_is_skipped(database, topics, query):
    """Someone restores an older copy while the monitor stays connected."""
    labels = LabelCollector(KAFKA, topics.labels, database)
    send(topics.labels, label("a"))
    read_labels(database, topics, 1, close=False, labels=labels)
    database._connection.execute("CREATE TABLE old AS SELECT * FROM label_positions")
    send(topics.labels, label("b"))
    read_labels(database, topics, 1, close=False, labels=labels)

    database._connection.execute("DELETE FROM labels WHERE txn_id = 'b'")
    database._connection.execute("UPDATE label_positions SET kafka_offset = (SELECT kafka_offset FROM old)")
    send(topics.labels, label("c"))
    with pytest.raises(StalePositionError):
        read_labels(database, topics, 1, labels=labels)
    assert read_labels(database, topics, 2) == 2  # what the restarted monitor does
    assert query("SELECT txn_id FROM labels ORDER BY 1") == [("a",), ("b",), ("c",)]


def test_if_postgresql_is_emptied_the_labels_are_rebuilt_from_kafka(
    database, database_url, topics, query
):
    send(topics.labels, label("a"), label("b"))
    assert read_labels(database, topics, 2) == 2
    database._connection.execute("DROP SCHEMA public CASCADE; CREATE SCHEMA public")
    assert read_labels(Database(database_url), topics, 2) == 2
    assert query("SELECT txn_id FROM labels ORDER BY 1") == [("a",), ("b",)]


def test_a_restarted_monitor_gets_its_labels_back_at_once(database, topics):
    """A crashed one never says goodbye, and Kafka would wait 45 seconds to be sure it is gone."""
    for txn_id in ("a", "b"):
        send(topics.labels, label(txn_id))
        started = time.monotonic()
        assert read_labels(database, topics, 1, close=False) == 1
        assert time.monotonic() - started < 10


# ---- the whole path ----------------------------------------------------------------------------


@pytest.fixture
def stream(run):
    return run["root"] / "processed" / "stream.parquet"


def test_the_clock_is_the_replays_own_time_whatever_others_send(topics, stream):
    clock = SimulatedClock(KAFKA, topics)
    assert clock.now() is None
    wrong = b'{"ts": "9999-01-01T00:00:00"}'
    send(topics.transactions, wrong, b"broken")
    send(topics.labels, wrong, headers=[("simulated_time", b"9999-01-01T00:00:00")])
    assert clock.now() is None
    replay(stream, KAFKA, topics, 1e9)
    send(topics.transactions, wrong)
    last_label = pd.read_parquet(stream)["ts"].max() + WEEK  # labels go on after the purchases
    end = clock.now()  # the second newest label among all partitions
    assert timedelta(0) <= last_label - end < timedelta(hours=12)
    replay(stream, KAFKA, topics, 1e9)  # sends the last few again, which must not turn it back
    assert SimulatedClock(KAFKA, topics).now() >= end


def test_the_clock_says_how_long_the_replay_has_been_silent(topics):
    clock, sent = SimulatedClock(KAFKA, topics), time.time() - 100
    send(topics.transactions, b"{}", headers=replay_headers(NOW), timestamp=int(sent * 1000))
    send(topics.transactions, b"from someone else")
    assert 100 <= clock.look().silent < 110
    for topic in topics:  # the replay always reaches several partitions
        send(topic, b"{}", headers=replay_headers(NOW))
    assert clock.look().silent < 10


def test_an_empty_copy_does_not_confuse_the_clock(topics):
    send(topics.labels, b"{}", None, headers=replay_headers(NOW))
    moment = SimulatedClock(KAFKA, topics).look()
    assert moment.now == NOW and moment.labels == {0: 1}


@pytest.mark.parametrize("wrong", [NOW - 9 * DAY, NOW + 9 * DAY, datetime(9999, 1, 1), datetime(1, 1, 1)])
def test_one_message_with_a_wrong_time_cannot_move_the_clock(topics, wrong):
    """Anyone who can write to Kafka can copy the header of the replay."""
    clock, producer = SimulatedClock(KAFKA, topics), Producer({"bootstrap.servers": KAFKA})
    for topic, partition in ((topics.transactions, 0), (topics.transactions, 1), (topics.labels, 2)):
        producer.produce(topic, b"{}", partition=partition, headers=replay_headers(NOW))
    producer.flush(10)
    assert clock.now() == NOW
    producer.produce(topics.transactions, b"{}", partition=0, headers=replay_headers(wrong))
    producer.flush(10)
    assert clock.now() == NOW
    assert SimulatedClock(KAFKA, topics).now() == NOW


def test_one_message_cannot_hide_that_the_replay_has_stopped(topics):
    clock, producer = SimulatedClock(KAFKA, topics), Producer({"bootstrap.servers": KAFKA})
    an_hour_ago = int(time.time() - 3600) * 1000
    for partition in range(3):
        producer.produce(topics.labels, b"{}", partition=partition, headers=replay_headers(NOW), timestamp=an_hour_ago)
    producer.flush(10)
    producer.produce(topics.transactions, b"{}", partition=0, headers=replay_headers(NOW))
    producer.flush(10)
    assert clock.look().silent == pytest.approx(3600, abs=30)


def test_live_accuracy_of_a_whole_stream_equals_the_offline_one(
    worker, topics, run, stream, scorer, offline
):
    """Replay, worker, late labels and monitor together, against one offline calculation."""
    purchases, database = pd.read_parquet(stream), worker.database
    before = count_of("events", outcome="scored")
    replay(stream, KAFKA, topics, 1e9)
    consumer = open_consumer(KAFKA, topics.transactions, "worker", worker.cards.position)
    handled, deadline = 0, time.monotonic() + 30
    while handled < len(purchases) and time.monotonic() < deadline:
        handled += step(consumer, worker).total()
    consumer.close()
    read_labels(database, topics, len(purchases))

    now = SimulatedClock(KAFKA, topics).now()
    window = purchases[(purchases["ts"] > now - 2 * WEEK) & (purchases["ts"] <= now - WEEK)]
    scores = scorer.model.predict_proba(offline.loc[window["txn_id"], FEATURES])[:, 1]
    offline_result = evaluate(
        window["is_fraud"], scores, scores >= run["first"]["threshold"], window["ts"]
    )
    live = scored_by(database.labelled(now - WEEK, now), "1")
    assert quality(live, min_frauds=1) == pytest.approx(offline_result)
    assert measure(database, now)  # works with a really exported model
    assert count_of("events", outcome="scored") == before + len(purchases)
    assert REGISTRY.get_sample_value("chaoslab_delay_seconds_count") >= len(purchases)


def test_looking_where_to_resume_leaves_no_trace_in_kafka(topics, stream):
    """Otherwise every restart of the replay would look like a reader that has caught up."""
    replay(stream, KAFKA, topics, 1e9)
    replay(stream, KAFKA, topics, 1e9)
    partitions = [TopicPartition(topics.transactions, p) for p in range(3)]
    reader = Consumer({"bootstrap.servers": KAFKA, "group.id": "replay-resume"})
    committed = [p.offset for p in reader.committed(partitions, timeout=10)]
    reader.close()
    assert committed == [OFFSET_INVALID] * 3


# ---- the dashboard -----------------------------------------------------------------------------


def dashboard_queries():
    panels = json.loads(DASHBOARD.read_text())["panels"]
    panels += [panel for row in panels for panel in row.get("panels", [])]  # those in folded rows
    return [target["expr"] for panel in panels for target in panel.get("targets", [])]


def test_the_dashboard_only_asks_for_numbers_that_exist(database, trial):
    """A renamed metric or label would silently leave its panel empty."""
    fill(database, 2_000, NOW - 2 * WEEK, NOW - WEEK)
    fill(database, 9_000, NOW - WEEK, NOW, labelled=False, start=10_000)
    fill_trial(database, 700, NOW - 2 * WEEK, NOW - WEEK, trial)
    fill_trial(database, 700, NOW - WEEK, NOW, trial, labelled=False, start=60_000)
    overview = Overview()
    overview.update([incident(hours=0, outcome="human")])
    samples = [s for m in [*measure(database, NOW), *overview.collect(), *REGISTRY.collect()] for s in m.samples]
    prometheus = yaml.safe_load((DASHBOARD.parents[2] / "prometheus.yml").read_text())
    jobs = {job["job_name"]: job for job in prometheus["scrape_configs"]}
    kept = jobs["redpanda"]["metric_relabel_configs"][0]["regex"]
    for query in dashboard_queries():
        asked = re.findall(r"\b(chaoslab_\w+|redpanda_\w+|up)\b(?:\{([^}]*)\})?", query)
        assert asked, f"no number in: {query}"
        for name, conditions in asked:
            wanted = re.findall(r'(\w+)(!?=)"([^"]*)"', conditions)
            if name == "up":
                assert {key: value for key, _, value in wanted}["job"] in jobs
            elif name.startswith("redpanda"):
                assert re.fullmatch(kept, name)
            else:
                assert any(
                    s.name == name and all((s.labels.get(k, "") == v) == (op == "=") for k, op, v in wanted)
                    for s in samples
                ), f"nothing matches {name} {conditions}"


def test_the_backlog_on_the_dashboard_counts_only_the_worker():
    """Other programs read the topic too, and their progress must not hide a worker falling behind."""
    [backlog] = [query for query in dashboard_queries() if "committed_offset" in query]
    assert 'redpanda_group="transactions-worker"' in backlog


def test_every_counter_exists_from_the_start():
    """Prometheus only sees a rise if there was a value before, so the first burst would be lost."""
    code = """
import chaoslab.monitoring.monitor, chaoslab.serving.worker
from prometheus_client import REGISTRY
for name, label, values in (
    ("events", "outcome", ["scored", "invalid", "out_of_order", "duplicate"]),
    ("labels", "outcome", ["new", "duplicate", "corrected", "invalid"]),
    ("wrong_time", "topic", ["transactions", "labels"]),
):
    for value in values:
        assert REGISTRY.get_sample_value(f"chaoslab_{name}_total", {label: value}) == 0, value
"""
    subprocess.run([sys.executable, "-c", code], check=True)


@pytest.mark.parametrize("module, topics", [
    ("serving.worker", ["transactions"]), ("monitoring.monitor", ["labels"]), ("serving.app", []),
])
def test_a_program_only_reports_on_the_topic_it_reads(module, topics):
    """Otherwise the dashboard would show 0 wrong times while the program that counts them is down."""
    code = f"""
import chaoslab.{module}
from prometheus_client import REGISTRY
name = "chaoslab_wrong_time_total"
print(*(s.labels["topic"] for m in REGISTRY.collect() for s in m.samples if s.name == name))
"""
    result = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert result.stdout.split() == topics
