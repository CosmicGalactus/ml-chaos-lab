import json

import numpy as np
import pandas as pd
import pytest

from chaoslab.monitoring.drift import between, drift, hour_weights, make_reference, psi


@pytest.fixture
def past():
    rng = np.random.default_rng(0)
    return pd.DataFrame({
        "amount": rng.lognormal(3, 1, 20_000),
        "category": rng.choice(["food", "fuel", "travel"], 20_000, p=[0.6, 0.3, 0.1]),
        "is_weekend": rng.integers(0, 2, 20_000),
        "hours_since_last": np.where(rng.random(20_000) < 0.01, np.nan, rng.exponential(10, 20_000)),
    })


@pytest.fixture
def when():
    """Purchases at every hour of ten days, fewer at night."""
    rng = np.random.default_rng(1)
    hours = rng.choice(24, 20_000, p=np.repeat([1, 3], 12) / 48)
    seconds = rng.integers(0, 10, 20_000) * 86_400 + hours * 3_600 + rng.integers(0, 3_600, 20_000)
    return pd.Series(pd.Timestamp("2020-01-01") + pd.to_timedelta(seconds, unit="s"))


@pytest.fixture
def reference(past, when):
    return make_reference(past, when)


def test_psi_matches_a_hand_calculation():
    # (0.9 - 0.5) * ln(0.9 / 0.5) + (0.1 - 0.5) * ln(0.1 / 0.5)
    assert psi(np.array([0.5, 0.5]), np.array([0.9, 0.1])) == pytest.approx(0.8789, abs=1e-4)


def test_data_like_the_past_has_no_drift(past, reference):
    assert max(drift(reference, past).values()) == pytest.approx(0)
    assert max(drift(reference, past.sample(3_000, random_state=1)).values()) < 0.02


def test_only_the_input_that_shifted_shows_drift(past, reference):
    now = past.assign(amount=past["amount"] * 2)
    result = drift(reference, now)
    assert result["amount"] > 0.25
    assert max(v for name, v in result.items() if name != "amount") == pytest.approx(0)


@pytest.mark.parametrize("change", [
    {"hours_since_last": np.nan},  # a field that suddenly stays empty
    {"category": "crypto"},  # a value the model has never seen
    {"amount": 1e6},
    {"is_weekend": 1},
])
def test_extreme_changes_give_a_large_but_finite_number(past, reference, change):
    [name] = change
    value = drift(reference, past.assign(**change))[name]
    assert 0.25 < value < 20


def test_missing_values_are_not_mistaken_for_high_ones(past, reference):
    lost = past["amount"].where(past["amount"] < past["amount"].quantile(0.9))
    assert drift(reference, past.assign(amount=lost))["amount"] > 0.25


def test_a_reference_survives_being_stored_as_json(past, reference):
    now = past.head(2_000)
    assert drift(json.loads(json.dumps(reference)), now) == drift(reference, now)


@pytest.mark.parametrize("change", [
    lambda amount: amount.where(amount < amount.quantile(0.95), amount * 10),
    lambda amount: amount.clip(upper=amount.quantile(0.93)),
])
def test_changes_among_the_highest_values_are_noticed(past, reference, change):
    """Most fraud is there. Ten equal groups alone would not see it."""
    assert drift(reference, past.assign(amount=change(past["amount"])))["amount"] > 0.25


def test_a_busier_afternoon_is_not_drift(past, when, reference):
    """People buy different things at different hours. More of everything is no change."""
    night = when.dt.hour < 12
    table = past.assign(category=np.where(night, "fuel", "food"))
    usual = make_reference(table, when)
    busy = pd.concat([table[night], *[table[~night]] * 5])
    times = pd.concat([when[night], *[when[~night]] * 5])
    assert drift(usual, busy)["category"] > 0.1
    assert drift(usual, busy, hour_weights(usual, times))["category"] == pytest.approx(0, abs=1e-6)


def test_weights_do_not_hide_a_real_change(past, when, reference):
    shifted = past.assign(amount=past["amount"] * 2)
    assert drift(reference, shifted, hour_weights(reference, when))["amount"] > 0.25


def test_drift_is_seen_in_a_column_with_a_few_missing_values(past, reference):
    slower = past.assign(hours_since_last=past["hours_since_last"] * 5)
    assert drift(reference, slower)["hours_since_last"] > 0.25


def test_two_references_can_be_compared_without_any_purchases():
    rng = np.random.default_rng(0)
    table = pd.DataFrame({
        "amount": rng.lognormal(3, 1, 20_000), "hour": rng.integers(0, 24, 20_000),
        "category": rng.choice(["food", "fuel"], 20_000), "gap": np.where(rng.random(20_000) < 0.1, np.nan, 1.0 + rng.random(20_000)),
    })
    times = pd.Series(pd.date_range("2020-01-01", periods=20_000, freq="min"))
    known = make_reference(table, times)
    assert between(known, known) == pytest.approx(dict.fromkeys(table, 0), abs=1e-9)
    other_people = make_reference(table.sample(10_000, random_state=1), times[:10_000])
    assert max(between(known, other_people).values()) < 0.01
    changes = {
        "amount": table["amount"] * 100, "hour": table["hour"] ** 2 % 24, "category": "food",
        "gap": table["gap"].where(table["hour"] < 12),  # half of them missing
    }
    for name, changed in changes.items():
        found = between(known, make_reference(table.assign(**{name: changed}), times))
        assert max(found, key=found.get) == name and found[name] > 0.05, name
        assert all(value < 1e-9 for other, value in found.items() if other != name)
