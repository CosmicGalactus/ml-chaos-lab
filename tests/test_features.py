import json

import numpy as np
import pandas as pd
import pytest

from chaoslab.features.card import FEATURES, CardHistory, build_features


def test_first_transaction_has_no_history(make_txns):
    f = build_features(make_txns({"amount": 50.0})).iloc[0]
    assert (f["count_1h"], f["count_24h"], f["spend_1h"], f["spend_24h"]) == (0, 0, 0, 0)
    assert np.isnan(f["amount_vs_card_avg"]) and np.isnan(f["hours_since_last"])


def test_windows_count_earlier_spend_but_not_the_current_purchase(make_txns):
    f = build_features(make_txns(
        {"ts": "2020-01-01 00:00", "amount": 100.0},
        {"ts": "2020-01-01 11:30", "amount": 20.0},
        {"ts": "2020-01-01 12:00", "amount": 999.0},
    )).iloc[2]
    assert (f["count_1h"], f["spend_1h"]) == (1, 20.0)
    assert (f["count_24h"], f["spend_24h"]) == (2, 120.0)
    assert f["hours_since_last"] == 0.5
    assert f["amount_vs_card_avg"] == pytest.approx(999.0 / 60.0)


def test_purchase_leaves_window_exactly_when_it_is_that_old(make_txns):
    f = build_features(make_txns(
        {"ts": "2020-01-01 12:00"}, {"ts": "2020-01-01 13:00"}, {"ts": "2020-01-02 12:00"},
    ))
    assert f["count_1h"].tolist() == [0, 0, 0]
    assert f["count_24h"].tolist() == [0, 1, 1]


def test_cards_do_not_share_history(make_txns):
    f = build_features(make_txns({"card": "A"}, {"card": "B", "ts": "2020-01-01 12:01"}))
    assert f["count_24h"].tolist() == [0, 0]


def test_distance_age_and_clock_features(make_txns):
    # Delhi to Mumbai is about 1,150 km. 2020-01-04 was a Saturday.
    f = build_features(make_txns({
        "ts": "2020-01-04 23:15", "dob": "1990-01-04",
        "home_lat": 28.6139, "home_long": 77.2090, "merch_lat": 19.0760, "merch_long": 72.8777,
    })).iloc[0]
    assert f["distance_from_home_km"] == pytest.approx(1150, abs=15)
    assert (f["hour"], f["is_weekend"]) == (23, 1)
    assert f["age"] == pytest.approx(30, abs=0.05)


def random_txns(make_txns, n=300):
    rng = np.random.default_rng(0)
    times = pd.Timestamp("2020-01-01") + pd.to_timedelta(np.sort(rng.integers(0, 5 * 86400, n)), "s")
    return make_txns(*[
        {"ts": t, "card": rng.choice(["A", "B", "C"]), "amount": float(rng.uniform(1, 500))}
        for t in times
    ])


def test_no_feature_uses_future_data(make_txns):
    """Rewrite everything after row k. Features up to and including k must not move."""
    df = random_txns(make_txns)
    before = build_features(df)
    for k in (0, 50, 150, 298):
        changed = df.copy()
        changed.loc[k + 1:, "amount"] = 1e6
        changed.loc[k + 1:, "card"] = "A"
        changed.loc[k + 1:, "category"] = "travel"
        pd.testing.assert_frame_equal(before.iloc[:k + 1], build_features(changed).iloc[:k + 1])


def test_features_never_depend_on_the_label(make_txns):
    df = random_txns(make_txns)
    pd.testing.assert_frame_equal(build_features(df), build_features(df.assign(is_fraud=1)))


def test_one_at_a_time_matches_batch(make_txns):
    """Serving will call CardHistory per transaction; it must agree with training."""
    df = random_txns(make_txns, 60)
    history, live = CardHistory(), []
    for txn in df.drop(columns="is_fraud").to_dict("records"):
        live.append(history.features(txn))
        history.add(txn)
    pd.testing.assert_frame_equal(pd.DataFrame(live)[FEATURES], build_features(df), check_dtype=False)


def test_out_of_order_transactions_are_refused(make_txns):
    with pytest.raises(ValueError, match="time order"):
        build_features(make_txns({"ts": "2020-01-02"}, {"ts": "2020-01-01"}))


def test_history_stored_as_json_gives_the_same_features(make_txns):
    """Redis keeps history as JSON between purchases. Nothing may be lost on the way."""
    df = random_txns(make_txns, 60)
    history, live = CardHistory(), []
    for txn in df.to_dict("records"):
        live.append(history.features(txn))
        history.add(txn)
        history = CardHistory.from_dict(json.loads(json.dumps(history.to_dict())))
    pd.testing.assert_frame_equal(
        pd.DataFrame(live)[FEATURES], build_features(df), check_dtype=False, rtol=1e-12
    )
