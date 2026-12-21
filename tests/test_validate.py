import numpy as np

from chaoslab.data.validate import clean


def test_valid_rows_are_all_kept(make_txns):
    good, rejected = clean(make_txns({}, {}))
    assert len(good) == 2 and rejected.empty


def test_missing_value_is_rejected_with_reason(make_txns):
    good, rejected = clean(make_txns({}, {"category": None}))
    assert good["txn_id"].tolist() == ["t0"]
    assert rejected["reason"].tolist() == ["missing_value"]


def test_non_positive_and_infinite_amounts_are_rejected(make_txns):
    good, rejected = clean(make_txns({}, {"amount": 0.0}, {"amount": -5.0}, {"amount": np.inf}))
    assert good["txn_id"].tolist() == ["t0"]
    assert rejected["reason"].tolist() == ["invalid_amount"] * 3


def test_duplicate_id_keeps_first_copy_only(make_txns):
    good, rejected = clean(make_txns({"txn_id": "x", "amount": 1.0}, {"txn_id": "x", "amount": 2.0}))
    assert good["amount"].tolist() == [1.0]
    assert rejected["reason"].tolist() == ["duplicate_id"]


def test_label_outside_zero_or_one_is_rejected(make_txns):
    _, rejected = clean(make_txns({}, {"is_fraud": 2}))
    assert rejected["reason"].tolist() == ["invalid_label"]
