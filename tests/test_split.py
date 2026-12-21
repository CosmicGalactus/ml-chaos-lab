import pytest

from chaoslab.data.split import time_split

FRACTIONS = {"train": 0.6, "valid": 0.2, "test": 0.1}


def test_blocks_are_in_time_order_without_overlap_or_loss(make_txns):
    df = make_txns(*[{"ts": f"2020-01-{d:02d}"} for d in range(20, 0, -1)])
    parts, _ = time_split(df, FRACTIONS)
    assert [len(parts[k]) for k in ("train", "valid", "test", "stream")] == [12, 4, 2, 2]
    assert parts["train"]["ts"].max() < parts["valid"]["ts"].min()
    assert parts["valid"]["ts"].max() < parts["test"]["ts"].min()
    assert parts["test"]["ts"].max() < parts["stream"]["ts"].min()


def test_same_timestamp_never_lands_in_two_blocks(make_txns):
    # The 60% point falls inside a run of identical timestamps.
    df = make_txns(*[{"ts": "2020-01-01"}] * 4, *[{"ts": "2020-01-02"}] * 4,
                   {"ts": "2020-01-03"}, {"ts": "2020-01-04"})
    parts, _ = time_split(df, FRACTIONS)
    seen = [set(p["ts"]) for p in parts.values()]
    assert sum(len(s) for s in seen) == len(set().union(*seen))


def test_cutoffs_mark_the_start_of_each_later_block(make_txns):
    df = make_txns(*[{"ts": f"2020-01-{d:02d}"} for d in range(1, 21)])
    parts, cutoffs = time_split(df, FRACTIONS)
    assert cutoffs == {k: parts[k]["ts"].min() for k in ("valid", "test", "stream")}


def test_fractions_must_leave_data_for_streaming(make_txns):
    with pytest.raises(ValueError, match="stream"):
        time_split(make_txns({}), {"train": 0.7, "valid": 0.2, "test": 0.1})
