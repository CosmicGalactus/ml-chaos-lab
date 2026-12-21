"""Read raw Sparkov CSV files into one tidy, time-ordered table."""

from pathlib import Path

import pandas as pd

# Raw name -> our name. Columns not listed (names, street, job...) are never read.
COLUMNS = {
    "trans_date_trans_time": "ts",
    "cc_num": "card",
    "category": "category",
    "amt": "amount",
    "lat": "home_lat",
    "long": "home_long",
    "merch_lat": "merch_lat",
    "merch_long": "merch_long",
    "dob": "dob",
    "trans_num": "txn_id",
    "is_fraud": "is_fraud",
}


def load_raw(paths: list[str | Path]) -> pd.DataFrame:
    missing = [str(p) for p in paths if not Path(p).exists()]
    if missing:
        raise FileNotFoundError(f"Missing raw data: {', '.join(missing)}. See README.md, step 3.")
    frames = [pd.read_csv(p, usecols=list(COLUMNS), dtype={"cc_num": str}) for p in paths]
    df = pd.concat(frames, ignore_index=True).rename(columns=COLUMNS)
    # unix_time is ignored on purpose: in Sparkov it is several years off the date text.
    df["ts"] = pd.to_datetime(df["ts"])
    df["dob"] = pd.to_datetime(df["dob"])
    # txn_id breaks ties, so the order is the same on every run.
    return df.sort_values(["ts", "txn_id"], ignore_index=True)
