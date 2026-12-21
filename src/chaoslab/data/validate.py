"""Data checks. Bad rows are set aside with a reason, never silently fixed."""

import numpy as np
import pandas as pd


def clean(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (good rows, rejected rows with a `reason` column)."""
    # The first matching reason wins.
    checks = [
        ("missing_value", df.isna().any(axis=1)),
        ("invalid_amount", ~(np.isfinite(df["amount"]) & (df["amount"] > 0))),
        ("invalid_label", ~df["is_fraud"].isin([0, 1])),
        ("duplicate_id", df["txn_id"].duplicated(keep="first")),
    ]
    reason = np.select([mask for _, mask in checks], [name for name, _ in checks], default="")
    bad = reason != ""
    return df[~bad].reset_index(drop=True), df[bad].assign(reason=reason[bad])
