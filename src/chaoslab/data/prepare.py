"""Raw CSV -> checked, split, feature-ready files.

    python -m chaoslab.data.prepare --config configs/sample.yaml
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from chaoslab.config import load_config
from chaoslab.data.load import load_raw
from chaoslab.data.split import time_split
from chaoslab.data.validate import clean
from chaoslab.features.card import CardHistory, build_features


def prepare(config_path: str | Path) -> dict:
    config = load_config(config_path)
    out = Path(config["processed_dir"])
    out.mkdir(parents=True, exist_ok=True)

    raw = load_raw(config["raw_files"])
    df, rejected = clean(raw)
    parts, cutoffs = time_split(df, config["split"])

    # History runs across the whole timeline: a card's past does not reset at a cut-off.
    # This is safe because each feature only ever looks backwards.
    features = build_features(df)
    table = pd.concat([df[["ts", "txn_id", "card", "is_fraud"]], features], axis=1)
    feature_parts, _ = time_split(table, config["split"])
    for block in ("train", "valid", "test"):
        feature_parts[block].to_parquet(out / f"{block}.parquet")
    # The stream block stays raw: live code has to build its own features.
    parts["stream"].to_parquet(out / "stream.parquet")
    # Everything before it is what the live platform would already know about each card.
    known = CardHistory()
    known.warm_up(df[df["ts"] < cutoffs["stream"]])
    (out / "cards.json").write_text(json.dumps(known.to_dict()))
    rejected.to_csv(out / "rejected.csv", index=False)

    report = {
        "rows": len(raw),
        "cards": int(df["card"].nunique()),
        "fraud_rate": round(float(df["is_fraud"].mean()), 6),
        "first_transaction": str(df["ts"].min()),
        "last_transaction": str(df["ts"].max()),
        "missing_values": int(raw.isna().sum().sum()),
        "rejected": {k: int(v) for k, v in rejected["reason"].value_counts().items()},
        "cutoffs": {k: str(v) for k, v in cutoffs.items()},
        "blocks": {
            k: {"rows": len(p), "fraud_rate": round(float(p["is_fraud"].mean()), 6)}
            for k, p in parts.items()
        },
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    print(json.dumps(prepare(parser.parse_args().config), indent=2))
