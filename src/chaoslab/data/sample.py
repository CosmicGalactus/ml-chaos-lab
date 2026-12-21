"""Write a small FAKE dataset in Sparkov's format, for tests and CI.

The fraud pattern is planted (late-night bursts of large online purchases), so scores
on this data only show that the pipeline runs. Never quote them.

    python -m chaoslab.data.sample
"""

from pathlib import Path

import numpy as np
import pandas as pd

CATEGORIES = ["grocery_pos", "gas_transport", "food_dining", "travel", "shopping_net", "misc_net"]


def write_sample(path: str | Path, n_cards: int = 100, days: int = 120, seed: int = 7) -> None:
    rng = np.random.default_rng(seed)
    start, rows = pd.Timestamp("2019-01-01"), []
    for c in range(n_cards):
        lat, long = rng.uniform(12, 30), rng.uniform(72, 88)
        dob = pd.Timestamp("1950-01-01") + pd.Timedelta(days=int(rng.integers(0, 18_000)))

        home = {"cc_num": str(4 * 10**15 + c), "lat": lat, "long": long, "dob": dob.date()}

        def buy(when, amount, category, spread, fraud, home=home):
            rows.append({
                **home,
                "trans_date_trans_time": when.floor("s"),
                "category": category, "amt": round(float(amount), 2),
                "merch_lat": home["lat"] + rng.normal(0, spread),
                "merch_long": home["long"] + rng.normal(0, spread), "is_fraud": fraud,
            })

        for day in range(days):
            for _ in range(rng.poisson(2)):
                when = start + pd.Timedelta(days=day, hours=float(rng.normal(14, 4) % 24))
                buy(when, rng.lognormal(3.3, 0.9), rng.choice(CATEGORIES), 0.4, 0)
        for _ in range(rng.poisson(days / 100)):
            when = start + pd.Timedelta(days=int(rng.integers(1, days)), hours=float(rng.uniform(0, 4)))
            for _ in range(rng.integers(2, 6)):
                category = rng.choice(["shopping_net", "misc_net", "travel"])
                buy(when, rng.lognormal(5.2, 0.8), category, 0.6, 1)
                when += pd.Timedelta(minutes=float(rng.uniform(1, 25)))

    df = pd.DataFrame(rows)
    df["trans_num"] = [f"{i:032x}" for i in range(len(df))]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path)


if __name__ == "__main__":
    write_sample("data/raw/sample.csv")
    print("Wrote data/raw/sample.csv (fake data)")
