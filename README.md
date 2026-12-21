# ML Chaos Lab

A fraud detection platform that gets broken on purpose, to measure how well it detects,
diagnoses and repairs its own failures.

**Status: week 2 of 10.** Data checks, features, a model registry and a fraud API in Docker.
There is no streaming, fault injection or AI investigator yet.

The data is **simulated**: the Sparkov credit card dataset, not real bank transactions.

## Run it

You need Python 3.11 or newer. On a Mac, LightGBM also needs `brew install libomp`.

1. Install and test:

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   pytest
   ```

2. Try it on a small fake dataset (these scores mean nothing):

   ```bash
   python -m chaoslab.data.sample
   python -m chaoslab.data.prepare --config configs/sample.yaml
   python -m chaoslab.training.train --config configs/sample.yaml
   ```

3. Get the real dataset: download "Credit Card Transactions Fraud Detection Dataset"
   (`kartik2112/fraud-detection`) from Kaggle, and put `fraudTrain.csv` and `fraudTest.csv`
   in `data/raw/`.

4. Train on it:

   ```bash
   python -m chaoslab.data.prepare --config configs/real.yaml
   python -m chaoslab.training.train --config configs/real.yaml
   ```

5. Compare runs in a browser: `mlflow ui --backend-store-uri sqlite:///mlflow.db`

6. Start the API (needs Docker). Export the champion once, then use one command:

   ```bash
   python -m chaoslab.serving.export --config configs/real.yaml
   docker compose up --build -d --wait
   ```

   Try it at <http://localhost:8000/docs>. Stop it with `docker compose down`.

## How it works

| Step | File | What it does |
|---|---|---|
| Load | `data/load.py` | Joins the CSVs, sorts by time, never reads names or addresses |
| Check | `data/validate.py` | Sets bad rows aside with a reason |
| Split | `data/split.py` | Oldest 60% train, 15% validation, 10% test, newest 15% kept for streaming |
| Features | `features/card.py` | 12 features, using only each card's past |
| Train | `training/train.py` | Logistic regression against LightGBM; registers the winner |
| Export | `serving/export.py` | Copies the champion and card history out of MLflow for the API |
| Serve | `serving/scorer.py`, `serving/app.py` | Checks, scores and remembers each live transaction |
| Score | `training/metrics.py` | PR-AUC, and recall within a daily alert budget |

## Design decisions

- **Features are computed before a purchase joins the card's history.** Otherwise the model
  would see the current purchase as past behaviour. Tests rewrite the future and check that
  earlier features do not change.
- **Validation chooses, test reports.** The model and threshold are picked on validation data,
  so only the test block gives an honest score.
- **No accuracy score.** Fraud is rare, so predicting "never fraud" would look excellent.
- **A new model never replaces the champion by itself.** It waits as `candidate`. The
  promotion gate comes in week 7.

## Week 1 results

Sparkov: 1,852,394 transactions, 999 cards, 0.52% fraud, 1 Jan 2019 to 31 Dec 2020,
no missing values and no rejected rows.

| Block | Starts | Rows | Fraud rate |
|---|---|---|---|
| Train | 2019-01-01 | 1,111,436 | 0.58% |
| Validation | 2020-04-07 | 277,860 | 0.54% |
| Test | 2020-07-23 | 185,239 | 0.45% |
| Stream | 2020-10-03 | 277,859 | 0.33% |

| Model | Validation PR-AUC | Test PR-AUC |
|---|---|---|
| Logistic regression | 0.566 | not scored |
| LightGBM v1 | 0.979 | 0.971 |
| LightGBM v2 (champion) | 0.980 | 0.975 |

At its threshold, v2 caught 97.4% of test fraud with 17.1 alerts a day, and 65.2% of
alerts were real fraud. Random guessing would score a PR-AUC of about 0.005.

**Why so high?** The data is simulated and its fraud follows simple patterns: most of it happens
between 22:00 and 04:00, for unusually large amounts. Real fraud is much harder.

Leakage checks (validation PR-AUC):

| Check | PR-AUC |
|---|---|
| Labels shuffled (should be near chance) | 0.006 |
| Amount, category and hour only | 0.820 |
| No card history | 0.897 |
| All 12 features | 0.981 |

The last three rows use `min_child_weight=1.0`.

## Making training steady

The first LightGBM setup depended on luck. By default it allows leaves backed by almost no
evidence (`min_child_weight=0.001`), and with 0.5% fraud those leaves gave extreme scores.
Best validation PR-AUC over four random seeds:

| `min_child_weight` | Lowest | Highest | Trees |
|---|---|---|---|
| 0.001 (default) | 0.9705 | 0.9783 | 222-1000 |
| 5 (now used) | 0.9791 | 0.9801 | 380-567 |

The retrained model, `fraud-real` v2, was registered as `candidate` and then promoted to champion
by hand. It scores 0.980 on validation and 0.975 on test.
Test data was opened a second time to report this score, but the setting was chosen on validation.

## API decisions

- **Same feature code as training.** A test sends live transactions and checks that the scores
  equal the offline ones, which guards against training/serving mismatch.
- **Card history is loaded at startup.** Otherwise every card would look brand new after a restart.
  Purchases scored since startup are still lost on a restart; Redis fixes that in week 3.
- **Retries are safe.** Sending the same `txn_id` again returns the first answer and counts once.
- **Late transactions are refused (409)**, since they would corrupt the card's time windows.
