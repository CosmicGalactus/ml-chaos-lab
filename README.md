# ML Chaos Lab

A fraud detection platform that gets broken on purpose, to measure how well it detects,
diagnoses and repairs its own failures.

**Status: week 3 of 10.** A live stream of transactions is scored continuously through Kafka,
Redis and PostgreSQL. There is no monitoring, fault injection or AI investigator yet.

The data is **simulated**: the Sparkov credit card dataset, not real bank transactions.

## Run it

You need Python 3.11 or newer. On a Mac, LightGBM also needs `brew install libomp`.

1. Install and test:

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"
   docker compose up -d --wait redis postgres redpanda
   pytest
   ```

   Without Docker, leave out the `docker compose` line. The tests that need those services are then
   skipped.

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

6. Start the whole platform (give Docker about 3 GB of memory):

   ```bash
   python -m chaoslab.serving.export --config configs/real.yaml
   docker compose up --build -d --wait
   ```

   The newest 15% of the data now arrives as if it were happening live, one simulated day per
   minute. All 90 days take an hour and a half. For a day every six seconds, put
   `REPLAY_SPEED=14400` in front of the second command.

7. Watch the predictions arrive:

   ```bash
   docker compose logs -f worker replay
   docker compose exec postgres psql -U chaoslab -c "SELECT event_time, card, score, alert FROM predictions ORDER BY event_time DESC LIMIT 5"
   ```

   You can also ask for a single score at <http://localhost:8000/docs>.

8. Stop it with `docker compose down`. The next start continues where it stopped. To erase the
   stream and all predictions and begin again, use `docker compose down -v`. You need this after
   changing the data, and the worker refuses to start until you do.

## How it works

```
held-back data -> replay -> Kafka -> worker -> PostgreSQL (predictions, rejected events)
                                       |
                                     Redis (card history) -> API (only reads)
```

Kafka here means Redpanda, a lighter server that speaks the same protocol.

| Step | File | What it does |
|---|---|---|
| Load | `data/load.py` | Joins the CSVs, sorts by time, never reads names or addresses |
| Check | `data/validate.py` | Sets bad rows aside with a reason |
| Split | `data/split.py` | Oldest 60% train, 15% validation, 10% test, newest 15% kept for streaming |
| Features | `features/card.py` | 12 features, using only each card's past |
| Train | `training/train.py` | Logistic regression against LightGBM; registers the winner |
| Export | `serving/export.py` | Copies the champion model out of MLflow for the worker and the API |
| Replay | `replay/transactions.py` | Sends the held-back purchases to Kafka in simulated time, without labels |
| Stream | `serving/worker.py` | Scores every purchase in Kafka and updates the card's history |
| Store | `serving/card_store.py`, `serving/database.py` | Card history in Redis, predictions in PostgreSQL |
| Serve | `serving/app.py` | Scores one purchase on request, without changing anything |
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

## Streaming decisions

- **Same feature code everywhere.** Training, the worker and the API share one implementation,
  and tests check that live features equal the offline ones. This guards against
  training/serving mismatch.
- **A crash neither loses nor repeats a prediction.** Kafka can deliver a message twice, and one
  transaction cannot cover both PostgreSQL and Redis. So the worker saves predictions first, then
  the card histories *and* its position in Kafka in a single atomic Redis write. After a crash it
  continues from that position. If it repeats a batch, the histories are still unchanged, so it
  computes the same answer and the rows already stored stay as they are.
- **Only the worker changes card history.** All purchases on one card go to one Kafka partition,
  and one worker reads it, so they are handled in order without locks. Every save also checks
  that nobody else has moved the position, so a worker that was paused and replaced cannot
  overwrite newer history. The API only reads, which makes retries safe.
- **A bad event never stops the stream.** Broken or out-of-order events go to `rejected_events`
  with the reason and the original bytes. One known gap: a purchase dated far in the future is
  still accepted, and later ones on that card are then set aside as out of order.
- **Any other failure stops the worker on purpose.** Docker restarts it, and it recovers the same
  way every time. There is no separate, rarely tested code path for errors.
- **Kafka writes to disk before it confirms.** By default Redpanda confirms first. Killing it three
  times lost 19 to 48 confirmed messages each time; with this setting it lost none.

## Week 3 results

At normal speed predictions arrive continuously. Half are stored within 0.13 seconds of the
purchase entering Kafka, and 99% within 0.24 seconds, once the worker has started.

### Crash test

The 277,859 held-back purchases were replayed in under two minutes, and every part was killed
with `kill -9` while it was busy. Pauses were measured by counting stored predictions several
times a second. This is one run on a laptop.

| Killed | Longest pause in predictions |
|---|---|
| Worker (twice) | 2.2 s and 2.0 s |
| Redis | 2.3 s |
| PostgreSQL | 1.6 s |
| Redpanda | 1.8 s |
| Replay | 3.0 s |

Afterwards, everything stored was compared with the offline pipeline:

| Check | Result |
|---|---|
| Predictions missing or stored twice | 0 of 277,859 |
| Feature values that differ by more than rounding | 0 of 3,056,449 |
| Largest score difference | 7e-18, which is rounding |
| Final card histories that differ | 0 of 999 |

An earlier run found two real problems, both fixed since:

- **A restarted worker sat idle.** Kafka waits 45 seconds before it believes a silent worker is
  gone. Workers now keep a fixed name, so a restarted one gets its work back at once.
- **Redpanda lost messages it had confirmed.** It now writes to disk first.

One worker scores 7,000 to 8,000 purchases a second on this laptop. More can share the cards, up to
three: `docker compose up -d --scale worker=3`. In a test with three, one was killed and another
removed for good. The others took over its cards after 12 seconds, and the results were again
identical, even though Redis and PostgreSQL had been emptied first and were rebuilt from Kafka.

The worker also got 50,000 extreme, repeated and damaged purchases. None stopped it, and every one
was scored, set aside or ignored as a repeat.

## Security

This is a demo for one laptop, not a production system.

- **Only this computer can connect.** Every port is bound to 127.0.0.1. That is why the API has no
  login and Kafka and Redis have no password. Add both, and encryption, before exposing any of it.
- **The app containers have few rights.** They run as a normal user with a read-only file system.
- **Only load models you trained yourself.** The model file is read with joblib, which can run
  code hidden inside a file.
- **Card numbers are stored as they are.** That is fine only because they are simulated. Real ones
  would have to be replaced with tokens.
- **GitHub Actions** are pinned to exact commits and can only read the repository.
