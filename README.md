# ML Chaos Lab

A fraud detection platform that gets broken on purpose, to measure how well it detects,
diagnoses and repairs its own failures.

**Status: week 8 of 10.** A live stream of transactions is scored continuously, and a dashboard shows
whether the model still works. It runs with Docker Compose or on a small Kubernetes cluster. Three
faults can be injected on purpose, and the platform recovers from each of them without help. Simple
rules find the cause. An AI investigator can do that as well, but it has not been measured with a real model
yet, because that costs money.

![The dashboard after a drift: the incident, and the number of alerts before and after the new model](docs/dashboard.png)

The data is **simulated**: the Sparkov credit card dataset, not real bank transactions.

## Run it

You need Python 3.12 or newer and Docker 28 or newer. On a Mac, LightGBM also needs
`brew install libomp`.

1. Install and test:

   ```bash
   python3.13 -m venv .venv
   source .venv/bin/activate
   pip install -c requirements-serving.txt -e ".[dev]"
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

5. Compare runs in a browser:
   `MLFLOW_DISABLE_TELEMETRY=true mlflow ui --backend-store-uri sqlite:///mlflow.db`

6. Start the whole platform (give Docker about 3 GB of memory and 10 GB of disk space):

   ```bash
   python -m chaoslab.serving.export --config configs/real.yaml
   docker compose up --build -d --wait
   ```

   The first command copies the champion out of MLflow. Repeat it whenever you change to other data: the
   platform refuses to start with a model that was exported for another dataset.

   The newest 15% of the data now arrives as if it were happening live, one simulated day per
   minute. All 90 days, and the last labels a week later, take about 97 minutes. For a day every
   twelve seconds, put `REPLAY_SPEED=7200` in front of the second command. Faster also works, but
   then, or if the computer is very busy, the one-day numbers on the dashboard skip some purchases.

7. Open the dashboard at <http://localhost:3000>. The live PR-AUC appears after about eight
   simulated days, because each label arrives a week after its purchase. The (i) next to every
   title explains the number.

   You can also watch the predictions themselves:

   ```bash
   docker compose logs -f worker replay
   docker compose exec postgres psql -U chaoslab -c "SELECT event_time, card, score, alert FROM predictions ORDER BY event_time DESC LIMIT 5"
   ```

   Or ask for a single score at <http://localhost:8000/docs>.

8. Try a new model on the running platform:

   ```bash
   python -m chaoslab.training.train --config configs/real.yaml --shuffle-labels
   python -m chaoslab.serving.release canary
   ```

   `--shuffle-labels` makes a useless model on purpose. After one or two simulated days, the platform
   notices that and removes it by itself. Without `--shuffle-labels`, you get a normal model, and
   `release promote N` makes it the champion. The second command prints the number to put in place of
   `N`. To stop a version yourself, whatever it is doing:

   ```bash
   python -m chaoslab.serving.release rollback N
   ```

   `release status` shows what runs and what ran before.

9. Stop it with `docker compose down`. The next start continues where it stopped. After a restart of the
   computer, everything comes back by itself except the replay. `docker compose start replay` lets it go on.

   To erase the stream and all predictions and begin again, use `docker compose down -v`. You need this
   after changing the data, and the worker refuses to start until you do.

   If you ran an older version of this project, do it once as well. The network, the tables of the
   database and the limits in Kafka have changed, and none of them changes in a platform that exists. Then
   repeat step 6, because the exported model has changed as well.

### On Kubernetes

The same platform can run on a small cluster on your computer. You need `k3d` and `kubectl` (on a Mac:
`brew install k3d kubectl`). Do steps 1 to 5 and the export of step 6, then:

```bash
deploy/k3d.sh
```

The dashboard, the API and the release commands work as described above. The script can also take over
from a platform that runs with Compose, in the middle of the stream. Run it again after changing the
code.

To see what a program says:

```bash
KUBECONFIG=.k3d/kubeconfig kubectl -n chaoslab logs -f worker-0
```

Deleting the cluster loses only the graphs. Always do that first, before you stop the platform
(`docker compose down`) or go back to Compose (`docker compose up --build -d --wait`):

```bash
k3d cluster delete chaoslab
```

### Break it on purpose, and watch it recover

1. Open a second terminal, and leave this running there. It trains a new model whenever the platform
   asks for one:

   ```bash
   python -m chaoslab.training.retrain --watch
   ```

2. While the platform runs, one command injects a fault. Type it in the folder from which you started the
   platform:

   ```bash
   python -m chaoslab.chaos.inject experiments/faults/broken_schema.yaml --now
   ```

   | Config file | What happens | What the platform does |
   |---|---|---|
   | `bad_model.yaml` | A model trained on shuffled labels goes on trial | Rolls it back |
   | `broken_schema.yaml` | The amount is missing or has another name | Sets the purchases aside, and answers them with simple rules |
   | `data_drift.yaml` | Amounts rise, and one kind of shop becomes popular, for 4 days | Wants to train again, but it is over before there are labels. So nothing changes |
   | `long_drift.yaml` | The same for 30 days | Trains, tests and releases a new model about two weeks later |

3. See what it noticed, what it did and whether that helped. The dashboard shows the same:

   ```bash
   python -m chaoslab.recovery.incidents
   ```

4. Compare that with the truth, which only the injector knows:

   ```bash
   python -m chaoslab.chaos.results
   ```

If an incident says "needs a human", the platform has found no remedy, or its remedy did not help. Then you
can roll back a version as in step 8 above, or tell it what to do:

```bash
python -m chaoslab.recovery.incidents decide 3 "use simple rules"
```

To see what happens without help, set `AUTOMATIC_RECOVERY=off` in `deploy/platform.env` and start the
platform. It then only writes down what is wrong.

Each config file sets the strength (`low`, `medium` or `high`), the start, the duration and a random seed.
The command stays until the fault is over, and then counts how many of the planned purchases really
arrived changed, or how many the bad model scored. If you close it, `--continue` goes on and `--stop`
ends the fault.

For an experiment that can be repeated exactly, erase the old data (`docker compose down -v`), start the
platform and leave out `--now`. The fault then begins on the day in the file, whenever you typed the
command.

It writes what it did to `experiments/log.jsonl`. That log holds the answers, and so do MLflow and
`experiments/active/fault.json`. So nobody who looks for the cause may read them.

### Let an AI investigate

An AI can look for the cause of each incident as well, with tools that can only read. To see how that works
without paying, leave the stand-in running in another terminal while you inject faults:

```bash
python -m chaoslab.investigator.investigate --watch --stand-in
```

The stand-in is no AI. It always takes the same looks and follows a few fixed rules. For the real one, you
need an account for the Claude API, which charges for every request:

```bash
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
AI_LIMIT_DOLLARS=5 python -m chaoslab.investigator.investigate --watch
```

Without `AI_LIMIT_DOLLARS`, nothing is ever sent. The program adds up what it has spent in
`experiments/ai_costs.jsonl`, and sends no request that could go over the limit.

By default, the answers are only stored, and the simple rules decide. To let the recovery program act on the
answers, set `DIAGNOSIS=ai` in `deploy/platform.env` and start the platform again.

To compare the AI with the rules on the stored incidents in `experiments/incidents`, without the platform:

```bash
python -m chaoslab.investigator.compare run --stand-in
```

### Retraining with Prefect

The retraining can also run in [Prefect](https://www.prefect.io), which tries failed steps again and keeps a
history of all runs. `flows/retrain.py` says how.

## How it works

```
replay -- purchases -------------> Kafka -> worker -> PostgreSQL -> monitor -> Prometheus -> Grafana
       -- labels, 7 days later --> Kafka ------------------------------^

release command -> PostgreSQL (release log and models) -> worker and API
worker <-> Redis (card history) -> API (only reads)

monitor -> PostgreSQL (its numbers) -> recovery -> release log: roll back
                                                -> worker: use the simple rules
                                                -> training on this computer -> gate -> release log
incident -> investigator on this computer <-> AI model
                                          -> PostgreSQL (its answer) -> recovery, if it should listen
```

Kafka here means Redpanda, a lighter server that speaks the same protocol.

| Step | File | What it does |
|---|---|---|
| Load | `data/load.py` | Joins the CSVs, sorts by time, never reads names or addresses |
| Check | `data/validate.py` | Sets bad rows aside with a reason |
| Split | `data/split.py` | Oldest 60% train, 15% validation, 10% test, newest 15% kept for streaming |
| Features | `features/card.py` | 12 features, using only each card's past |
| Train | `training/train.py` | Logistic regression against LightGBM; registers the winner |
| Export | `serving/export.py` | Copies a model out of MLflow into one file, with examples to test it |
| Release | `serving/release.py`, `serving/releases.py` | Decides which versions answer: canary, promote, rollback |
| Route | `serving/router.py` | Lets both versions score during a trial, and picks whose answer counts |
| Replay | `replay/transactions.py` | Sends the held-back purchases to Kafka in simulated time, and each label 7 days later |
| Stream | `serving/worker.py` | Scores every purchase in Kafka and updates the card's history |
| Store | `serving/card_store.py`, `serving/database.py` | Card history in Redis, predictions and labels in PostgreSQL |
| Serve | `serving/app.py` | Scores one purchase on request, or returns the answer it already got in the stream |
| Score | `training/metrics.py` | PR-AUC, and recall within a daily alert budget |
| Monitor | `monitoring/monitor.py`, `monitoring/drift.py` | Measures live accuracy and drift for Prometheus |
| Decide | `recovery/rules.py`, `recovery/policy.py` | Finds the cause of an alarm, and says what may be done without asking |
| Recover | `recovery/recover.py`, `recovery/incidents.py` | Opens an incident, acts, checks whether it helped, and closes it |
| Investigate | `investigator/investigate.py`, `investigator/tools.py`, `investigator/case.py` | Lets an AI look for the cause, with tools that can only read |
| Doubt | `investigator/answer.py`, `investigator/purse.py` | Checks the answer of the AI, and what it costs |
| Compete | `investigator/compare.py` | Lets the rules and the AI judge the same stored incidents |
| Bridge | `serving/fallback.py` | Simple rules for purchases that no model can score |
| Retrain | `training/retrain.py`, `training/gate.py`, `flows/retrain.py` | Learns from the newest labels, and tests the new model against the champion |
| Break | `chaos/faults.py`, `chaos/inject.py`, `chaos/verify.py` | Injects faults from config files, and checks that they arrived |
| Compare | `chaos/results.py` | Compares what the platform found with what was injected |
| Run and show | `deploy/` | Kubernetes files and their start script, a drill, Prometheus settings, the Grafana dashboard |

## Design decisions

- **Features are computed before a purchase joins the card's history.** Otherwise the model
  would see the current purchase as past behaviour. Tests rewrite the future and check that
  earlier features do not change.
- **Validation chooses, test reports.** The model and threshold are picked on validation data,
  so only the test block gives an honest score.
- **No accuracy score.** Fraud is rare, so predicting "never fraud" would look excellent.
- **Training alone never replaces the champion.** A new model waits as `candidate`. Only after drift may a
  retrained one take over by itself, and only if it passes the gate (see "Recovery decisions").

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
  computes the same features. Purchases that already have an answer keep it, even if another model
  runs by now.
- **Only the worker changes card history.** All purchases on one card go to one Kafka partition,
  and one worker reads it, so they are handled in order without locks. Every save also checks
  that nobody else has moved the position, so a worker that was paused and replaced cannot
  overwrite newer history. The API only reads, which makes retries safe.
- **A bad event never stops the stream.** Broken or out-of-order purchases go to `rejected_events`
  with the reason and the original bytes. So do purchases from the future, because every later one
  on that card would look out of order. This check needs the time that the replay writes on its
  messages, so a purchase from another sender passes it. A broken label is only logged, and stays in Kafka.
- **Nor does a single oversized one.** A message of 33 KB can unpack to a gigabyte. Kafka here takes at most
  100 KB at once, and a message that is still too large to unpack is left out. One card can have at most
  10,000 purchases a day, because each new one looks at all of them. The busiest real card has 36.
- **A gap does stop the worker.** Every message has a number. If one is missing, purchases may be lost, and
  nobody should find that out weeks later. Kafka can also send several messages as one unit, and that leaves
  such gaps too. Nothing here uses it, so it is switched off.
- **Any other failure stops the worker on purpose.** Docker restarts it, and it recovers the same
  way every time. There is no separate, rarely tested code path for errors.
- **Kafka writes to disk before it confirms.** The Redpanda image comes with two shortcuts for
  development, and both are off here. It confirms messages before writing them: killing it three
  times lost 19 to 48 confirmed messages each time, and now loses none. And it never flushes the
  disk, which matters when the whole computer goes down: 300 confirmed messages now cause 327
  flushes instead of 0. A real power cut was not tested.

## Week 3 results

At normal speed predictions arrive continuously. Half are stored within 0.13 seconds of the
purchase being sent, and 99% within 0.24 seconds, once the worker has started.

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

One worker scores 7,000 to 11,000 purchases a second, depending on what else the laptop is doing.
More can share the cards, up to three: `docker compose up -d --scale worker=3`. In a test with three, one was killed and another
removed for good. The others took over its cards after 12 seconds, and the results were again
identical, even though Redis and PostgreSQL had been emptied first and were rebuilt from Kafka. (That
was before models could be replaced; see the limits under "Release decisions".)

The worker also got 50,000 extreme, repeated and damaged purchases. None stopped it, and every one
was scored, set aside or ignored as a repeat.

## Monitoring decisions

- **The same accuracy everywhere.** The monitor uses the training code's `evaluate` function on live
  purchases, and a test checks that a whole stream gives the same result live and offline.
- **Labels arrive a week late, as in real life.** A purchase never carries its label. So live
  accuracy is always a week old, and drift is the early warning in between.
- **The replay sets the clock.** It writes its simulated time on every message. So the clock keeps
  running when the worker or the labels fall behind, and wrongly dated purchases cannot touch it.
  The mark is no proof, because any other sender could copy it. So the clock goes by the second newest
  message among the partitions, and a single false one changes nothing.
- **A wrong time is caught at once.** If all purchase times are five hours off, no drift number
  moves, and the accuracy only falls a week later. So each message's own time is compared with the
  time at which it was sent, and the model's input `hour` with the purchase's time.
- **Rather no number than a misleading one.** PR-AUC covers 7 days, and only shows once 20 frauds
  are labelled. Over a single day it swung between 0.39 and 1.00 although nothing was wrong. When
  the replay, the labels, the worker or the database stop, the numbers disappear instead of
  freezing. After a break, the monitor first reads all waiting labels, and only then measures.
- **Missed frauds count as missed.** A purchase that was set aside has no score, so PR-AUC cannot
  see it. "Frauds caught" includes its fraud, and the dashboard counts such purchases, as well as
  labels that are overdue or carry a wrong time.
- **The last label wins.** Banks correct their mistakes. The dashboard counts corrections, because
  many at once mean that something is wrong with the labels.
- **A busier hour is not drift.** What people buy depends on the hour, so a sudden rush at noon
  would look like drift. Every hour of the day therefore keeps its usual weight. Scores are only
  compared with those of the same model version, because a new one differs even when it is good.
- **Drift looks closely at the highest amounts**, where most fraud is. With ten equal groups alone,
  cutting off all amounts at 137 went unnoticed, although it would push PR-AUC over the whole stream from 0.97 down to 0.23.
- **Drift is measured with PSI, in a few lines of our own.** The current release of Evidently
  (0.7.23) does not run with pandas 3. Compared once with an older pandas, both gave the same
  result for merchant categories. For amounts that had risen by half, ours gave 0.24 and
  Evidently 0.02: it uses bins of equal width, and a few huge amounts stretch them.

## Release decisions

- **A release is one row in PostgreSQL.** The newest row of the table `releases` names the champion,
  the version on trial (the canary) and its share. Nothing is restarted, so a rollback does not
  wait for a program to load.
- **All workers change at the same moment.** A worker reads the release in the same transaction that
  stores its answers, and holds a shared lock. A release waits for those transactions, and the next
  ones wait for it. So once a rollback returns, the bad version cannot store another answer. This
  even holds for a worker that froze in the middle of a batch: PostgreSQL ends it after 10 seconds.
  (Not if it freezes while receiving a model much larger than the 1.6 MB used here.)
- **Rollback names the bad version.** `rollback 3` can be run twice, too early, or by two people at
  once without harm. "One step back" would hit the healthy model if version 3 never arrived. If the
  champion is rolled back, the last good one takes over, or the one named with `--to`. Naming a version
  there also means that it counts as good again.
- **MLflow proposes, the release log decides.** The alias `candidate` says what to try next. After a
  release, `champion` follows what really runs. Aliases alone have no history and no share, and a
  rollback must work even when MLflow does not.
- **Both versions score every purchase during a trial, but the new one only answers 10%.** Judged on
  its 10% alone, a new version would see about 8 frauds a week, too few for any verdict. The share
  limits the harm, not the evidence.
- **A trial splits by purchase, not by card.** Fraud comes in bursts on one card. Split by card, a
  blind new version would miss whole bursts.
- **The first warning needs no labels.** It is the agreement on alerts: of all purchases that either
  version flags, how many do both flag? Low means different, not worse. The verdict comes a week
  later, when labels show the PR-AUC of both versions on the same purchases. The dashboard shows it for
  the newest trial only.
- **A broken new version cannot stop the stream.** If it cannot be opened, raises an error or gives
  impossible scores, the champion answers, and the failure is counted. It cannot be promoted then.
- **No canary tools for Kubernetes.** Those split web requests. Kafka hands out whole partitions, so
  the smallest share would be a third of all cards.

Known limits:

- Both versions run in one process. One that crashes Python itself, uses up the memory or needs more
  than 10 seconds for a batch would stop the worker until someone rolls back. The rollback does not
  need the worker.
- The API's answers are not stored. A request that began just before a rollback can still return the
  old version's answer.
- The API knows a card's purchases only as far as the worker has read them. If the worker is behind, the
  API's scores miss the newest ones.
- If only PostgreSQL's data is lost, the worker refuses to start until Redis is emptied as well, and says
  how. Then it scores all purchases in Kafka again. The release log is gone, so the exported champion
  answers them.

## Kubernetes decisions

- **Code is a rollout, a model is data.** Kubernetes replaces our programs when the code changes, and
  the start script goes back if the new version is refused or does not start. A new model is only a row
  in the release log. So a rollback of the model takes seconds, needs no new pod, and works the same
  under Compose.
- **The databases stay outside the cluster**, as in many companies. Compose and Kubernetes share one set
  of data and one release log, so a version that was rolled back cannot return by switching between
  them. The cluster itself holds nothing worth keeping, except the graphs in Prometheus.
- **A hanging program is restarted.** Compose only restarts programs that stop. Kubernetes also asks the
  worker, the monitor and the recovery program for their metrics, which fail when the main loop has stood still for a minute.
  For the worker, that makes about 90 seconds until the restart (calculated, not measured).
- **The worker is a StatefulSet, although it stores nothing.** Its name stays the same, so Kafka gives a
  restarted worker its cards back at once. A Deployment would give it a new name each time, and Kafka
  would wait ten seconds for the old one.
- **Restarts are quick.** Kubernetes normally waits longer after every crash, up to five minutes. Our
  programs stop on purpose when something fails, so the limit is two seconds here.
- **Pods have few rights:** a normal user, a read-only file system and no access to Kubernetes itself.
  The node is a privileged container, because Kubernetes inside Docker needs that.

## Recovery decisions

- **Four steps, kept apart.** An alarm says that a number is outside its limits. The diagnosis names the
  cause and an action. The policy says whether that may be done without asking. The check looks whether it
  helped. In week 8, an AI replaces the second step and nothing else, so both can be compared on the same
  incidents.
- **The limits were measured before the rules were written**, on days without a fault and on faults with the
  seeds 1 and 2. The seeds 3 to 5 stay untouched for the final experiments.

  | Alarm | Limit | Without a fault | Under a fault |
  |---|---|---|---|
  | Purchases are broken | 2% of the last 12 hours, and at least 10 | 0 | 5% or more |
  | The version on trial looks bad | Agreement on alerts below 30% after 30 flagged purchases, below 55% after 60. Or it fails to score, or is worse by 0.05 once there are labels | never below 37% / 57% | useless model: never above 23% / 15% |
  | The inputs have moved | PSI above 0.06 for amount, category, distance, or amount against the card's average | up to 0.03 | above 0.08 after a day, even if weak |
  | Frauds are missed | The champion catches 10 points less than in its test | up to 8 points | calls a human, because the cause is unknown |

  None of them reacts to more purchases alone.
- **One action for each incident, then patience.** An incident stays open until its alarm has been silent for
  a whole simulated day. Only then can the same alarm lead to another action. Another bad version is another
  incident, so it is stopped at once.
- **It checks, and it takes no credit for luck.** After a rollback, the version must be gone, and the
  rollback must be its own. A new model that raises more than four times as many alerts as in its test is taken back
  (healthy days reach three times). If a remedy does not help in time, or stops helping, a human is called.
- **The policy trusts nobody.** An action must fit the cause, and the numbers given as evidence must really
  have been measured. Only a version on trial may be rolled back without asking, never a champion that the
  platform did not put there itself.
- **A missing number is not good news.** It opens no incident, but it also closes none and switches nothing
  off.
- **The open incident is the switch for the simple rules.** The worker looks for it in the transaction in
  which it stores its answers. So there is no second switch that could say something else.
- **The simple rules are an emergency, not a model.** One flags every card that had an alert in the last
  day, because fraud comes in bursts. The other flags the kinds of shops and hours with the most fraud in
  the training data. The purchases stay set aside, so that someone can still repair them.
- **Often the right answer to drift is to wait.** Labels take a week. If the inputs are normal again before
  that, nothing is trained. The decision is written down at once, the action comes later.
- **The gate asks for proof.** The new model learns from the purchases up to the 30th fraud after the alarm, and
  both models are judged on the 50 frauds after those, which neither has seen. The new one must be better by
  0.02 (PR-AUC), and in 95% of 300 random draws of the cards, so that one lucky burst does not count. It must
  also score 100 purchases within 50 ms.
- **Why 0.02?** On healthy days, where nothing can be gained, the best of 7 retrained models was better by
  0.004. Under drift, the worst of 12 was better by 0.049.
- **Its alert limit counts only false alerts.** With a budget for all alerts, a wave of frauds during the
  test used it up, and the limit ended so high that only 22% of later frauds were caught.
- **A new model brings its own picture of normal.** Otherwise the drift alarm would never stop. When a long
  drift ends, the old kind of purchase is what looks strange, and a new incident begins.
- **A retrained model never becomes the one that a fresh platform starts with.** That one begins on the first
  day of the stream, so it would know the future.
- **Everything can be repeated.** What was decided is stored before it is done, and each action can run twice
  without harm. So the recovery program and the training can be killed at any moment.
- **Training runs outside of the platform,** because it needs MLflow and all the old purchases. The recovery
  program needs PostgreSQL and nothing else: no files, and no rights in Kubernetes.

Known limits:

- The simple rules look better here than they would at a bank, which blocks a card after the first alert.
  Then the first rule would find less.
- A version that is only slightly worse is found late or not at all. With 90% of its labels shuffled, it was
  found in 95% of the cases, after two and a half days.
- After a long drift, the retrained model stays, although the old champion would be better again. In the run
  below, it caught 88 to 90% of the frauds from then on, and the old one would have caught 96 to 99%. The next
  retraining does not help: the gate compares how well two models rank the purchases, and there they are
  almost equal. The difference comes from the alert limit.
- Two faults at the same time were only tried with made-up numbers, not on the running platform.
- "Call a human" is a line in the log and a red number on the dashboard. Nobody's phone rings.

## Investigator decisions

- **The AI recommends, ordinary code decides.** It never gets access to Kubernetes, the database or the model
  registry. It can ask for five kinds of information and gives one answer in a fixed form: a cause, an
  action, a confidence and its evidence.
- **Evidence must be real.** Every result of a tool has a name, such as `compare_models:2`. For each number, the
  answer must say from which result it comes. If a single one was not in that result, a human decides.
- **True evidence is not enough.** The numbers must also raise the alarm that goes with the cause. Nobody may
  retrain when the inputs have not moved, and only a version on trial can be rolled back.
- **A human decides** when the AI is less than 70% sure, when it names numbers that speak against its cause, and
  when it does not answer within two minutes. The 70% are a first guess. A model's confidence is not a
  probability, so the limit has to come from measured answers.
- **An incident is frozen at its alarm.** The AI sees the ten days before it and nothing that came later. So the same
  incident can be stored in a file and investigated again, and the rules and the AI judge exactly the same.
- **It cannot look up the answer.** The log of the injected faults, the test score of a new version and the
  diagnosis of the rules are not in there.
- **It competes without risk.** As long as the rules decide, its answers are only stored.
- **A slow AI blocks nothing.** It runs as a program of its own. The recovery program goes on with other incidents
  while it waits.
- **No key in the platform.** The investigator runs on this computer, like the training. So there is no secret in a
  container, in Kubernetes or in this repository.
- **Money has a limit that fails safe.** Before each request, the most that it could cost is written down as spent,
  and corrected when the answer is there. So the limit holds even if the program dies in the middle, or two of
  them run at once. A request that could go over it is not sent.
- **A loop of our own, no framework.** Ask, run the tools, send the results back, at most eight times. That is about
  sixty lines, and every step is stored.

Known limits:

- The AI can only act where the alarms of the rules are raised as well. It could name a cause earlier than they do,
  but it would not be allowed to act on that yet.
- Only incidents that the rules have opened are stored. So the comparison says nothing about faults that no
  alarm notices, and that favours the rules.

## Fault decisions

- **Faults come from outside, like real ones.** The replay changes the purchases before it sends them.
  A bad model takes the normal way of any release. The platform's own code has no fault mode.
- **The same config gives the same experiment.** A fault begins on a fixed day of the stream, and whether a
  purchase is hit depends only on the seed and its id. The replay can crash in the middle, and a bad
  model is trained once and then used again. Its release is the one thing that is not exact to the
  purchase: in a test it came two simulated minutes after the planned time. How the platform copes also
  depends on its champion, so the log names that as well.
- **The platform cannot peek.** Nothing about the fault appears in its logs, its database or the messages
  in Kafka. Otherwise the AI investigator could look up the answer in week 8. One thing would give a bad
  model away: every version is stored with its test score. The investigator will not get to see it,
  because the fault stands for a model that looked fine before its release.
- **It checks that the fault really happened.** At the end, the purchases in PostgreSQL are compared with
  what the config says. If none arrived changed, for example because the replay looks into another folder,
  the command says so. For a bad model it counts what the model scored. Without this, the log could claim
  an experiment that never took place.
- **It cleans up after itself.** The command can be killed at any moment and another one can go on. A new
  fault is refused while the bad model of an earlier one still runs.
- **One fault at a time**, because two would have two causes. Two commands typed at the same moment take
  turns, and the second one is refused.
- **An old fault cannot strike again.** After the data is erased, the same simulated days come again. So a
  fault only counts for the stream it was made for, and a command that still waits for it gives up.
- **The strengths were measured, not guessed.** The model hardly notices mixed-up labels: with 75% of them
  shuffled, PR-AUC only fell from 0.98 to 0.92. That is why "low" already means 90%.

## Week 8 results

**The AI has not been measured yet,** because every request to a real model costs money. What is there: the
investigator, its checks, 18 stored incidents, and the comparison that is waiting for it.

The incidents come from the running platform on the real data: all three faults in three strengths, with the
seeds 1 and 2, one simulated day in twelve seconds. The rules name the right cause and the right action for all
18. That is no surprise. Their limits were chosen on faults with these two seeds, and each of their alarms has
exactly one meaning so far. It gets interesting in week 9, when several faults raise the same alarm.

The stand-in ran through all of them as well. It is no AI, so its answers count for nothing. It only shows that
the tools, the checks and the comparison work. With `DIAGNOSIS=ai`, the running platform waited for its answer to
a broken schema and then let the simple rules help, as it would do for a real model. While it waits, broken
purchases get no answer. At normal speed, every second of thinking is 24 simulated minutes.

A real investigation would cost about 5 to 10 cents with Claude Opus 5.6. This is an estimate from the length of
the texts, not a measurement.

**What a review found before this was finished:** ten problems, all fixed and with tests. With two programs at
once or after a lost connection, the spending limit would not have held. A case could contain a round that was
measured after the alarm. And an answer could pass every check and still leave a bad version on trial.

## Week 7 results

All three faults recovered without help. Four of them ran one after the other in one replay of the real data
at normal speed. Hours and days are simulated, and count from the start of the fault.

| Fault | Noticed after | What the platform did | What came of it |
|---|---|---|---|
| Broken schema, medium: some purchases without an amount, for 2 days | 3 h | Let simple rules answer from then on | 1,066 of 1,160 broken purchases got an answer. The other 94 came before the alarm. 6 of the 8 frauds among them raised an alert, with 27 alerts in total |
| Bad model, high: all labels shuffled, planned for 4 days | 20 h | Rolled it back in the same moment | It answered 224 purchases, instead of about 1,050 in four days |
| Drift, medium, for 4 days | 10 h | Decided to train again, and waited for labels | It was over before they came. Nothing was trained or released |
| Drift, medium, for 25 days | 10 h | Released a new model after 16 days | Alerts fell from 53 to 14 a day. On the purchases after the release, the PR-AUC is 0.88 instead of 0.67 |

For the PR-AUC, both models scored the same purchases. The rules named the right cause each time, within 10
milliseconds. The end of the long drift opened a fifth incident. This time the gate refused the new model,
because it was only better by 0.008, and the number of alerts was normal. So nothing was changed.

**No false alarm.** In a replay without any fault, the rules judged all 1,079 rounds, one every two hours for
90 days, and raised no alarm. With 95% confidence, that means fewer than one a month. In 284 simulated trials of
healthy versions, none was rolled back.

**A new model repairs only a part.** Offline, the same code retrained after 12 simulated drifts, and all 12 new
models passed the gate. These are averages over the two weeks after the release, which came 11 to 15 days
after the alarm:

| Drift | PR-AUC, old and new model | Alerts a day | Frauds caught |
|---|---|---|---|
| Low | 0.85 → 0.89 | 34 → 23 | 93% → 92% |
| Medium | 0.64 → 0.80 | 59 → 20 | 89% → 84% |
| High | 0.41 → 0.68 | 111 → 20 | 87% → 74% |
| None, for comparison | 0.97 | 17 | 97% |

So the alerts are back to a number that a team can handle, but fewer frauds are caught than before the drift.
The new model has seen only 30 frauds of the new kind. One that had learned from a whole history with the same
drift would reach 0.91 to 0.95. On healthy days, all 7 retrained models were refused, as they should be.

**What two reviews found before this was finished.** All tests were green, and the first review still found
more than 20 problems. The second one looked only at the fixes, and found ten more. Most of them were about
programs that stop, or people who step in, at the wrong moment. Three examples, all fixed:

- If the training was stopped just after its release, nobody ever checked the new model. Its own picture of
  normal had silenced the alarm, so the incident closed as "over by itself".
- One purchase with a date in the future silenced the alarm for broken purchases for good.
- The practice run on GitHub could never have passed: it waited for predictions of purchases that the injected
  fault had made impossible to score.

**To repeat it,** start an empty platform and the training program, and inject the four files in
`experiments/week-7` one after the other. That takes about an hour.

## Week 6 results

All three faults ran in one replay of the real data, one simulated day in twelve seconds. Hours and days
are simulated and count from the start of the fault.

| Fault | First sign | What followed |
|---|---|---|
| Broken schema, medium: a quarter of all purchases for 2 days | Broken purchases after 3 hours | "Frauds caught" fell from at least 96% to 79% once the labels arrived. PR-AUC stayed above 0.91, because it only knows scored purchases |
| Bad model, high: all labels shuffled, for 4 days | 3% agreement on alerts after 13 hours | Nothing else stood out within the 10% it answered |
| Data drift, medium: amounts up by half, 20% moved to another category, for 4 days | Drift above 0.1 after 19 hours | Alerts rose from at most 23 to 69 a day. PR-AUC fell from 0.98 to 0.71 a week later |

Each fault had a first sign of its own, which is what the rules in week 7 and the investigator in week 8
will need. Later signs overlap: both a broken schema and drift lower "Frauds caught". This is one run with one seed each. The first signs are read off graphs with one point in
ten simulated hours, so they are rough.

**Exactly as planned:** a separate calculation from the config files alone predicted which of the 114,309
purchases would be hit. All 10,916 were, and no other, although the replay was killed during the drift.
All 872 purchases without an amount were set aside, and nothing else was. In a second test, the same
config was used on two fresh streams, typed at different moments. Both times the same 753 purchases
were hit.

**To repeat it,** start an empty platform with `REPLAY_SPEED=7200` and inject the three files in
`experiments/week-6` one after the other. Done once more, the same 10,916 purchases were hit, and each first
sign came within ten simulated hours of the one in the table.

## Week 5 results

One simulated day took twelve seconds. Two versions went on trial on the real data, each answering 10%
of the purchases:

| | Version 1, healthy but older | Version 3, trained on shuffled labels |
|---|---|---|
| Purchases both versions scored | 16,442 | 13,399 |
| Flagged by both / only the champion / only the new one | 100 / 16 / 20 | 0 / 94 / 91 |
| Agreement on alerts, no labels needed | 74% | 0% |
| PR-AUC on the same purchases, a week later (champion / new) | 0.925 / 0.928 | 0.987 / 0.008 |

These are single runs, so the numbers show the direction and are not yet limits for an automatic
rollback. They also leave out the hard case: a version that is only slightly worse.

**One command replaced the bad model.** In a drill that CI repeats for every change, the useless model
answers half of the purchases, the worker is killed during the trial and again after the rollback,
and the rollback is run twice. Afterwards:

| Check on 3,662 purchases | Result |
|---|---|
| Purchases without exactly one prediction and one label | 0 |
| Answers of the bad version stored after the rollback | 0 |
| Answers from a version that did not run at that moment | 0 |
| Time until the rollback is in effect, on a laptop | 0.2 s |
| Time for the whole command, with the bookkeeping in MLflow | 2.1 s |

The locks were tried on their own as well: with three busy workers and 106 releases in 8 seconds, all
3,892 batches were stored under the release that made them. A release waited 0.17 seconds at most.

### On Kubernetes

Real data, one simulated day in twelve seconds, on a Mac with 8 GB of memory (Docker had 2.9 GB):

| What happened to the worker | Longest pause in predictions |
|---|---|
| Killed three times in a row with `kill -9` | 5.8 s |
| Its pod deleted by force | 2.5 s |
| A version of the code that does not exist was rolled out, then undone | 2.5 s |
| The whole process frozen, so that not even its metrics answer | 34 s |

A new version of the code that crashes at once is the slowest case. The start script waits 90 seconds
for it, then goes back to the old version. Until then purchases wait in Kafka, and none is lost.

All of this happened in one replay, which began under Compose and moved to Kubernetes after 38,607
purchases. At the end, all 277,859 predictions and labels were there, and every feature value, score
and card history was equal to the offline calculation.

An empty cluster needs 0.33 GB of memory. With the whole platform, 1.9 GB were in use, and 2.2 GB with
three workers.

A review found two sequences of commands in which a rollback chose the wrong version or refused to
work. Both are fixed and have tests.

## Week 4 results

All 90 simulated days were replayed with no fault injected. This shows what normal looks like, which
the alarm limits in week 7 will build on. The ranges come from looking every half hour of simulated
time, including the first day.

| Measure | Range without any fault |
|---|---|
| Live PR-AUC over 7 days | 0.90 to 1.00 |
| Recall / precision over 7 days | 0.90 to 1.00 / 0.26 to 0.88 |
| Drift over 1 day: amount, category, distance, amount against the card's average | up to 0.03 |
| Drift over 1 day: age / model scores | up to 0.05 / 0.08 |
| Drift over 7 days: number of purchases in a day / spending in a day | up to 0.65 / 0.37 |
| Drift over 7 days: all other card activity | up to 0.19 |

Every one of the 277,859 purchases got its prediction, and its correct label exactly 7 simulated days
later. For the same labels, live and offline PR-AUC are identical. During the replay they differed by
at most 0.002, because a few labels are always still on their way.

The crash test was repeated with the monitor and Prometheus among the victims. All predictions and
labels were complete and correct again, and neither ever paused for more than 5 seconds.

**December is a harmless shift.** Purchases double overnight on 30 November, and drift in card
activity jumps to 0.65. A rule like "retrain when drift passes 0.25" would fire. But the purchases
themselves and the model's scores stay below 0.1, and live PR-AUC stays in its normal range.

**The check reacts to faults.** These changes were made to the real stream:

| Change | Drift of the changed input a day later |
|---|---|
| Amounts up by half, 20% of purchases in another category | 0.45 |
| Amounts above 200 arrive ten times too high | 0.31 |
| Amounts cut off at 137 | 0.33 |

**Growth is only harmless if the customers stay the same kind.** Alarm limits have to allow for this:

| Growth | Highest drift within three days |
|---|---|
| Ten times as many customers with the same habits and a known history | 0.03 |
| The same customers buy twice as often | 0.08, in the scores |
| The same customers buy five times as often | 0.18, in the scores |
| Twice as many purchases, the extra ones on brand-new cards | 1.59, because a new card has no average yet |

More normal purchases with the same number of frauds also lower PR-AUC and precision, even though the
model has not changed. Recall stays the same.

The data contains no fraud after 22 December, so live PR-AUC disappears at the end of the stream.

## Security

This is a demo for one laptop, not a production system.

- **Only this computer can connect.** Every open port is bound to 127.0.0.1, and Prometheus has none.
  That is why the API has no login, and Kafka and Redis no password. Add both, and encryption, before
  exposing any of it. Docker before version 28 did not enforce this against computers in the same network.
- **Websites learn nothing.** A page in your browser can send requests to your own computer. The API and
  Grafana do not let it read the answers. They also answer to a few fixed names only, such as `localhost`,
  so no website can pass for one of them. The databases refuse whatever a browser sends.
- **Programs on this computer are trusted.** A single damaged, extreme or oversized message stops nothing.
  But whoever can write to Kafka could send false purchases and labels, delete the topics, or stop the
  worker with data that is made for just that, for example many oversized messages at once.
- **Grafana has no accounts.** Visitors can look but not change anything. The dashboard comes from
  a file in this repository.
- **The containers have few rights.** With Compose, all of them run as normal users and cannot get more
  rights, and all but Redpanda have a read-only file system. With Kubernetes there is one exception: the
  node is a privileged container.
- **Only load models you trained yourself.** Model files are read with joblib, which can run code
  hidden inside a file. The platform keeps them in PostgreSQL, so whoever can write to the database
  can run code in the worker and the API. It would end with the data: the file with which a new platform
  starts is always made from MLflow, never from the database.
- **Every Python package in the image has a fixed version**, so a new build cannot bring in others.
- **Nobody is told how you use it.** MLflow, Redpanda and Grafana would send usage data to their makers.
  That is switched off here. Only the page <http://localhost:8000/docs> loads a script from the internet.
- **Card numbers are stored as they are.** That is fine only because they are simulated. Real ones
  would have to be replaced with tokens.
- **GitHub Actions** are pinned to exact commits and can only read the repository.
