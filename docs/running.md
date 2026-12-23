# Running it: every step and command

The short way is in the [README](../README.md). All commands are typed in the folder of the project, with the virtual
environment active (`source .venv/bin/activate`).

## With the real data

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

7. Open the control room at <http://localhost:8000>. It says in one sentence whether all is well. Drag the
   slider below the graphs to look back in time.

   The dashboard at <http://localhost:3000> has all numbers. The live PR-AUC appears after about eight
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

## On Kubernetes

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

## Break it on purpose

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
   | `feature_skew.yaml` | A model goes on trial whose training computed an input otherwise, for example amounts in another currency | Rolls it back, and names this cause |
   | `corrupted_labels.yaml` | A part of the fraud labels is wrong | Calls a human. Nothing that it can do would help |
   | `broken_schema.yaml` | The amount is missing or has another name | Sets the purchases aside, and answers them with simple rules |
   | `data_drift.yaml` | Amounts rise, and one kind of shop becomes popular, for 4 days | Wants to train again, but it is over before there are labels. So nothing changes |
   | `long_drift.yaml` | The same for 30 days | Trains, tests and releases a new model about two weeks later |

3. See what it noticed, what it did and whether that helped. The control room shows the same:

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
The command stays until the fault is over, and then counts how many of the planned changes really
arrived changed, or how many the bad model scored. If you close it, `--continue` goes on and `--stop`
ends the fault.

For an experiment that can be repeated exactly, erase the old data (`docker compose down -v`), start the
platform and leave out `--now`. The fault then begins on the day in the file, whenever you typed the
command.

It writes what it did to `experiments/log.jsonl`. That log holds the answers, and so do MLflow and
`experiments/active/fault.json`. So nobody who looks for the cause may read them.

## Let an AI investigate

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

## Retraining with Prefect

The retraining can also run in [Prefect](https://www.prefect.io), which tries failed steps again and keeps a
history of all runs. `flows/retrain.py` says how.
