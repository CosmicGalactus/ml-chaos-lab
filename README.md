# ML Chaos Lab

A fraud detection platform that is **broken on purpose**, to measure how well it notices, explains and
repairs its own failures.

![The control room: the state of the platform in one sentence, and below it all graphs on one time axis with every incident marked](docs/control-room.png)

Card purchases arrive as a live stream, a model scores each one, and a monitor watches the model. Then I break
something: a useless model goes on trial, someone trains with another clock, a field goes missing, or people start to buy differently. The platform has
to notice, find the cause, repair itself, and check whether that helped. All of this happens in simulated time, where
a day takes a minute.

The purchases are **simulated** (the Sparkov dataset). Real fraud is much harder to find.

## What was measured

| Question | Result |
|---|---|
| Does it recover without help? | Yes, in two replays with 4 faults each. All were noticed within a simulated day, with the right cause each time |
| Does it notice a mistake that no offline test can show? | Yes, 6 of 6: models that learned amounts in another unit or hours of another time zone were stopped at the first look, within 7 simulated hours |
| How much harm does a bad model do? | It was rolled back at the first alarm, after 224 purchases instead of about 1,050 |
| Does a new model help after a drift? | Partly: PR-AUC 0.88 instead of 0.67, and 14 alerts a day instead of 53 |
| Do wrong fraud labels fool it? | No: 6 of 6 called a human, and no model learned from them. 12 wrong labels were enough for the alarm |
| Does it raise false alarms? | None in 90 healthy days |
| Does a crash lose purchases? | No: 277,859 of 277,859 were scored exactly once, although every part was killed while busy |
| Is an AI better at finding the cause than simple rules? | **Not known yet.** The investigator is built, but it has not been tried with a real model, because that costs money |

Most of the other numbers are single runs on one laptop, with faults that I designed myself. The limits of the rules were chosen
with two random seeds, and three more are kept for the final test. [Results](docs/results.md) has all numbers and what they
do not show.

## Try it

You need Python 3.12 or newer, Docker 28 or newer with about 3 GB of memory, and on a Mac `brew install libomp`.
This uses a small fake dataset, so it needs no download and no account:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -c requirements-serving.txt -e ".[dev]"
python -m chaoslab.data.sample
python -m chaoslab.data.prepare --config configs/sample.yaml
python -m chaoslab.training.train --config configs/sample.yaml
python -m chaoslab.serving.export --config configs/sample.yaml
DATASET=sample docker compose up --build -d --wait
```

Open the control room at <http://localhost:8000>. All graphs are at <http://localhost:3000>.

Now break something, and watch the page:

```bash
python -m chaoslab.chaos.inject experiments/faults/broken_schema.yaml --now --config configs/sample.yaml
```

`docker compose down` stops everything, and with `-v` it also erases the stream, so that you can begin again.

The fake dataset is too small to notice a drift. [Running it](docs/running.md) shows the way with the real data, all
faults, Kubernetes, retraining and the AI investigator.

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
PostgreSQL -> API -> control room
```

Kafka here means Redpanda, a lighter server that speaks the same protocol.

Four ideas carry the design:

- **Alarm, diagnosis, permission and check are kept apart.** So an AI can replace the diagnosis and nothing else, and
  its answer passes the same checks as that of the rules.
- **A release is one row in a table.** All workers change over at the same moment, and once a rollback returns, the bad
  version has given its last answer.
- **A crash is nothing special.** Every program can be killed at any moment and goes on from what it has stored.
- **The platform cannot look up what was broken.** Only the injector knows that, and the comparison comes afterwards.

[How it works](docs/how-it-works.md) explains each decision, what else was considered, and the known limits.

## Read more

- [Connect an external classifier](docs/external-models.md) and [verify a release](docs/external-release.md)
- [Running it](docs/running.md): every step and command
- [How it works](docs/how-it-works.md): which file does what, the decisions, and the known limits
- [Results](docs/results.md): everything that was measured
- [Security](docs/security.md): this is a demo for one laptop, and what that means
