# What was measured

Everything here was measured on one laptop with 8 GB of memory, with simulated purchases. Most numbers come from a
single run, and each section says so where it matters.

## The model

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

### Making training steady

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

## The stream, and what a crash does to it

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
was before models could be replaced; see the limits under "Releases" in [how it works](how-it-works.md).)

The worker also got 50,000 extreme, repeated and damaged purchases. None stopped it, and every one
was scored, set aside or ignored as a repeat.

## A healthy platform

All 90 simulated days were replayed with no fault injected. This shows what normal looks like, which
the alarm limits build on. The ranges come from looking every half hour of simulated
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

## The first sign of each fault

All three faults ran in one replay of the real data, one simulated day in twelve seconds. Hours and days
are simulated and count from the start of the fault.

| Fault | First sign | What followed |
|---|---|---|
| Broken schema, medium: a quarter of all purchases for 2 days | Broken purchases after 3 hours | "Frauds caught" fell from at least 96% to 79% once the labels arrived. PR-AUC stayed above 0.91, because it only knows scored purchases |
| Bad model, high: all labels shuffled, for 4 days | 3% agreement on alerts after 13 hours | Nothing else stood out within the 10% it answered |
| Data drift, medium: amounts up by half, 20% moved to another category, for 4 days | Drift above 0.1 after 19 hours | Alerts rose from at most 23 to 69 a day. PR-AUC fell from 0.98 to 0.71 a week later |

Each fault had a first sign of its own, which is what the rules and the investigator build on. Later signs overlap: both a broken schema and drift lower "Frauds caught". This is one run with one seed each. The first signs are read off graphs with one point in
ten simulated hours, so they are rough.

**Exactly as planned:** a separate calculation from the config files alone predicted which of the 114,309
purchases would be hit. All 10,916 were, and no other, although the replay was killed during the drift.
All 872 purchases without an amount were set aside, and nothing else was. In a second test, the same
config was used on two fresh streams, typed at different moments. Both times the same 753 purchases
were hit.

**To repeat it,** start an empty platform with `REPLAY_SPEED=7200` and inject the three files in
`experiments/first-signs` one after the other. Done once more, the same 10,916 purchases were hit, and each first
sign came within ten simulated hours of the one in the table.

## A mistake in the training that no test shows

Eleven versions were trained on the real data, each with another mistake in one input. "Live" means the right inputs, as the
platform computes them. One run each.

| What the training computed otherwise | PR-AUC in its own test | Live | Agreement on alerts |
|---|---|---|---|
| Nothing | 0.975 | 0.975 | |
| Distance in miles | 0.975 | 0.974 | 91% |
| Amounts 1.1 / 1.3 / 2 / 100 times as high | 0.975 | 0.969 / 0.909 / 0.428 / 0.338 | 85% / 66% / 19% / 8% |
| Hours off by 1 / 3 / 6 / 12 | 0.972 to 0.975 | 0.946 / 0.898 / 0.811 / 0.509 | 76% / 61% / 47% / 25% |
| Time since the last purchase in minutes | 0.975 | 0.964 | 78% |
| The purchase itself counted as past spending | 0.971 | 0.928 | 69% |

Two lessons:

- **An offline test cannot find this.** Every one of them would have passed.
- **How strange an input looks says nothing about the harm.** Miles stand out most (PSI 2.9) and hurt nothing. Hours that
  are six off are hard to see, and cost a sixth of the PR-AUC.

**The platform finds it at its first look.** Six such models went on trial on the real data, one simulated day in twelve
seconds. At this speed, the monitor looks every ten hours:

| What the training computed otherwise | Noticed after | Difference (limit 0.02) | What came of it |
|---|---|---|---|
| Amounts 1.3 / 2 / 100 times as high | 0 h / 6 h / 3 h | 0.10 / 0.57 / 8.2 | Rolled back at once, with the right cause |
| Hours off by 3 / 6 / 12 | 3 h / 0 h / 7 h | 0.034 / 0.087 / 0.17 | Rolled back at once, with the right cause |

A useless model without such a mistake takes about 20 hours, because the versions must first disagree on 30 alerts.

**No healthy version looked guilty.** 16 versions that learned from a single month each differed from the champion by at
most 0.014.

**What this does not show:** both kinds of mistakes were chosen by me, and the limit was set with them in mind. Hours that
are off by one (0.010), or amounts 10% too high (0.016), stay below it. They cost 0.03 and 0.01 of the PR-AUC.

**The first attempt was wrong.** It compared both versions with the live purchases. That passed the same six
experiments, but a review showed that during a real drift of 1.5, amounts twice as high would have stayed invisible.

**To repeat it,** start an empty platform with `REPLAY_SPEED=7200` and inject the six files in
`experiments/feature-skew` one after the other.

## Wrong fraud labels

**One wrong label in a thousand is enough** to make a perfect model look bad, because fraud is so rare. The champion was
judged on 33 weeks of the test block with a part of the labels flipped, with two seeds each:

| Labels flipped | It seems to catch | PR-AUC | Weeks in which the alarm is raised within 7 days |
|---|---|---|---|
| None | 98% | 0.98 | 0% |
| 0.05% | 87% | 0.88 | 56% |
| 0.1% (low) | 80% | 0.80 | 98% |
| 0.5% (medium) | 47% | 0.48 | 100% |
| 5% (high) | 8% | 0.14 | 100% |

**On the running platform,** all six experiments called a human, and nothing was retrained or released. One simulated day
took twelve seconds, and the labels were wrong for four days:

| Labels flipped | Wrong labels (seed 1 / 2) | Noticed after |
|---|---|---|
| 0.1% | 21 / 12 | 47 h / 68 h |
| 0.5% | 35 / 37 | 46 h / 15 h |
| 5% | 806 / 917 | 12 h / 7 h |

The cause is given as "unknown", because the rules cannot tell wrong labels from a new kind of fraud. To repeat it, inject the
six files in `experiments/wrong-labels` one after the other.

**What if a drift happens at the same time?** Then the platform trains on the wrong labels, and the gate judges with them.
Medium drift was simulated offline from three different days each. "Afterwards" is measured with the true labels:

| Labels flipped | Gate | PR-AUC in the next two weeks, old and new model |
|---|---|---|
| None | 3 of 3 passed | 0.63 → 0.81 |
| 0.1% | 3 of 3 passed | 0.62 → 0.80 |
| 0.5% | 1 of 3 passed | the one that passed: 0.60 → 0.76 |
| 5% | 0 of 3 passed | would have been 0.65 → 0.65 |

So a few wrong labels do little harm, and with many the new model cannot win clearly enough. These are 12 simulations with
one kind of mistake: labels that are flipped by chance. Wrong labels that follow a pattern, such as one bank that reports
nothing, were not tried.

## Releases and rollbacks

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

**One command replaced the bad model.** In this drill, the useless model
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

## Kubernetes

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

## Recovery without help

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

**Done again, five times faster.** At one simulated day in twelve seconds, the same four faults had the same causes,
actions and outcomes. They were noticed after 5, 22, 18 and 19 hours, because at this speed the monitor looks only every
ten hours.

**No false alarm.** In a replay without any fault, the rules judged all 1,079 rounds, one every two hours for
90 days, and raised no alarm. With 95% confidence, that means fewer than one a month. In 284 simulated trials of
healthy versions, none was rolled back.

**A new model repairs only a part.** Offline, the same code retrained after 12 simulated drifts, and all 12 new
models passed the gate. (That was luck for weak drift: on other days, 3 of 8 were refused.) These are averages over the two weeks after the release, which came 11 to 15 days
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
`experiments/recovery` one after the other. That takes about an hour.

## The AI investigator

**The AI has not been measured yet,** because every request to a real model costs money. What is there: the
investigator, its checks, 30 stored incidents, and the comparison that is waiting for it.

The incidents come from the running platform on the real data: all five faults in three strengths, with the
seeds 1 and 2, one simulated day in twelve seconds. The rules take the right action for all 30, and name the right cause
for 24. For wrong labels they only say "unknown", so this is where an AI could do better. The rest is no surprise. Their limits were chosen on faults with these two seeds, and each of the other faults has
a clear sign of its own. Two of the faults raise the same alarm, but one number tells them apart.

The stand-in ran through all of them as well. It is no AI, so its answers count for nothing. It only shows that
the tools, the checks and the comparison work. With `DIAGNOSIS=ai`, the running platform waited for its answer to
a broken schema and then let the simple rules help, as it would do for a real model. While it waits, broken
purchases get no answer. At normal speed, every second of thinking is 24 simulated minutes.

A real investigation would cost about 5 to 10 cents with Claude Opus 5.6. This is an estimate from the length of
the texts, not a measurement.

**What a review found before this was finished:** ten problems, all fixed and with tests. With two programs at
once or after a lost connection, the spending limit would not have held. A case could contain a round that was
measured after the alarm. And an answer could pass every check and still leave a bad version on trial.

## Compared with other work

Fraud pipelines with Kafka, Redis and MLflow are common as portfolio projects. What I did not find in a short search
is one that is broken on purpose and then scored on noticing, explaining and repairing it. Two papers come closest
(only their abstracts were read):

- [ITBench](https://arxiv.org/abs/2502.05352) lets AI agents solve incidents in IT operations. The best ones resolved
  13.8% of the scenarios for site reliability. So it is wise to check every answer of an AI before acting on it.
- [Retrain, Alert, or Rollback?](https://arxiv.org/abs/2611.02251) asks the same question as the recovery program here,
  on 13 recorded data streams. Its careful policy does not win everywhere, and in most cases it did better without a
  trial on a few purchases first. Here the trial stays, because it is what stops a useless model.
