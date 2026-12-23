# How it works, and why it was built that way

The picture of the whole platform is in the [README](../README.md#how-it-works). The measurements behind these
decisions are in [results](results.md).

## Which file does what

All paths are inside `src/chaoslab`, unless they start with `deploy` or `flows`.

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
| Explain | `control_room/story.py`, `control_room/page/` | Puts the state of the platform into plain words, and draws the page at port 8000 |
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

## The model

- **Features are computed before a purchase joins the card's history.** Otherwise the model
  would see the current purchase as past behaviour. Tests rewrite the future and check that
  earlier features do not change.
- **Validation chooses, test reports.** The model and threshold are picked on validation data,
  so only the test block gives an honest score.
- **No accuracy score.** Fraud is rare, so predicting "never fraud" would look excellent.
- **Training alone never replaces the champion.** A new model waits as `candidate`. Only after drift may a
  retrained one take over by itself, and only if it passes the gate (see "Recovery").

## The stream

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

## Monitoring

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

## The control room

- **One sentence first.** The page says whether all is well before it shows a single number. The color of its upper
  part has one meaning each: green for well, amber while the platform deals with something, blue once the harm has
  stopped, red only when a human is needed, and gray when nobody knows.
- **All graphs share one time axis,** and an incident is marked across all of them. So cause and effect stand below
  each other.
- **The page and the rules cannot disagree.** The allowed areas come from the same code that raises the alarms.
- **The words are written in Python, where tests can read them.** The page only draws. It uses no framework, needs no
  build step and loads nothing from the internet.
- **It has no buttons that change something.** When a human has to decide, it shows the command to type. Otherwise any
  website that you have open could press them.
- **It does not know what was broken on purpose,** because the platform does not know either.

## Releases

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

## Kubernetes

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

## Recovery

- **Four steps, kept apart.** An alarm says that a number is outside its limits. The diagnosis names the
  cause and an action. The policy says whether that may be done without asking. The check looks whether it
  helped. An AI can replace the second step and nothing else, so both can be compared on the same
  incidents.
- **The limits were measured before the rules were written**, on days without a fault and on faults with the
  seeds 1 and 2. The seeds 3 to 5 stay untouched for the final experiments.

  | Alarm | Limit | Without a fault | Under a fault |
  |---|---|---|---|
  | Purchases are broken | 2% of the last 12 hours, and at least 10 | 0 | 5% or more |
  | The version on trial looks bad | Agreement on alerts below 30% after 30 flagged purchases, below 55% after 60. Or it fails to score, or is worse by 0.05 once there are labels | never below 37% / 57% | useless model: never above 23% / 15% |
  | The version on trial has learned an input otherwise | PSI above 0.02 between what it and the champion take for normal | up to 0.014 | amounts 1.3 times as high: 0.10. Hours three off: 0.034 |
  | The inputs have moved | PSI above 0.06 for amount, category, distance, or amount against the card's average | up to 0.03 | above 0.08 after a day, even if weak |
  | Frauds are missed | The champion catches 10 points less than in its test | up to 8 points | calls a human, because the cause is unknown |

  None of them reacts to more purchases alone.
- **One action for each incident, then patience.** An incident stays open until its alarm has been silent for
  a whole simulated day. Only then can the same alarm lead to another action. Another bad version is another
  incident, so it is stopped at once.
- **Two versions can be compared before either has scored anything.** Every version brings along what its training took
  for normal. If two of them disagree about the amounts or the hours, one was trained with a mistake. The first attempt
  compared both with the live purchases, and a review showed that a real drift can hide a mistake that way. Now no
  purchase is involved, so neither a drift nor the day of the week plays a part.
- **After a retraining, this check is off.** A retrained version has learned other amounts on purpose, so a difference
  proves nothing. Then only the agreement on alerts and the late labels are left.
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
  0.004. Under drift, the worst of the first 12 was better by 0.049.
- **It is too strict after a weak drift.** A later check started a weak drift on eight different days, and the gate
  refused three of the new models, although they would have been better in the two weeks after that (PR-AUC by 0.02 to 0.04). After
  medium drift, 7 of 7 passed. A refusal is final for that incident.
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
- "Call a human" is a line in the log and a red control room. Nobody's phone rings.

## The AI investigator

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

## Faults on purpose

- **Faults come from outside, like real ones.** The replay changes the purchases before it sends them.
  A bad model takes the normal way of any release. The platform's own code has no fault mode.
- **The same config gives the same experiment.** A fault begins on a fixed day of the stream, and whether a
  purchase is hit depends only on the seed and its id. The replay can crash in the middle, and a bad
  model is trained once and then used again. Its release is the one thing that is not exact to the
  purchase: in a test it came two simulated minutes after the planned time. How the platform copes also
  depends on its champion, so the log names that as well.
- **The platform cannot peek.** Nothing about the fault appears in its logs, its database or the messages
  in Kafka. Otherwise the AI investigator could look up the answer. One thing would give a bad
  model away: every version is stored with its test score. The investigator does not get to see it,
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
- **A mistake in the training is a fault of its own.** Training and serving share one implementation here, so the live
  side cannot differ. But someone could train a version elsewhere, with other code. So this fault trains a model on hours
  of another time zone or amounts in another unit, and releases it like any other. In its own test it looks perfect,
  because the test has the same mistake.
- **Wrong labels call for a human, and need no protection of their own.** The model is fine and only looks bad, so
  neither a rollback nor a retraining would help. The platform cannot name this cause: missed frauds look the same if
  fraudsters have changed their ways. If a drift happens at the same time, it does learn from the wrong labels. But in 12
  simulations, the gate let no harmful model through.
- **The strengths were measured, not guessed.** The model hardly notices mixed-up labels: with 75% of them
  shuffled, PR-AUC only fell from 0.98 to 0.92. That is why "low" already means 90%.
