"""Recovery: when the monitor's numbers look wrong, open an incident, find the cause, do something about
it, and check whether that helped.

    python -m chaoslab.recovery.recover

For each incident, it does one thing on its own. If that does not help, it calls a human. The incident
stays open until its alarm has been silent for a whole day, and only then can the same alarm lead to
another action. All it knows is in PostgreSQL, so it can be stopped at any moment and goes on later.
"""

import logging
import time
from collections.abc import Callable
from datetime import datetime, timedelta

from prometheus_client import REGISTRY, start_http_server
from prometheus_client.core import GaugeMetricFamily, Metric
from prometheus_client.registry import Collector
from pydantic import ValidationError

from chaoslab import settings
from chaoslab.investigator.answer import WAITS_FOR, Answer, Step, as_diagnosis, check
from chaoslab.recovery.incidents import A_HUMAN, Incident, Incidents, Round, describe
from chaoslab.recovery.policy import CALL_A_HUMAN, objection
from chaoslab.recovery.rules import MIN_BROKEN, Diagnosis, diagnose, judge
from chaoslab.serving.releases import RefusedError, Releases

LOOK_EVERY = 1  # real second. The monitor measures every five.
HANGS_AFTER = 60

# All of these are simulated.
DAY = timedelta(days=1)
QUIET = DAY  # how long an alarm must be silent until its incident is closed
HELPS_WITHIN = timedelta(hours=12)
# Labels take a week. Enough of them for training and for the test were there 11 to 15 days after the
# alarm.
RETRAINED_WITHIN = 18 * DAY
JUDGED_WITHIN = 3 * DAY
# How many times as many alerts as in the offline test? On healthy days it is up to 2.9 times, for a good
# new model up to 3.2, and for the old one under strong drift about 6. More than 2 times is rare in both
# cases, and usual under medium drift. A good new model must not be taken back by mistake, so for that
# the limit is higher.
FLOOD, STILL_NORMAL = 4, 2
# During these, frauds are missed for a known reason. Labels are a week late, and accuracy covers a week of
# them, so they still tell of it when it is long over.
EXPLAIN_MISSED_FRAUDS, OLD_NEWS = ("inputs_moved", "purchases_broken"), 14 * DAY

log = logging.getLogger("recovery")


class Recovery:
    def __init__(
        self, url: str, automatic: bool = True,
        diagnose: Callable[[dict, str, str], Diagnosis] = diagnose, name: str = "rules", ask_ai: bool = False,
    ) -> None:
        """With `ask_ai`, it waits for the answer of the investigator, and `diagnose` is not used."""
        self.incidents, self.releases = Incidents(url), Releases(url)
        self._automatic, self._diagnose, self._name, self._ask_ai = automatic, diagnose, name, ask_ai
        self._seen = None

    def step(self) -> bool:
        """Deal with the newest round of the monitor. Returns whether there was a new one."""
        now = self.incidents.newest_round()
        if now is None or now.id == self._seen:
            return False
        for (alarm, subject), evidence in judge(now.numbers).items():
            if evidence and self._is_news(alarm, subject, now):
                self.incidents.open(alarm, subject, now)
        for incident in self.incidents.all(only_open=True):
            self._handle(incident, now)
        # While an answer is still missing, it looks at the same round again, to listen for it every second.
        undecided = any(incident.action is None for incident in self.incidents.all(only_open=True))
        self._seen = None if undecided else now.id
        return True

    def _is_news(self, alarm: str, subject: str, now: Round) -> bool:
        known = self.incidents.all()
        if any((i.alarm, i.subject) == (alarm, subject) and not i.closed_at for i in known):
            return False
        return alarm != "frauds_missed" or not any(
            i.alarm in EXPLAIN_MISSED_FRAUDS and (not i.closed_at or i.closed_at >= now.at - OLD_NEWS)
            for i in known
        )

    def _handle(self, incident: Incident, now: Round) -> None:
        before = incident
        if incident.action is None:
            incident = self._listen(incident) if self._ask_ai else self._decide(incident)
        if incident.action is None:
            pass  # the investigator is still looking
        elif incident.acted_at is None:
            incident = self._act(incident, now)
        elif incident.outcome is None:
            incident = self._check(incident, now)
        elif incident.outcome in ("bridged", "nothing to do"):
            incident = self._check_again(incident, now)
        incident = self._close_when_quiet(incident, now)
        if incident.state != before.state:
            log.log(logging.WARNING if incident.outcome == "human" else logging.INFO, describe(incident))

    def _decide(self, incident: Incident) -> Incident:
        """From the round that raised the alarm. After a crash, the newest one may look different."""
        numbers = self.incidents.round(incident.round_id).numbers
        found = self._diagnose(numbers, incident.alarm, incident.subject)
        problem = objection(found, numbers, incident.subject, self._automatic)
        return self.incidents.change(
            incident.id, cause=found.cause, action=CALL_A_HUMAN if problem else found.action,
            evidence=[list(evidence) for evidence in found.evidence], note=problem or "", decided_by=self._name,
        )

    def _listen(self, incident: Incident) -> Incident:
        """Take the answer of the AI, if it stands every check. Otherwise a human has to decide."""
        found = self.incidents.investigation(incident.id)
        if found is None:
            if self.incidents.waited_for(incident.id) < WAITS_FOR:
                return incident
            return self.incidents.change(
                incident.id, action=CALL_A_HUMAN, decided_by="nobody",
                note=f"the investigator has not answered within {WAITS_FOR} seconds",
            )
        if found["answer"] is None:
            return self.incidents.change(
                incident.id, action=CALL_A_HUMAN, decided_by=found["investigator"], note=found["problem"]
            )
        try:
            answer, steps = Answer.model_validate(found["answer"]), [Step(**step) for step in found["steps"]]
        except (ValidationError, TypeError):
            return self.incidents.change(
                incident.id, action=CALL_A_HUMAN, decided_by=found["investigator"], note="the answer cannot be read"
            )
        numbers = self.incidents.round(incident.round_id).numbers
        problem = check(answer, steps, numbers, incident.subject, self._automatic)
        return self.incidents.change(
            incident.id, cause=answer.cause, action=CALL_A_HUMAN if problem else answer.action,
            evidence=[list(evidence) for evidence in as_diagnosis(answer).evidence],
            note=problem or "", decided_by=found["investigator"],
        )

    def _act(self, incident: Incident, now: Round) -> Incident:
        """Doing it twice does no harm. It may die before it has written down that it acted."""
        if incident.action == CALL_A_HUMAN:
            return self._call_a_human(incident, now, incident.note)
        if incident.action == "retrain":
            return self._wait_for_a_model(incident, now)
        if incident.action == "roll back":
            try:
                # A human may have promoted the version since it was measured. Then only a human may remove it.
                only_trial = incident.decided_by != A_HUMAN
                self.releases.rollback(incident.subject, incident.name, only_trial=only_trial)
            except RefusedError as error:
                return self._call_a_human(incident, now, str(error))
        # For the simple rules, this note is itself the switch: the worker looks for it.
        return self.incidents.change(incident.id, acted_at=now.at)

    def _wait_for_a_model(self, incident: Incident, now: Round) -> Incident:
        """Training happens elsewhere, see chaoslab.training.retrain. This only watches how it goes."""
        training = incident.retraining
        if training.get("state") == "refused":
            if training.get("passed"):  # it was better, but it did not work
                return self._call_a_human(incident, now, training["reason"])
            alerts = alerts_vs_usual(now.numbers, now.numbers["champion"])
            if alerts and alerts > STILL_NORMAL:
                why = f"a new model was no better, but there are {alerts:.1f} times as many alerts as usual"
                return self._call_a_human(incident, now, why)
            if alerts is not None:
                return self.incidents.change(
                    incident.id, acted_at=now.at, eased_at=now.at, outcome="nothing to do",
                    note="a new model was no better, and the number of alerts is normal",
                )
        if training.get("state") == "releasing":  # this has a limit of its own, so that it can end
            if now.at - datetime.fromisoformat(training["since"]) > JUDGED_WITHIN:
                return self._call_a_human(incident, now, "the release of the new model was never finished")
        elif now.at - incident.opened_at > RETRAINED_WITHIN and incident.decided_by != A_HUMAN:
            return self._call_a_human(incident, now, f"no new model after {RETRAINED_WITHIN.days} days")
        return incident

    def _check(self, incident: Incident, now: Round) -> Incident:
        """Did it help?"""
        late = now.at - incident.acted_at
        if incident.action == "roll back":
            history = self.releases.history()
            mine = any(release.reason == incident.name for release in history)
            if incident.subject not in (now.numbers["champion"], now.numbers["canary"]):
                outcome = "repaired" if mine else "over by itself"
                return self.incidents.change(incident.id, outcome=outcome, eased_at=now.at)
            if mine and incident.subject in (history[-1].champion, history[-1].canary):
                return self._call_a_human(incident, now, "it was over, but came back")
            if late >= HELPS_WITHIN:
                return self._call_a_human(incident, now, f"version {incident.subject} still runs")
        if incident.action == "use simple rules":
            first, answered, unanswered = self.incidents.answered_by_rules(incident.acted_at)
            if answered > 9 * unanswered:
                return self.incidents.change(incident.id, outcome="bridged", eased_at=first)
            if late >= HELPS_WITHIN and _evidence(incident, now.numbers):  # otherwise it was over by itself
                return self._call_a_human(
                    incident, now, "too little is left of these purchases for the rules" if unanswered
                    else "there was nothing for the simple rules to answer")
        if incident.action == "retrain":
            return self._check_new_model(incident, now, late)
        return incident

    def _check_again(self, incident: Incident, now: Round) -> Incident:
        """These two leave the cause as it is, so it can still get worse."""
        if incident.outcome == "nothing to do":
            alerts = alerts_vs_usual(now.numbers, now.numbers["champion"])
            if alerts and alerts > FLOOD:  # for days on end, healthy ones reach three times
                return self._call_a_human(incident, now, f"there are {alerts:.1f} times as many alerts as usual by now")
        elif now.at - incident.eased_at >= HELPS_WITHIN:
            _, answered, unanswered = self.incidents.answered_by_rules(now.at - HELPS_WITHIN)
            if unanswered >= MIN_BROKEN and answered <= 9 * unanswered:
                return self._call_a_human(incident, now, "the rules cannot answer enough of these purchases any more")
        return incident

    def _check_new_model(self, incident: Incident, now: Round, late: timedelta) -> Incident:
        version = incident.retraining.get("version")
        if self.releases.newest().champion != version:
            return self._call_a_human(incident, now, f"the new version {version} does not run any more")
        alerts = alerts_vs_usual(now.numbers, version) if late >= DAY else None  # after a whole day of its own
        if alerts and alerts > FLOOD:
            why = f"version {version} raised {alerts:.1f} times as many alerts as expected"
            try:
                self.releases.rollback(version, incident.name)
            except RefusedError as error:
                return self._call_a_human(incident, now, f"{why}, and cannot be taken back: {error}")
            return self._call_a_human(incident, now, f"{why}, so it was taken back")
        if alerts:  # not a single one can be a good day or a blind model, so that proves nothing
            return self.incidents.change(incident.id, outcome="repaired", eased_at=now.at)
        if late >= JUDGED_WITHIN:
            return self._call_a_human(incident, now, f"nobody can tell how version {version} is doing")
        return incident

    def _close_when_quiet(self, incident: Incident, now: Round) -> Incident:
        evidence = _evidence(incident, now.numbers)
        if evidence and incident.outcome in ("repaired", "over by itself"):
            if incident.action == "retrain":
                # For the new model, what was normal before is strange. That is another incident.
                return self.incidents.change(incident.id, closed_at=now.at)
            return self._call_a_human(incident, now, "it was over, but came back")
        if evidence != []:  # either it goes on, or nobody knows
            return self.incidents.change(incident.id, quiet_since=None) if incident.quiet_since else incident
        if incident.quiet_since is None:
            return self.incidents.change(incident.id, quiet_since=now.at)
        in_progress = (incident.action == "retrain" and not incident.outcome
                       and incident.retraining.get("state") in ("releasing", "released"))
        if now.at - incident.quiet_since < QUIET or in_progress:
            return incident
        # Some rounds may have come and gone while this program was down.
        day = self.incidents.rounds(incident.quiet_since, now.at)
        if any(_evidence(incident, seen.numbers) != [] for seen in day):
            return self.incidents.change(incident.id, quiet_since=now.at)
        self._end_trial(incident)
        return self.incidents.change(
            incident.id, closed_at=now.at, outcome=incident.outcome or "over by itself",
            eased_at=incident.eased_at or incident.quiet_since,
        )

    def _call_a_human(self, incident: Incident, now: Round, why: str) -> Incident:
        """On this laptop, that is a line in the log, a red field on the dashboard and this note."""
        self._end_trial(incident)
        return self.incidents.change(
            incident.id, outcome="human", acted_at=incident.acted_at or now.at, eased_at=None, note=why
        )

    def _end_trial(self, incident: Incident) -> None:
        """If the training was stopped halfway, its version may still be on trial. It must not stay there
        when the incident is over, because nobody would judge it. A trial that a human started is theirs."""
        version = incident.retraining.get("version")
        if version is None or self.releases.newest().canary != version:
            return
        started = [r for r in self.releases.history() if r.action == "canary" and r.version == version]
        if started[-1].reason == incident.name:
            try:
                self.releases.rollback(version, incident.name, only_trial=True)
            except RefusedError:
                pass  # it was promoted a moment ago, so its trial is over


def _evidence(incident: Incident, numbers: dict) -> list | None:
    """What speaks for the alarm of this incident. [] means that all is well, None that nobody knows."""
    about = numbers["canary" if incident.alarm == "trial_looks_bad" else "champion"]
    if incident.subject and incident.subject != about:
        return []  # it is about a version that is not there any more
    return judge(numbers).get((incident.alarm, incident.subject))


def alerts_vs_usual(numbers: dict, version: str) -> float | None:
    """How many times as many as expected. None if nobody knows."""
    share, expected = (numbers.get(f"{name}[{version}]") for name in ("alert_share", "expected_alert_share"))
    return share / expected if share is not None and expected else None


class Overview(Collector):
    """Hands Prometheus all incidents. It fails if the main loop stands still, so that shows as down."""

    def __init__(self) -> None:
        self.update([])

    def update(self, incidents: list[Incident]) -> None:
        self._incidents, self._looked = incidents, time.monotonic()

    def collect(self) -> list[Metric]:
        if time.monotonic() - self._looked > HANGS_AFTER:
            raise RuntimeError(f"nobody has looked for incidents for over {HANGS_AFTER} seconds")
        still_open = GaugeMetricFamily("chaoslab_open_incidents", "Incidents that are not over yet")
        still_open.add_metric([], sum(not incident.closed_at for incident in self._incidents))
        every = GaugeMetricFamily(
            "chaoslab_incident", "One for each incident, with its number",
            labels=["alarm", "subject", "cause", "action", "state", "opened"],
        )
        for incident in self._incidents:
            every.add_metric([
                incident.alarm, incident.subject, incident.cause or "", incident.action or "",
                incident.state, f"{incident.opened_at:%Y-%m-%d %H:%M}",
            ], incident.id)
        return [still_open, every]


def main() -> None:
    """Run until stopped. Any failure ends the process, and Docker starts it again."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    ask_ai = settings.DIAGNOSIS == "ai"
    recovery, overview = Recovery(settings.DATABASE_URL, settings.AUTOMATIC_RECOVERY, ask_ai=ask_ai), Overview()
    REGISTRY.register(overview)
    start_http_server(settings.RECOVERY_METRICS_PORT, settings.METRICS_HOST)
    log.info("automatic recovery is %s", "on" if settings.AUTOMATIC_RECOVERY else "off")
    log.info("the diagnosis comes from %s", "the investigator" if ask_ai else "simple rules")
    while True:
        recovery.step()
        overview.update(recovery.incidents.all())
        time.sleep(LOOK_EVERY)


if __name__ == "__main__":
    main()
