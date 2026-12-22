"""Which model versions answer: the release log in PostgreSQL.

Its newest row decides, and nothing else. Rows are only ever added, so the state now and the
history can never disagree. MLflow is not needed here, so the platform can roll back by itself.

A release takes a lock that waits for batches being stored, and the next batch waits for the
release. So all workers change at the same moment, and once a rollback returns, the bad version has
given its last answer.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from typing import NamedTuple

import psycopg
import psycopg.rows
from psycopg.types.json import Jsonb

from chaoslab.serving.bundle import Bundle

MAX_SHARE = 0.5
# A worker that hangs in the middle of a batch would hold up every release. PostgreSQL ends its
# transaction after this time, so a rollback never waits longer.
WORKER_LIMIT, RELEASE_LIMIT = "10s", "30s"


class Release(NamedTuple):
    id: int
    action: str  # start, canary, promote or rollback
    version: str  # what the action was about
    champion: str
    canary: str | None  # a new version on trial
    share: float  # of the purchases that the canary answers
    reason: str
    made_at: datetime


class RefusedError(RuntimeError):
    """The release would make no sense or do harm, so nothing was changed."""


def newest(connection: psycopg.Connection) -> Release | None:
    """None before the platform has started for the first time."""
    row = connection.execute("SELECT * FROM releases ORDER BY id DESC LIMIT 1").fetchone()
    return row and Release(*row)


def history(connection: psycopg.Connection) -> list[Release]:
    """Oldest first."""
    return [Release(*row) for row in connection.execute("SELECT * FROM releases ORDER BY id")]


def load_model(connection: psycopg.Connection, version: str) -> Bundle:
    query = "SELECT info, reference, model FROM models WHERE version = %s"
    return Bundle(*connection.execute(query, [version]).fetchone())


class Releases:
    """Every method opens its own connection, so a restart of PostgreSQL does no harm."""

    def __init__(self, url: str) -> None:
        self.url = url

    def newest(self) -> Release | None:
        with self._connect() as connection:
            return newest(connection)

    def history(self) -> list[Release]:
        with self._connect() as connection:
            return history(connection)

    def model(self, version: str) -> Bundle:
        with self._connect() as connection:
            return load_model(connection, version)

    def info(self, version: str) -> dict:
        """The facts of a version, without the model itself."""
        with self._connect() as connection:
            query = "SELECT info FROM models WHERE version = %s"
            return connection.execute(query, [version]).fetchone()[0]

    def withdrawn(self, trials_count: bool = True) -> set[str]:
        """Versions that were rolled back and not released again since. If trials do not count, only being
        the champion again makes up for it."""
        with self._connect() as connection:
            return _withdrawn(history(connection), trials_count)

    def scored_by(self, version: str) -> int:
        """How many purchases a version scored in its newest trial."""
        with self._connect() as connection:
            log = history(connection)
            while log and log[-1].canary != version:
                log.pop()  # what happened after its trial
            return count_canary(connection, last_trial(log))[0] if log else 0

    def start(self, bundle: Bundle) -> Release:
        """The very first release. If there is one already, that one stays."""
        with self._change() as log:
            return log.now or log.add("start", bundle.version, bundle.version, store=bundle)

    def canary(
        self, bundle: Bundle, share: float, *, by_name: bool = False, after: int | None = None,
        reason: str = "",
    ) -> Release:
        """Put a version on trial, or change the share of the one that already is.

        A version that was rolled back only returns if someone asks for it `by_name`. `after` is the
        newest release when the preparation began. If there was another since, this one is refused.
        """
        version = bundle.version
        if not 0 <= share <= MAX_SHARE:
            raise RefusedError(f"The share must be between 0 and {MAX_SHARE}")
        with self._change() as log:
            now = log.running()
            if after is not None and after != now.id:
                raise RefusedError(f"There was another release meanwhile: {describe(now)}")
            if version == now.champion:
                raise RefusedError(f"Version {version} is already the champion")
            if now.canary not in (None, version):
                raise RefusedError(f"Version {now.canary} is on trial. Promote it or roll it back first")
            if version in _withdrawn(history(log.connection)) and not by_name:
                raise RefusedError(f"Version {version} was rolled back. To try it again, name it")
            champion = load_model(log.connection, now.champion)
            if champion.info["model"] != bundle.info["model"]:
                raise RefusedError(f"The platform runs {champion.info['model']}, not {bundle.info['model']}")
            return log.add("canary", version, now.champion, version, share, reason, store=bundle)

    def promote(self, version: str, reason: str = "") -> Release:
        """Make the version on trial the champion. It must have proven that it can score."""
        with self._change() as log:
            now = log.running()
            if version == now.champion and now.canary is None:
                return now
            if version != now.canary:
                raise RefusedError(f"Version {version} is not on trial. {describe(now)}")
            scored, failed = count_canary(log.connection, last_trial(history(log.connection)))
            if not scored:
                raise RefusedError(f"Version {version} has not scored a single purchase yet")
            if failed:
                raise RefusedError(f"Version {version} failed to score {failed} purchases")
            return log.add("promote", version, version, reason=reason)

    def rollback(
        self, version: str, reason: str = "", to: str | None = None, *, only_trial: bool = False
    ) -> Release:
        """Stop a version, whatever it is doing. Doing it twice, or too early, does no harm.

        If it is the champion, the last good one before it takes over, or the one named in `to`. With
        `only_trial`, this is refused.

        It names the bad version on purpose. "One step back" would hit the healthy champion if the
        bad version was never released, or was rolled back a moment ago by someone else.
        """
        with self._change() as log:
            now = log.running()
            if version == now.canary:
                return log.add("rollback", version, now.champion, reason=reason)
            if version == now.champion:
                if only_trial:
                    raise RefusedError(f"Version {version} is the champion by now")
                replacement = _replacement(history(log.connection), version, to)
                return log.add("rollback", version, replacement, reason=reason)
            if version in _withdrawn(history(log.connection)):
                return now
            # It may just be on its way. Writing it down refuses it when it arrives.
            return log.add("rollback", version, now.champion, now.canary, now.share, reason)

    def _connect(self, limit: str = RELEASE_LIMIT) -> psycopg.Connection:
        return connect(self.url, limit)

    @contextmanager
    def _change(self) -> Iterator["_Change"]:
        with self._connect() as connection:  # commits at the end, or nothing at all
            connection.execute("LOCK TABLE releases IN SHARE ROW EXCLUSIVE MODE")
            yield _Change(connection, newest(connection))


class _Change(NamedTuple):
    """A transaction in which nobody else can release or store answers."""

    connection: psycopg.Connection
    now: Release | None

    def running(self) -> Release:
        if self.now is None:
            raise RefusedError("The platform has not started yet, so there is nothing to change")
        return self.now

    def add(
        self, action: str, version: str, champion: str, canary: str | None = None,
        share: float = 0, reason: str = "", store: Bundle | None = None,
    ) -> Release:
        if store:
            self._store(store)
        row = self.connection.execute(
            "INSERT INTO releases (id, action, version, champion, canary, share, reason)"
            " VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING *",
            [self.now.id + 1 if self.now else 1, action, version, champion, canary, share, reason],
        ).fetchone()
        return Release(*row)

    def _store(self, bundle: Bundle) -> None:
        self.connection.execute(
            "INSERT INTO models (version, info, reference, model) VALUES (%s, %s, %s, %s)"
            " ON CONFLICT (version) DO NOTHING",
            [bundle.version, Jsonb(bundle.info), Jsonb(bundle.reference), bundle.model],
        )
        stored = load_model(self.connection, bundle.version)
        if stored.info["run_id"] != bundle.info["run_id"]:
            raise RefusedError(
                f"The platform knows another version {bundle.version}, from another training run"
            )


def last_trial(history: list[Release]) -> list[Release]:
    """The releases of the newest trial, running or over. Several if its share was changed."""
    trial = []
    for release in reversed(history):
        same = trial and (release.champion, release.canary) == (trial[0].champion, trial[0].canary)
        if same or (release.canary and not trial):
            trial.insert(0, release)
        elif trial:
            break
    return trial


def count_canary(connection: psycopg.Connection, trial: list[Release]) -> tuple[int, int]:
    """How many purchases the version on trial scored, and at how many it failed."""
    canary, first, last = trial[-1].canary, trial[0].id, trial[-1].id
    return connection.execute(
        "SELECT count(*) FILTER (WHERE model_version = %(canary)s OR shadow_score IS NOT NULL),"
        " count(*) FILTER (WHERE model_version <> %(canary)s AND shadow_score IS NULL)"
        " FROM predictions WHERE release_id BETWEEN %(first)s AND %(last)s",
        {"canary": canary, "first": first, "last": last},
    ).fetchone()


def connect(url: str, limit: str) -> psycopg.Connection:
    """PostgreSQL ends any transaction on this connection that takes longer than the limit."""
    return psycopg.connect(url, connect_timeout=5, options=f"-c transaction_timeout={limit}")


def describe(release: Release) -> str:
    trial = f", version {release.canary} on trial with {release.share:.0%}" if release.canary else ""
    return f"Release {release.id}: champion is version {release.champion}{trial}"


def _withdrawn(history: list[Release], trials_count: bool = True) -> set[str]:
    """Versions that were rolled back and have not run again since."""
    gone = set()
    for release in history:
        gone -= {release.champion, release.canary} if trials_count else {release.champion}
        if release.action == "rollback":
            gone.add(release.version)
    return gone


def _replacement(history: list[Release], bad: str, wanted: str | None) -> str:
    """The champion to go back to."""
    earlier = list(dict.fromkeys(r.champion for r in reversed(history) if r.champion != bad))
    if wanted:
        if wanted not in earlier:
            raise RefusedError(f"Version {wanted} has not been champion, so it cannot take over")
        return wanted
    # Being tried again does not make up for a rollback, but being put back as the champion does.
    gone = _withdrawn(history, trials_count=False)
    for version in earlier:
        if version not in gone:
            return version
    hint = f" To use one that was rolled back, add: --to {earlier[0]}" if earlier else ""
    raise RefusedError(f"There is no earlier champion to replace version {bad}.{hint}")
