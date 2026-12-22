"""Change which model answers, on the running platform.

    python -m chaoslab.serving.release canary          try the candidate on 10% of the purchases
    python -m chaoslab.serving.release promote 3       make version 3 the champion
    python -m chaoslab.serving.release rollback 3      stop version 3, whatever it is doing
    python -m chaoslab.serving.release status          only look

The release log in PostgreSQL decides what runs. The aliases in MLflow follow it: `candidate` says
what to try next, and `champion` what a fresh platform starts with. If a command is stopped halfway,
the platform runs either the old or the new release, and running it again puts MLflow right.
"""

import argparse
import sys
import time
import zipfile
from pathlib import Path

import psycopg

from chaoslab import settings
from chaoslab.config import load_config
from chaoslab.serving.bundle import Bundle, data_id
from chaoslab.serving.releases import (
    RefusedError,
    Release,
    Releases,
    connect,
    count_canary,
    describe,
)

WATCH_SECONDS = 30


def canary(releases: Releases, config: dict, share: float, version: str | None = None) -> Release:
    """Put the candidate, or the version named, on trial."""
    from mlflow.exceptions import MlflowException

    from chaoslab.serving.export import build
    from chaoslab.serving.scorer import Scorer

    before = releases.newest()
    if before is None:
        raise RefusedError("The platform has not started yet")
    client, name = _registry(config)
    chosen = version or _alias(client, name, "candidate")
    if chosen is None:
        raise RefusedError(f"No version of {name} has the alias 'candidate'. Train one first")
    try:
        tags = client.get_model_version(name, chosen).tags
    except MlflowException as error:
        raise RefusedError(f"MLflow knows no version {chosen} of {name}") from error
    if version is None and "rolled_back" in tags:
        raise RefusedError(f"Version {chosen} was rolled back. To try it again, use --version")
    bundle = build(config, chosen)
    Scorer.open(bundle)  # a model that cannot even score here is not worth trying
    return releases.canary(bundle, share, by_name=version is not None, after=before.id)


def update_registry(releases: Releases, config: dict, champion_file: str) -> None:
    """Make MLflow and the exported champion say what the platform runs."""
    client, _ = _registry(config)
    done = None
    while done != releases.newest():  # someone else may release at the same time
        done = releases.newest()
        _follow(releases, done, config, client, champion_file)


def _follow(releases: Releases, release: Release, config: dict, client, champion_file: str) -> None:
    name = f"fraud-{config['name']}"
    withdrawn, history, champion = releases.withdrawn(), releases.history(), releases.model(release.champion)
    if champion.info["model"] != name:
        raise RefusedError(f"The platform runs {champion.info['model']}, but the config is for {name}")
    first = _starts_with(releases, history)
    for version, info in ((release.champion, champion.info), *([(first["version"], first)] if first else [])):
        if client.get_model_version(name, version).run_id != info["run_id"]:
            raise RefusedError(f"MLflow knows another version {version} than the one that runs here")
    if first and _alias(client, name, "champion") != first["version"]:
        client.set_registered_model_alias(name, "champion", first["version"])
    if _alias(client, name, "candidate") in {release.champion, *withdrawn}:
        client.delete_registered_model_alias(name, "candidate")
    known = {str(v.version): v.tags for v in client.search_model_versions(f"name='{name}'")}
    for version, tags in known.items():
        if version in withdrawn and "rolled_back" not in tags:
            [*_, last] = (r for r in history if r.version == version)
            client.set_model_version_tag(name, version, "rolled_back", last.reason or "yes")
        if version not in withdrawn and "rolled_back" in tags and version in (release.champion, release.canary):
            client.delete_model_version_tag(name, version, "rolled_back")
    # From MLflow, never from the platform. Opening a model can run code, and every fresh platform
    # starts with this file. So a model that someone planted in the database must not end up in it.
    if first is None:
        return
    wanted = {key: first[key] for key in ("model", "version", "run_id")}
    if not _holds(champion_file, {**wanted, "data": data_id(f"{config['processed_dir']}/cards.json")}):
        from chaoslab.serving.export import build

        build(config, first["version"]).write(champion_file)


def _starts_with(releases: Releases, history: list[Release]) -> dict | None:
    """The facts of the version with which a fresh platform starts: the last good champion that was not
    retrained. A fresh platform begins on the first day of the stream, and a retrained one knows later days."""
    withdrawn = releases.withdrawn(trials_count=False)
    for version in dict.fromkeys(release.champion for release in reversed(history)):
        if version not in withdrawn and "gate" not in (info := releases.info(version)):
            return info
    return None


def _holds(path: str | Path, wanted: dict) -> bool:
    try:
        exported = Bundle.read(path).info
    except (OSError, KeyError, ValueError, zipfile.BadZipFile):
        return False
    return all(exported.get(key) == value for key, value in wanted.items())


class NotWorkingError(RuntimeError):
    """The release happened, but the version on trial cannot score."""


def watch(url: str, release: Release, seconds: float = WATCH_SECONDS) -> str:
    """Wait for the first purchases under this release, and say what became of them."""
    deadline = time.monotonic() + seconds
    while True:
        with connect(url, "5s") as connection:
            if release.canary:
                scored, failed = count_canary(connection, [release])
            else:
                query = "SELECT count(*), 0 FROM predictions WHERE release_id = %s"
                scored, failed = connection.execute(query, [release.id]).fetchone()
        if failed:
            raise NotWorkingError(
                f"Version {release.canary} is on trial but failed to score {failed} purchases, which"
                f" the champion answered. Stop the trial with: rollback {release.canary}"
            )
        if scored:
            return f"It works: {scored} purchases scored so far."
        if time.monotonic() > deadline:
            return f"No purchase arrived within {seconds:.0f} seconds, so it is not proven to work yet."
        time.sleep(0.5)


def _registry(config: dict):
    # Imported here, because it takes seconds. A rollback must not wait for it.
    import mlflow

    mlflow.set_tracking_uri(config["tracking_uri"])
    return mlflow.MlflowClient(), f"fraud-{config['name']}"


def _alias(client, name: str, alias: str) -> str | None:
    version = client.get_registered_model(name).aliases.get(alias)
    return version and str(version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Change which model answers.")
    commands = parser.add_subparsers(dest="command", required=True)
    for name, text in (
        ("canary", "try a new version on a small share"), ("promote", "make it the champion"),
        ("rollback", "stop a version"), ("status", "only look"),
    ):
        command = commands.add_parser(name, help=text)
        command.add_argument("--config", default="configs/real.yaml")
        if name == "canary":
            command.add_argument("--share", type=float, default=0.1)
            command.add_argument("--version", help="instead of the one with the alias 'candidate'")
        elif name != "status":
            command.add_argument("version")
        if name == "rollback":
            command.add_argument("--reason", default="")
            command.add_argument("--to", help="the version that takes over, if not the last good one")
    args = parser.parse_args()
    url = settings.DATABASE_URL
    releases = Releases(url)

    try:
        if args.command == "status":
            for release in releases.history():
                note = f" ({release.reason})" if release.reason else ""
                print(f"{release.made_at:%Y-%m-%d %H:%M:%S}  {release.action:8} {release.version}: "
                      f"{describe(release)}{note}")
            return
        if args.command == "canary":
            release = canary(releases, load_config(args.config), args.share, args.version)
        elif args.command == "promote":
            release = releases.promote(args.version)
        else:
            release = releases.rollback(args.version, args.reason, args.to)
            if args.version not in {r.version for r in releases.history() if r.action != "rollback"}:
                trial = f" Version {release.canary} is still on trial." if release.canary else ""
                print(f"Nothing was stopped: version {args.version} never ran here. If it arrives, it"
                      f" will be refused.{trial}")
        print(describe(release), flush=True)
    except RefusedError as error:
        sys.exit(f"Refused, nothing has changed: {error}")
    except psycopg.Error as error:
        sys.exit(f"PostgreSQL is not reachable, or the platform has not started yet: {error}")

    # The platform has changed by now. What follows is only bookkeeping and a look at the result.
    try:
        update_registry(releases, load_config(args.config), settings.CHAMPION_FILE)
    except Exception as error:  # noqa: BLE001 - whatever it is, the next step is the same
        sys.exit(f"MLflow could not follow: {error}\nRun the same command again to finish.")
    if args.command != "rollback":
        try:
            print(watch(url, release))
        except NotWorkingError as error:
            sys.exit(str(error))
        except psycopg.Error as error:
            sys.exit(f"The release went through, but PostgreSQL stopped answering: {error}")


if __name__ == "__main__":
    main()
