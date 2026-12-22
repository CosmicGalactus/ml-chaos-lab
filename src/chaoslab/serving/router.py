"""Decides which model answers a purchase. The stream worker and the API both use this.

While a new version is on trial, it answers a small share of the purchases, so a bad one can do
little harm. But both versions score every purchase: judged on its small share alone, a new version
would need weeks to collect enough frauds.
"""

import hashlib
import logging
from collections.abc import Callable
from typing import NamedTuple

from chaoslab.serving.bundle import Bundle
from chaoslab.serving.releases import Release
from chaoslab.serving.scorer import Scorer

log = logging.getLogger("router")


class Answer(NamedTuple):
    """The answer that counts, and what the other version would have said.

    If the version on trial failed, `shadow_version` names it and there is no `shadow_score`.
    """

    score: float
    alert: bool
    model_version: str
    shadow_version: str | None = None
    shadow_score: float | None = None
    shadow_alert: bool | None = None


def goes_to_canary(txn_id: str, share: float) -> bool:
    """The same purchase always goes the same way: after a crash, in any worker and in the API.

    Split by purchase, not by card: fraud comes in bursts on one card, and this way a blind new
    version never gets a whole burst.
    """
    number = int.from_bytes(hashlib.sha256(txn_id.encode()).digest()[:8])
    return number / 2**64 < share


class Router:
    def __init__(self) -> None:
        self._open: dict[str, Scorer | None] = {}  # None: it could not be opened

    def answer(
        self, release: Release, load: Callable[[str], Bundle], purchases: list[tuple[str, dict]]
    ) -> list[Answer]:
        """One answer for each (id, features), in the same order."""
        scorers = self._scorers(release, load)
        if not purchases:
            return []
        features = [seen for _, seen in purchases]
        champion = scorers[release.champion].score(features)
        if release.canary is None:
            return [Answer(*result, release.champion) for result in champion]
        canary = _try(scorers[release.canary], features)
        if canary is None:
            return [Answer(*result, release.champion, release.canary) for result in champion]
        return [
            Answer(*new, release.canary, release.champion, *old)
            if goes_to_canary(txn_id, release.share)
            else Answer(*old, release.champion, release.canary, *new)
            for (txn_id, _), old, new in zip(purchases, champion, canary, strict=True)
        ]

    def _scorers(self, release: Release, load: Callable[[str], Bundle]) -> dict[str, Scorer | None]:
        """The models of this release. Those of earlier ones are closed."""
        scorers = {v: self._open[v] for v in (release.champion, release.canary) if v in self._open}
        if scorers.get(release.champion) is None:
            scorers[release.champion] = Scorer.open(load(release.champion))
        if release.canary and release.canary not in scorers:
            bundle = load(release.canary)  # if PostgreSQL fails here, the program ends as always
            scorers[release.canary] = _try_to_open(bundle)
        self._open = scorers  # replaced as a whole, because the API answers in several threads
        return scorers


# A version on trial may fail in any way. That must never stop the champion.


def _try_to_open(bundle: Bundle) -> Scorer | None:
    try:
        return Scorer.open(bundle)
    except Exception:
        log.exception("version %s cannot be opened, so the champion answers", bundle.version)
        return None


def _try(scorer: Scorer | None, features: list[dict]) -> list[tuple[float, bool]] | None:
    try:
        return scorer and scorer.score(features)
    except Exception:
        log.exception("version %s failed, so the champion answers", scorer.info["version"])
        return None
