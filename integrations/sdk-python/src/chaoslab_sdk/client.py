"""Small, best-effort client for an external binary classifier."""

import json
import math
from collections.abc import Iterable, Mapping
from datetime import datetime
from threading import Lock
from typing import Literal

import httpx
from chaoslab_contracts import LabelEvent, PredictionEvent
from chaoslab_contracts.events import Environment, FeatureName, Identifier
from pydantic import TypeAdapter

from .worker import Sender

type LogResult = Literal["queued", "invalid", "filtered", "dropped"]


class ChaosClient:
    """Create after process fork and close on shutdown. Only allowlisted features leave the process."""

    def __init__(
        self,
        *,
        endpoint: str,
        token: str,
        project: str,
        environment: Environment,
        allowed_features: Iterable[str] = (),
        enabled: bool = True,
        queue_size: int = 2000,
        queue_bytes: int = 8 * 1024 * 1024,
        batch_size: int = 50,
        flush_interval: float = 1.0,
        request_timeout: float = 2.0,
        max_attempts: int = 3,
        transport: httpx.BaseTransport | None = None,
    ):
        self._lock = Lock()
        self._counts = {"filtered": 0, "invalid": 0, "features_removed": 0}
        self._sender = None
        if not enabled:
            return
        url = httpx.URL(endpoint)
        if (
            url.scheme not in ("http", "https")
            or not url.host
            or url.userinfo
            or url.query
            or url.fragment
        ):
            raise ValueError(
                "expected HTTP(S) collector URL without credentials, query or fragment"
            )
        if not token or not token.isascii() or not token.isprintable() or " " in token:
            raise ValueError("a bearer token is required")
        if any(
            type(n) is not int or n < 1 for n in (queue_size, queue_bytes, batch_size, max_attempts)
        ):
            raise ValueError("positive integer limits required")
        if (
            batch_size > 100
            or max_attempts > 10
            or any(
                not math.isfinite(t) or t <= 0 or t > 3600
                for t in (flush_interval, request_timeout)
            )
        ):
            raise ValueError("invalid batch, retry or timeout limit")
        if isinstance(allowed_features, str):
            raise TypeError("expected a collection of feature names")
        self._allowed = TypeAdapter(frozenset[FeatureName]).validate_python(list(allowed_features))
        if len(self._allowed) > 64:
            raise ValueError("at most 64 approved features")
        self._scope = {
            "schema_version": 1,
            "project": TypeAdapter(Identifier).validate_python(project),
            "environment": TypeAdapter(Environment).validate_python(environment),
        }
        http = httpx.Client(
            base_url=url,
            headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"},
            timeout=request_timeout,
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )
        self._sender = Sender(
            http, queue_size, queue_bytes, batch_size, flush_interval, max_attempts
        )

    def _increment(self, key: str, count: int = 1):
        with self._lock:
            self._counts[key] += count

    def _send(self, kind: str, fields: dict) -> LogResult:
        if self._sender is None:
            self._increment("filtered")
            return "filtered"
        try:
            if kind == "prediction":
                raw = fields.pop("features")
                if raw is None:
                    raw = {}
                if not isinstance(raw, Mapping):
                    raise TypeError("features must be a mapping")
                selected = {name: raw[name] for name in self._allowed if name in raw}
                self._increment("features_removed", len(raw) - len(selected))
                event = PredictionEvent(
                    **self._scope, **fields, features=selected, task="binary_classification"
                )
            else:
                event = LabelEvent(**self._scope, **fields)
            # Snapshot before returning. Match the collector's per-item JSON size calculation.
            data = json.dumps(
                event.model_dump(mode="json"), ensure_ascii=False, allow_nan=False
            ).encode()
            if len(data) > 65536:
                raise ValueError("event is too large")
            body = b'{"kind":"' + kind.encode() + b'","event":' + data + b"}"
        except Exception:  # noqa: BLE001 - caller mappings may raise arbitrary errors
            self._increment("invalid")
            return "invalid"
        return "queued" if self._sender.put(body) else "dropped"

    def log_prediction(
        self,
        *,
        event_id: str,
        occurred_at: datetime | str,
        model_version: str,
        score: float,
        predicted_class: int,
        threshold: float | None = None,
        features: Mapping | None = None,
        latency_ms: float | None = None,
    ) -> LogResult:
        return self._send(
            "prediction",
            {
                "event_id": event_id,
                "occurred_at": occurred_at,
                "model_version": model_version,
                "score": score,
                "predicted_class": predicted_class,
                "threshold": threshold,
                "features": features,
                "latency_ms": latency_ms,
            },
        )

    def log_label(
        self, *, event_id: str, observed_at: datetime | str, actual_class: int, revision: int = 1
    ) -> LogResult:
        return self._send(
            "label",
            {
                "event_id": event_id,
                "observed_at": observed_at,
                "actual_class": actual_class,
                "revision": revision,
            },
        )

    def stats(self) -> dict:
        with self._lock:
            counts = self._counts.copy()
        if self._sender:
            return counts | self._sender.stats()
        return counts | dict.fromkeys(
            (
                "queued",
                "delivered",
                "failed",
                "dropped",
                "retried",
                "pending",
                "pending_bytes",
                "oldest_age_seconds",
            ),
            0,
        )

    def flush(self, timeout: float = 5.0) -> bool:
        """True when earlier events reached a terminal outcome. Check stats for failures."""
        return self._sender is None or self._sender.flush(timeout)

    def close(self, timeout: float = 5.0) -> bool:
        """Stop accepting work and drain. False means the background sender is still finishing."""
        return self._sender is None or self._sender.flush(timeout, close=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
