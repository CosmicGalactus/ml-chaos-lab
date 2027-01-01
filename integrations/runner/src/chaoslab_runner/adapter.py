import asyncio
import json
import re
from dataclasses import dataclass
from time import monotonic
from typing import Literal

import httpx

from .config import Target

type Failure = Literal[
    "missing_field",
    "invalid_score",
    "invalid_class",
    "invalid_version",
    "non_json",
    "timeout",
    "rejected",
    "http_error",
    "transport_error",
    "oversized",
]


@dataclass(frozen=True)
class Result:
    elapsed_ms: float
    error: Failure | None = None
    version: str | None = None
    score: float | None = None
    decision: int | None = None


def _read(data, path):
    for key in path.split("."):
        if not isinstance(data, dict) or key not in data:
            return None
        data = data[key]
    return data


async def predict(client: httpx.AsyncClient, target: Target, features: dict) -> Result:
    start = monotonic()

    def elapsed():
        return (monotonic() - start) * 1000

    try:
        body = {dest: features[src] for src, dest in target.request_fields.items()}
    except KeyError:
        return Result(elapsed(), "missing_field")
    try:
        async with (
            asyncio.timeout(target.timeout_seconds),
            client.stream(
                "POST", target.base_url + target.predict_path, json=body, follow_redirects=False
            ) as response,
        ):
            if response.status_code in target.rejection_codes:
                return Result(elapsed(), "rejected")
            if not response.is_success:
                return Result(elapsed(), "http_error")
            raw = bytearray()
            async for chunk in response.aiter_bytes():
                if len(raw) + len(chunk) > 65536:
                    return Result(elapsed(), "oversized")
                raw.extend(chunk)
    except (TimeoutError, httpx.TimeoutException):
        return Result(elapsed(), "timeout")
    except httpx.HTTPError:
        return Result(elapsed(), "transport_error")
    try:
        data = json.loads(raw)
    except (ValueError, RecursionError):
        return Result(elapsed(), "non_json")
    fields = target.response_fields
    version = _read(data, fields.model_version)
    if version is None:
        return Result(elapsed(), "missing_field")
    if not isinstance(version, str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", version):
        return Result(elapsed(), "invalid_version")
    score, decision = _read(data, fields.score), _read(data, fields.predicted_class)
    if score is None or decision is None:
        return Result(elapsed(), "missing_field", version)
    if type(score) not in (int, float) or not 0 <= score <= 1:
        return Result(elapsed(), "invalid_score", version)
    if type(decision) not in (int, bool) or decision not in (0, 1):
        return Result(elapsed(), "invalid_class", version)
    return Result(elapsed(), None, version, float(score), int(decision))
