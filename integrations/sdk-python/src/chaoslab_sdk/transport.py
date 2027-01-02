"""One HTTP client per sender. A lost acknowledgement is safe to retry by event ID."""

from time import sleep

import httpx

MAX_BODY = 1024**2
PREFIX = b'{"items":['
SUFFIX = b"]}"


def _statuses(response: httpx.Response, count: int) -> list[int]:
    if response.status_code != 200:
        # Only the batch endpoint's indexed response can confirm an individual write.
        return [response.status_code if response.status_code >= 300 else 503] * count
    results = response.json()["results"]
    if not isinstance(results, list) or len(results) != count:
        raise ValueError("expected one result per event")
    codes = {}
    for result in results:
        index, status = result["index"], result["status"]
        if type(index) is not int or type(status) is not int:
            raise ValueError("invalid acknowledgement")
        codes[index] = status
    return [codes[i] for i in range(count)]


def deliver(client: httpx.Client, items: list[bytes], attempts: int) -> tuple[int, int]:
    """Return (delivered, retried items). Retry only unconfirmed/transient writes."""
    confirmed = retries = 0
    for attempt in range(attempts):
        delay = min(0.1 * 2**attempt, 2.0)
        try:
            response = client.post(
                "/api/v1/events/batch", content=PREFIX + b",".join(items) + SUFFIX
            )
            codes = _statuses(response, len(items))
            hint = response.headers.get("Retry-After", "")
            if hint.isdecimal():
                delay = max(delay, min(float(hint), 10.0))
        except (httpx.HTTPError, KeyError, TypeError, ValueError):
            codes = [503] * len(items)
        confirmed += sum(code in (200, 201) for code in codes)
        items = [
            item
            for item, code in zip(items, codes, strict=True)
            if code in (408, 429) or 500 <= code < 600
        ]
        if not items or attempt + 1 == attempts:
            break
        retries += len(items)
        sleep(delay)
    return confirmed, retries
