"""Exercise the local Compose project with a fresh example database."""

import argparse
import json
import os
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8080/api/v1"
FIXTURES = Path(__file__).parent / "contracts/tests/fixtures"


def request(path, expected, body=None):
    headers = {
        "Authorization": "Bearer " + os.environ["CHAOSLAB_TOKEN_CHURN"],
        "Content-Type": "application/json",
    }
    with urlopen(Request(BASE + path, data=body, headers=headers), timeout=10) as result:
        assert result.status == expected, (path, result.status)
        return json.load(result)


def main():
    if not __debug__:
        raise RuntimeError("smoke assertions require Python without -O")
    parser = argparse.ArgumentParser()
    parser.add_argument("--replay", action="store_true", help="verify existing data after restart")
    replay = parser.parse_args().replay
    for kind in ("prediction", "label"):
        event = (FIXTURES / f"{kind}.json").read_bytes()
        if not replay:
            assert request(f"/{kind}s", 201, event)["status"] == "created"
        assert request(f"/{kind}s", 200, event)["status"] == "duplicate"

    query = {
        "environment": "staging",
        "model_version": "churn-v1",
        "start": "2026-01-01T00:00:00Z",
        "end": "2026-02-01T00:00:00Z",
    }
    path = "/projects/customer-churn/summary?"
    # Use the collector clock so a host/VM clock difference cannot hide a recent write.
    current = request(path + urlencode(query), 200)
    assert current["matched"] == current["predictions"] == 1
    assert current["unavailable"]["recall"] == "insufficient_samples"
    query["as_of"] = current["as_of"]
    assert request(path + urlencode(query), 200) == current
    print("One matched prediction, duplicate retries ignored, historical summary reproduced.")


if __name__ == "__main__":
    main()
