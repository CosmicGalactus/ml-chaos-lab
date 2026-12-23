"""Ask the running Grafana for every number on the dashboard, and name the ones that are missing.

A mistyped query or a service that Prometheus cannot reach would only leave a panel empty.

    python deploy/check_dashboard.py [--skip drift_psi]
"""

import argparse
import json
import sys
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

GRAFANA = "http://localhost:3000/api/datasources/proxy/uid/prometheus/api/v1/query?"
DASHBOARD = Path(__file__).parent / "grafana/dashboards/chaoslab.json"
SERVICES = ("worker", "monitor", "recovery", "api", "redpanda")


def ask(query: str) -> list:
    with urllib.request.urlopen(GRAFANA + urllib.parse.urlencode({"query": query})) as answer:
        return json.load(answer)["data"]["result"]


def ever(query: str) -> str:
    """Looks back ten minutes, because some numbers rightly disappear when the stream ends.

    The comparison drops "not a number", which is no answer. No number here is ever below zero.
    """
    return f"last_over_time((({query.replace('$__rate_interval', '1m')}) >= 0)[10m:5s])"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip", action="append", default=[], help="leave out queries with this text")
    skip, failed = parser.parse_args().skip, 0
    panels = json.loads(DASHBOARD.read_text())["panels"]
    panels += [panel for row in panels for panel in row.get("panels", [])]  # those in folded rows
    queries = {(p["title"], ever(t["expr"])) for p in panels for t in p.get("targets", [])}
    # A service that keeps crashing is up for a moment after every start, so it must have been up
    # every time Prometheus looked. It looks every 5 seconds, but not at all while a container is gone.
    queries |= {
        (f"Service {name}",
         f"min_over_time({up}[30s]) == 1 and count_over_time({up}[30s]) >= 5")
        for name, up in ((name, f'up{{job="{name}"}}') for name in SERVICES)
    }
    for title, query in sorted(queries):
        if any(text in query for text in skip):
            continue
        try:
            problem = "" if ask(query) else "no data"
        except urllib.error.HTTPError as error:
            problem = f"refused: {error.read().decode()[:200]}"
        failed += bool(problem)
        print(f"{'MISSING' if problem else 'ok':8} {title}: {query[:100]} {problem}")
    sys.exit(f"{failed} queries without an answer" if failed else 0)


if __name__ == "__main__":
    main()
