"""Loopback-only synthetic score endpoint. No SDK, persistent state or model dependencies."""

import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class Handler(BaseHTTPRequestHandler):
    def do_POST(self):
        if self.path != "/score":
            self.send_error(404)
            return
        row = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        score = min(1.0, row["monthly_fee"] / (120 + row["months_active"]))
        body = json.dumps(
            {
                "version": "fixture-1",
                "result": {"churn_probability": score, "will_leave": score >= 0.65},
            }
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == "__main__":
    with ThreadingHTTPServer(
        ("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 18765), Handler
    ) as server:
        print(server.server_port, flush=True)
        server.serve_forever()
