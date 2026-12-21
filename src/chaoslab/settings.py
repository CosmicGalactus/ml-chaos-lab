"""Where to find everything. Compose sets these; the defaults suit running outside Docker.

The defaults say 127.0.0.1 because compose opens its ports only there. On a Mac, "localhost"
tries IPv6 first, which would be refused.
"""

import os

KAFKA_SERVERS = os.environ.get("KAFKA_SERVERS", "127.0.0.1:19092")
REDIS_URL = os.environ.get("REDIS_URL", "redis://127.0.0.1:6379/0")
DATABASE_URL = os.environ.get(
    "DATABASE_URL", "postgresql://chaoslab:chaoslab@127.0.0.1:5432/chaoslab"
)
MODEL_DIR = os.environ.get("MODEL_DIR", "models/serving")
DATA_DIR = os.environ.get("DATA_DIR", "data/processed/real")
REPLAY_SPEED = float(os.environ.get("REPLAY_SPEED", "1440"))  # one simulated day per minute
