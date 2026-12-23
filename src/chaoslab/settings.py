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
# The model that a fresh platform starts with. Later ones come from PostgreSQL.
CHAMPION_FILE = os.environ.get("CHAMPION_FILE", "models/serving/champion.zip")
DATA_DIR = os.environ.get("DATA_DIR", "data/processed/real")
# A fault that is injected on purpose, if there is one. See src/chaoslab/chaos.
FAULT_FILE = os.environ.get("FAULT_FILE", "experiments/active/fault.json")
REPLAY_SPEED = float(os.environ.get("REPLAY_SPEED", "1440"))  # one simulated day per minute
# Where Prometheus reads the metrics. Each container opens it to its own private network only.
METRICS_HOST = os.environ.get("METRICS_HOST", "127.0.0.1")
WORKER_METRICS_PORT, MONITOR_METRICS_PORT, RECOVERY_METRICS_PORT = 9100, 9101, 9102
# "ai" means that recovery waits for the answer of the investigator. Otherwise simple rules decide.
DIAGNOSIS = os.environ.get("DIAGNOSIS", "rules")
# Anything else than "on" means that a human has to act. So a spelling mistake does no harm.
AUTOMATIC_RECOVERY = os.environ.get("AUTOMATIC_RECOVERY", "on") == "on"
# The investigator never sends a paid request unless this is above 0. It counts everything it has ever spent.
AI_LIMIT_DOLLARS = float(os.environ.get("AI_LIMIT_DOLLARS", "0"))
AI_MODEL = os.environ.get("AI_MODEL", "claude-opus-5-6")
