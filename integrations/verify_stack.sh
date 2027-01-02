#!/usr/bin/env bash
# Only a new random project is ever removed. An optional previous image must already exist locally.
set -euo pipefail
wheels=$(cd "${1:?supply the candidate wheels directory}" && pwd)
cd "$(dirname "$0")"
export COMPOSE_PROJECT_NAME="chaoslab-check-$(openssl rand -hex 10)"
export EXTERNAL_DB_PASSWORD="$(openssl rand -hex 24)"
export EXTERNAL_WRITER_PASSWORD="$(openssl rand -hex 24)"
export CHAOSLAB_TOKEN_CHURN="$(openssl rand -hex 24)"
export COMPOSE_FILE="$PWD/compose.yaml"
export CHURN_TELEMETRY=on
unset COMPOSE_PROFILES PYTHONOPTIMIZE
scratch=$(mktemp -d)
cleanup() {
  docker compose down --volumes
  rm -rf -- "$scratch"
}
trap cleanup EXIT

python -m venv "$scratch/client"
client="$scratch/client/bin/python"
"$client" -m pip install -q -c ../examples/churn-service/telemetry.txt \
  "$wheels"/chaoslab_{contracts,sdk}-*.whl
"$client" -m pip check
docker compose build collector churn
docker compose up -d --no-build --wait --wait-timeout 180
"$client" smoke.py
"$client" sdk-python/smoke_sdk.py

# Keep the same database, reapply v1 and replay the original IDs across image replacement.
docker compose stop collector
docker compose run --rm --no-deps migrate
if [[ -n "${PREVIOUS_COLLECTOR_IMAGE:-}" ]]; then
  docker image inspect "$PREVIOUS_COLLECTOR_IMAGE" > /dev/null
  printf '%s\n' 'services:' '  collector:' '    image: ${PREVIOUS_COLLECTOR_IMAGE}' > "$scratch/previous.yaml"
  docker compose -f compose.yaml -f "$scratch/previous.yaml" up -d --no-deps --no-build --wait --wait-timeout 180 collector
  "$client" smoke.py --replay
  "$client" sdk-python/smoke_sdk.py
  docker compose stop collector
fi
docker compose up -d --no-deps --no-build --force-recreate --wait --wait-timeout 180 collector
"$client" smoke.py --replay
"$client" sdk-python/smoke_sdk.py
