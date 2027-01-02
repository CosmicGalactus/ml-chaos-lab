#!/usr/bin/env bash
# Run from the repository root with the fraud development environment activated.
set -euo pipefail
output=${1:?supply a new report directory}
work=$(mktemp -d "$PWD/integrations/.fraud-check.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
git archive HEAD | tar -x -C "$work"
(
  cd "$work"
  export PYTHONPATH="$PWD/src"
  python -m chaoslab.data.sample
  python -m chaoslab.data.prepare --config configs/sample.yaml
  python -m chaoslab.training.train --config configs/sample.yaml
  python -m chaoslab.serving.export --config configs/sample.yaml
  python -m chaoslab.training.train --config configs/sample.yaml --shuffle-labels
)
python examples/churn-service/side_by_side.py --fraud-root "$work" --output "$output"
