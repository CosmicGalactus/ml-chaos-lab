import argparse
import asyncio
import json
from pathlib import Path

import yaml
from pydantic import TypeAdapter

from .config import Experiment, Registry, Row
from .run import run


def main():
    parser = argparse.ArgumentParser(description="Run a paired staging replay")
    for arg in ("targets", "experiment", "input", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    try:
        registry = Registry.model_validate(yaml.safe_load(args.targets.read_text()))
        plan = Experiment.model_validate(yaml.safe_load(args.experiment.read_text()))
        rows = TypeAdapter(list[Row]).validate_json(args.input.read_bytes())
        args.output.mkdir(parents=True, exist_ok=True)
        report = asyncio.run(run(registry, plan, rows))
        folder = args.output / report["run_id"]
        folder.mkdir()
        (folder / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        lines = ["Paired staging replay (monthly charges ×100)", ""]
        for key, value in report.items():
            lines.append(
                f"{key.replace('_', ' ').capitalize()} = {value if value is not None else 'n/a'}"
            )
        lines.append(
            "Score changes measure model sensitivity. Detection and recovery require separate evidence."
        )
        (folder / "summary.txt").write_text("\n".join(lines) + "\n")
    except (ValueError, yaml.YAMLError, OSError):
        parser.error(
            "Check the staging registry, replay budget, sanitized inputs and output directory."
        )
    print(folder, report["status"])
    return 0 if report["status"] == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
