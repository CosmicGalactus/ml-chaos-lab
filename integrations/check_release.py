"""Build once and exercise the candidate wheels in separate fresh virtual environments."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlsplit

LAB = Path(__file__).resolve().parent
CHURN = LAB.parent / "examples/churn-service"
PACKAGES = {
    "contracts": "contracts",
    "sdk": "sdk-python",
    "runner": "runner",
    "collector": "collector",
}


def execute(python, *args, cwd=LAB, log=None):
    return subprocess.run(
        [str(python), "-I", *map(str, args)], cwd=cwd, check=True, text=True, stdout=log
    )


def install(python, *requirements):
    execute(python, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *requirements)
    execute(python, "-m", "pip", "check")


def verify_report(path):
    suites = ET.parse(path).findall("testsuite")
    tests = sum(int(s.attrib["tests"]) for s in suites)
    if not tests or any(
        int(s.attrib[key]) for s in suites for key in ("errors", "skipped", "failures")
    ):
        raise RuntimeError(f"incomplete release suite: {path.name}")
    return tests


def verify(output):
    database = urlsplit(os.environ.get("EXTERNAL_TEST_DATABASE_URL", ""))
    if database.scheme not in ("postgres", "postgresql") or not database.path.endswith("_test"):
        raise SystemExit(
            "Set EXTERNAL_TEST_DATABASE_URL to a disposable PostgreSQL database ending in _test."
        )
    if sys.flags.optimize or os.environ.get("PYTEST_ADDOPTS"):
        raise SystemExit("Run with assertions and without PYTEST_ADDOPTS.")
    output.mkdir(parents=True, exist_ok=False)
    wheels = output / "wheels"
    execute(
        sys.executable,
        "-m",
        "pip",
        "wheel",
        "--disable-pip-version-check",
        "--no-deps",
        "-w",
        wheels,
        *(LAB / folder for folder in PACKAGES.values()),
    )
    artifacts = {}
    for name in PACKAGES:
        (wheel,) = wheels.glob(f"chaoslab_{name}-*.whl")
        artifacts[name] = wheel
    results = {}
    with tempfile.TemporaryDirectory() as temp:
        for name, source in {**PACKAGES, "churn": CHURN}.items():
            print(f"Checking {name}", flush=True)
            environment = Path(temp) / name
            execute(sys.executable, "-m", "venv", environment)
            python = environment / "bin/python"
            if name == "churn":
                install(
                    python,
                    "-r",
                    CHURN / "requirements.txt",
                    "-r",
                    CHURN / "telemetry.txt",
                    "pytest",
                    "httpx2",
                )
            else:
                requirements = [artifacts[name]]
                if name in ("collector", "sdk"):
                    requirements.append(artifacts["contracts"])
                if name == "collector":
                    requirements.extend(["-c", LAB / "collector/requirements.txt", "httpx2"])
                if name == "runner":
                    requirements.extend(["-c", LAB / "runner/requirements.txt"])
                if name == "sdk":
                    requirements.extend(["-c", CHURN / "telemetry.txt"])
                install(python, *requirements, "pytest")
            # No source checkout on sys.path. Validate the installed dependency boundary.
            expected = {name} if name != "churn" else set()
            if name in ("sdk", "collector"):
                expected.add("contracts")
            execute(
                python,
                "-c",
                f"""
from importlib.util import find_spec
names = {list(PACKAGES)!r}
present = {{name for name in names if find_spec('chaoslab_' + name)}}
assert present == {expected!r}, present
assert not any(find_spec(module) for module in ('chaoslab','mlflow','lightgbm','confluent_kafka'))
""",
            )
            report = output / f"{name}.xml"
            execute(
                python,
                "-m",
                "pytest",
                "-q",
                "-ra",
                f"--junitxml={report}",
                "tests",
                cwd=LAB / source,
            )
            results[name] = verify_report(report)
            if name == "sdk":
                with (output / "benchmark.txt").open("w") as log:
                    execute(python, LAB / source / "benchmark.py", log=log)
                print((output / "benchmark.txt").read_text())
            if name == "runner":
                subprocess.run(
                    [environment / "bin/chaoslab-run", "--help"],
                    check=True,
                    stdout=subprocess.DEVNULL,
                )
    manifest = {
        "tests": results,
        "python": sys.version.split()[0],
        "sha256": {w.name: hashlib.sha256(w.read_bytes()).hexdigest() for w in artifacts.values()},
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, type=Path)
    verify(parser.parse_args().output.resolve())
