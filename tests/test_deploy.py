"""Docker Compose and Kubernetes describe the same platform twice, so check that they agree."""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from chaoslab.chaos.inject import FAULT_FILE

ROOT = Path(__file__).parents[1]
COMPOSE = yaml.safe_load((ROOT / "compose.yaml").read_text())["services"]
CLUSTER = yaml.safe_load((ROOT / "deploy/k3d.yaml").read_text())
FILES = yaml.safe_load((ROOT / "deploy/kustomization.yaml").read_text())
OBJECTS = [o for file in FILES["resources"] for o in yaml.safe_load_all((ROOT / "deploy" / file).read_text())]
PROGRAMS = {o["metadata"]["name"]: o["spec"]["template"]["spec"] for o in OBJECTS if "template" in o.get("spec", {})}


def megabytes(size):
    return int(size.lower().removesuffix("i").removesuffix("m"))


@pytest.mark.parametrize("name", PROGRAMS)
def test_a_program_is_the_same_in_both(name):
    [container], service = PROGRAMS[name]["containers"], COMPOSE[name]
    assert container["image"].removesuffix(":dev") == service["image"]
    assert container.get("command") == service.get("command") or name == "prometheus"
    assert megabytes(container["resources"]["limits"]["memory"]) == megabytes(service["mem_limit"])
    if name != "prometheus":
        assert container["envFrom"] == [{"configMapRef": {"name": "platform"}}]
        assert service["env_file"] == "deploy/platform.env"


@pytest.mark.parametrize("name", COMPOSE)
def test_containers_have_few_rights(name):
    """So a hole in one of them gives an attacker as little as possible."""
    service = COMPOSE[name]
    assert service["cap_drop"] == ["ALL"] and "cap_add" not in service and "privileged" not in service
    assert service["security_opt"] == ["no-new-privileges:true"]
    assert service["read_only"] is (name != "redpanda")
    # These two images would start as root. The others name a normal user themselves.
    assert name not in ("redis", "postgres") or service["user"] == name


def test_the_docker_image_installs_exactly_the_listed_packages():
    """Everything with a fixed version, and nothing else. Otherwise a new build could differ."""
    lines = [line for line in (ROOT / "requirements-serving.txt").read_text().splitlines() if line and line[0] != "#"]
    assert lines and all(re.fullmatch(r"[\w.-]+==[\w.]+", line) for line in lines)
    assert "--no-deps -r requirements-serving.txt && pip check" in (ROOT / "Dockerfile").read_text()


@pytest.mark.parametrize("name", PROGRAMS)
def test_programs_in_the_cluster_have_few_rights(name):
    pod = PROGRAMS[name]
    assert pod["automountServiceAccountToken"] is False
    assert pod["securityContext"]["runAsNonRoot"] is True
    assert pod["containers"][0]["securityContext"] == {
        "allowPrivilegeEscalation": False, "readOnlyRootFilesystem": True, "capabilities": {"drop": ["ALL"]},
    }


def test_the_cluster_finds_the_databases_where_compose_puts_them():
    in_cluster = {
        o["metadata"]["name"]: o["endpoints"][0]["addresses"][0] for o in OBJECTS if o["kind"] == "EndpointSlice"
    }
    assert in_cluster == {
        name: COMPOSE[name]["networks"]["default"]["ipv4_address"] for name in ("redpanda", "redis", "postgres")
    }


def test_the_settings_behind_kill_9_loses_nothing_are_there():
    """Without one of these, everything still seems to work, and data is lost in the next crash."""
    redpanda = yaml.safe_load((ROOT / "compose.yaml").read_text())["configs"]["redpanda"]["content"]
    assert yaml.safe_load(redpanda) == {
        "write_caching_default": "false", "enable_transactions": False, "storage_min_free_bytes": 2**30,
        "enable_metrics_reporter": False, "group_initial_rebalance_delay": 0,
    }
    assert "--unsafe-bypass-fsync=false" in COMPOSE["redpanda"]["command"]
    assert COMPOSE["redis"]["command"] == ["redis-server", "--appendonly", "yes"]
    for name, service in COMPOSE.items():
        assert service["restart"] == ("on-failure" if name == "replay" else "unless-stopped")
    for name in ("redpanda", "redis", "postgres"):
        assert any(str(volume).startswith(f"{name}:") for volume in COMPOSE[name]["volumes"])


def test_a_fault_reaches_the_replay():
    """The injector writes a file here, and the replay reads it in its container."""
    [inside] = re.findall(r"^FAULT_FILE=(.*)$", (ROOT / "deploy/platform.env").read_text(), re.MULTILINE)
    [mount] = [volume for volume in COMPOSE["replay"]["volumes"] if ":/faults" in volume]
    host, container, _ = mount.split(":")
    assert Path(host) / Path(inside).relative_to(container) == FAULT_FILE


def test_only_the_replay_can_see_the_faults():
    """Whoever has to find the cause must not be able to look it up."""
    settings = dict(line.split("=", 1) for line in (ROOT / "deploy/platform.env").read_text().splitlines() if "=" in line and line[0] != "#")
    assert settings["FAULT_FILE"].startswith("/faults/")
    assert [n for n, s in COMPOSE.items() if any(":/faults:ro" in str(v) for v in s.get("volumes", []))] == ["replay"]
    assert "faults" not in str(CLUSTER["volumes"])


def test_recovery_reaches_nothing_but_the_database():
    """One day, an AI makes the diagnosis there. It must not find any files, faults or models."""
    assert COMPOSE["recovery"]["volumes"] == [] and "ports" not in COMPOSE["recovery"]
    assert [v["name"] for v in PROGRAMS["recovery"]["volumes"]] == ["tmp"]
    assert set(COMPOSE["recovery"]["depends_on"]) == {"postgres"}


@pytest.mark.parametrize("value, acts", [("on", True), ("off", False), ("OFF", False), ("false", False), ("", False)])
def test_a_misspelled_switch_never_lets_it_act(value, acts):
    code = "from chaoslab import settings; print(settings.AUTOMATIC_RECOVERY)"
    env = {**os.environ, "AUTOMATIC_RECOVERY": value}
    said = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True)
    assert said.stdout.strip() == str(acts)
    assert "\nAUTOMATIC_RECOVERY=on\n" in (ROOT / "deploy/platform.env").read_text()


def test_websites_cannot_read_the_numbers():
    """A website that someone visits here runs on this computer, too. By default, Prometheus would let
    it read everything. Grafana only answers to its own name, except for one page."""
    assert "ports" not in COMPOSE["prometheus"]
    for arguments in (COMPOSE["prometheus"]["command"], PROGRAMS["prometheus"]["containers"][0]["args"]):
        assert "--web.cors.origin=none" in arguments
    assert COMPOSE["grafana"]["environment"]["GF_SERVER_ENFORCE_DOMAIN"] == "true"
    assert COMPOSE["grafana"]["environment"]["GF_METRICS_ENABLED"] == "false"
    assert not any("30900" in entry["port"] for entry in CLUSTER["ports"])


def test_nothing_is_reachable_from_outside_this_computer():
    ports = [port for service in COMPOSE.values() for port in service.get("ports", [])]
    ports += [entry["port"] for entry in CLUSTER["ports"]]
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)
    assert CLUSTER["kubeAPI"]["hostIP"] == "127.0.0.1"


def test_the_cluster_opens_the_ports_that_its_services_listen_on():
    inside = {o["metadata"]["name"]: str(p["nodePort"]) for o in OBJECTS if o["kind"] == "Service"
              for p in o["spec"]["ports"] if "nodePort" in p}
    assert [entry["port"].rsplit(":", 1)[1] for entry in CLUSTER["ports"]] == [inside["api"]]
    assert f"PROMETHEUS_URL=http://$node:{inside['prometheus']}" in (ROOT / "deploy/k3d.sh").read_text()


def test_the_start_script_stops_exactly_the_programs_that_move():
    """Otherwise the same worker would run twice, or a port would already be in use."""
    script = (ROOT / "deploy/k3d.sh").read_text()
    [stopped] = re.findall(r"^docker compose stop (.*)$", script, re.MULTILINE)
    assert set(stopped.split()) == set(PROGRAMS)
    subprocess.run(["bash", "-n", ROOT / "deploy/k3d.sh"], check=True)


# ---- the start script for Kubernetes, with harmless stand-ins for docker, k3d and kubectl ---------

DOCKER = r"""
case "$*" in
  "network inspect"*) echo '"172.30.0.0/24"' ;;
  "inspect k3d-chaoslab-server-0 --format"*) echo /somewhere/real ;;
  "image inspect ml-chaos-lab --format"*) echo sha256:222222222222222222 ;;
  "version --format"*) echo arm64 ;;
  "exec "*"images ls -q"*) echo ml-chaos-lab:222222222222; echo prom/prometheus ;;
esac"""


@pytest.fixture
def start_cluster(tmp_path):
    """Runs the script in a copy of the project. `kubectl` holds what the stand-in for it does."""
    for name in ("deploy", "compose.yaml"):
        (tmp_path / name).symlink_to(ROOT / name)
    (tmp_path / ".k3d").mkdir()
    (tmp_path / ".k3d/working.yaml").write_text("the last one that worked")

    def run(kubectl, k3d="", docker=DOCKER):
        for name, content in (("docker", docker), ("k3d", k3d), ("kubectl", kubectl), ("sleep", "")):
            program = tmp_path / "bin" / name
            program.parent.mkdir(exist_ok=True)
            program.write_text(f'#!/bin/bash\necho "{name} $*" >> "{tmp_path}/calls"\n{content}\n')
            program.chmod(0o755)
        # A real copy of the script, because it goes to the folder above its own.
        script = tmp_path / "scripts/k3d.sh"
        script.parent.mkdir(exist_ok=True)
        script.write_text((ROOT / "deploy/k3d.sh").read_text())
        path = f"{tmp_path}/bin:/usr/bin:/bin"
        done = subprocess.run(
            ["bash", script], env={"PATH": path}, capture_output=True, text=True, timeout=30, check=False
        )
        return done.returncode, done.stdout + done.stderr, (tmp_path / ".k3d/working.yaml").read_text()

    return run


def test_a_new_version_that_starts_becomes_the_one_to_go_back_to(start_cluster):
    code, says, working = start_cluster('case "$*" in "kustomize deploy") echo "image: ml-chaos-lab:dev" ;; esac')
    assert code == 0 and "Running ml-chaos-lab:222222222222" in says
    assert working == "image: ml-chaos-lab:222222222222\n"


@pytest.mark.parametrize("refused, problem", [
    ("apply -f .k3d/new.yaml", "Kubernetes refuses the new version"),
    ("rollout status statefulset/worker", "the new version of statefulset/worker does not start"),
])
def test_a_version_that_is_refused_or_does_not_start_is_never_reported_as_running(
    start_cluster, tmp_path, refused, problem
):
    """Refused, for example, because of a field that Kubernetes cannot change later."""
    code, says, working = start_cluster(f"""case "$*" in
        *"apply -f .k3d/working.yaml"*) touch {tmp_path}/back ;;
        *"{refused}"*) [ -f {tmp_path}/back ] || exit 1 ;;
        esac""")
    assert code == 1 and "Running" not in says and f"FAILED: {problem}. The last working one runs again" in says
    assert working == "the last one that worked"


def test_a_cluster_whose_prometheus_is_still_open_is_refused(start_cluster, tmp_path):
    """Its ports were fixed when it was made, so bringing it up to date would not close this one."""
    old = DOCKER.replace("esac", '  "port "*) echo "30900/tcp -> 127.0.0.1:9090" ;;\nesac')
    code, says, _ = start_cluster("", docker=old)
    assert code == 1 and "older version" in says and "k3d cluster delete" in says
    assert "compose stop" not in (tmp_path / "calls").read_text()  # the platform goes on


def test_if_the_cluster_cannot_be_created_it_says_how_to_go_on(start_cluster):
    code, says, _ = start_cluster("", k3d='[ "$2" != start ] || exit 1')
    assert code == 1 and "DATASET=real REPLAY_SPEED=1440 docker compose up -d" in says


def test_the_lines_that_keep_a_promise_are_still_there():
    """Everything seems to work without them, too."""
    dockerfile = (ROOT / "Dockerfile").read_text()
    assert "USER app" in dockerfile.split("COPY src src")[1]
    assert "GF_AUTH_ANONYMOUS_ORG_ROLE" not in COMPOSE["grafana"]["environment"]  # then visitors may only look
    for name in ("worker", "monitor", "recovery"):
        assert "livenessProbe" in PROGRAMS[name]["containers"][0]  # a program that hangs is restarted
    assert "crashLoopBackOff" in (ROOT / "deploy/k3d.yaml").read_text()  # and at once


def test_the_dashboard_has_one_time_zone():
    assert '"browser"' not in (ROOT / "deploy/grafana/dashboards/chaoslab.json").read_text()
