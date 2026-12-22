"""Docker Compose and Kubernetes describe the same platform twice, so check that they agree."""

import re
import subprocess
from pathlib import Path

import pytest
import yaml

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


def test_only_the_replay_can_see_the_faults():
    """Whoever has to find the cause must not be able to look it up."""
    settings = dict(line.split("=", 1) for line in (ROOT / "deploy/platform.env").read_text().splitlines() if "=" in line and line[0] != "#")
    assert settings["FAULT_FILE"].startswith("/faults/")
    assert [n for n, s in COMPOSE.items() if any(":/faults:ro" in str(v) for v in s.get("volumes", []))] == ["replay"]
    assert "faults" not in str(CLUSTER["volumes"])


def test_nothing_is_reachable_from_outside_this_computer():
    ports = [port for service in COMPOSE.values() for port in service.get("ports", [])]
    ports += [entry["port"] for entry in CLUSTER["ports"]]
    assert ports and all(port.startswith("127.0.0.1:") for port in ports)
    assert CLUSTER["kubeAPI"]["hostIP"] == "127.0.0.1"


def test_the_cluster_opens_the_ports_that_its_services_listen_on():
    inside = {str(p["nodePort"]) for o in OBJECTS if o["kind"] == "Service" for p in o["spec"]["ports"] if "nodePort" in p}
    assert inside == {entry["port"].rsplit(":", 1)[1] for entry in CLUSTER["ports"]}


def test_the_start_script_stops_exactly_the_programs_that_move():
    """Otherwise the same worker would run twice, or a port would already be in use."""
    script = (ROOT / "deploy/k3d.sh").read_text()
    [stopped] = re.findall(r"^docker compose stop (.*)$", script, re.MULTILINE)
    assert set(stopped.split()) == set(PROGRAMS)
    subprocess.run(["bash", "-n", ROOT / "deploy/k3d.sh"], check=True)
