#!/usr/bin/env bash
# Start the platform with our programs in Kubernetes, or bring a running one up to date.
#
#     deploy/k3d.sh                                          the real data, one simulated day per minute
#     DATASET=sample REPLAY_SPEED=7200 deploy/k3d.sh         give the same settings each time
#
# It can take over from "docker compose up" in the middle of the stream. The README says how to go back.
set -euo pipefail
cd "$(dirname "$0")/.."
export PROJECT=$PWD DATASET=${DATASET:-real} REPLAY_SPEED=${REPLAY_SPEED:-1440}
export KUBECONFIG=$PWD/.k3d/kubeconfig   # its own file, so other clusters are never touched
node=k3d-chaoslab-server-0 network=ml-chaos-lab_default
programs="deployment/prometheus statefulset/worker statefulset/monitor deployment/recovery deployment/api"
kube() { kubectl --context k3d-chaoslab --namespace chaoslab "$@"; }
fail() { echo "FAILED: $1" >&2; exit 1; }

# Everything that can go wrong without touching a running platform comes first.
for tool in docker k3d kubectl; do command -v $tool > /dev/null || fail "$tool is not installed"; done
if docker network inspect $network > /dev/null 2>&1; then
    docker network inspect $network | grep -q '"172.30.0.0/24"' ||
        fail "the network is from an older version of this project. Step 9 in the README says what to do"
fi
if docker inspect $node > /dev/null 2>&1; then
    mounted=$(docker inspect $node --format '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Source}}{{end}}{{end}}')
    [ "$(basename "$mounted")" = "$DATASET" ] ||
        fail "the cluster has the data '$(basename "$mounted")'. Delete it first: k3d cluster delete chaoslab"
    if docker port $node | grep -q 30900; then   # every website could read Prometheus there
        fail "the cluster is from an older version of this project. Delete it first: k3d cluster delete chaoslab"
    fi
fi
BUILDX_NO_DEFAULT_ATTESTATIONS=1 docker compose build api   # they contain the time, so nothing would ever be unchanged

kubernetes=$(sed -n 's/^image: //p' deploy/k3d.yaml)
prometheus=$(sed -n 's/^ *image: \(prom.*\)$/\1/p' deploy/k8s/prometheus.yaml)
for name in "$kubernetes" "$prometheus"; do
    docker image inspect "$name" > /dev/null 2>&1 || docker pull "$name"
done

# The databases stay in Compose. Our programs must not run twice.
go_back="k3d cluster delete chaoslab; DATASET=$DATASET REPLAY_SPEED=$REPLAY_SPEED docker compose up -d"
trap '[ $? = 0 ] || echo "If the platform stands still now: $go_back" >&2' EXIT
docker compose stop api worker monitor recovery prometheus
docker compose up -d --wait redpanda redis postgres
mkdir -p .k3d
if docker inspect $node > /dev/null 2>&1; then
    k3d cluster start chaoslab
else
    rm -f .k3d/working.yaml
    k3d cluster create --config deploy/k3d.yaml
fi
rm -f "$KUBECONFIG"
(umask 077 && k3d kubeconfig get chaoslab > "$KUBECONFIG")   # whoever can read it controls the cluster
for _ in $(seq 60); do kube get --raw /readyz > /dev/null 2>&1 && break; sleep 1; done

# Every version of the code gets its own name. Otherwise Kubernetes would not see a difference.
id=$(docker image inspect ml-chaos-lab --format '{{.Id}}')
image=ml-chaos-lab:${id:7:12}
docker tag ml-chaos-lab "$image"
platform=linux/$(docker version --format '{{.Server.Arch}}')
for name in "$image" "$prometheus"; do   # not "k3d image import", which reports success even if it failed
    if ! docker exec $node ctr -n k8s.io images ls -q | grep -q "$name"; then
        docker save --platform "$platform" "$name" | docker exec -i $node ctr -n k8s.io images import - > /dev/null
    fi
done
docker image rm "$image" > /dev/null   # the cluster has its own copy now

start() {   # "set -e" does not count in here, because it is called from an "if"
    program=""
    kube apply -f "$1" > /dev/null || return 1
    for program in $programs; do
        kube rollout status "$program" --timeout 90s || return 1
    done
}
kubectl kustomize deploy | sed "s|ml-chaos-lab:dev|$image|" > .k3d/new.yaml
if ! start .k3d/new.yaml; then
    problem="Kubernetes refuses the new version"
    if [ "$program" ]; then
        problem="the new version of $program does not start"
        kube get pods
        kube logs "$program" --previous --tail 20 || kube logs "$program" --tail 20 || true
    fi
    # Not "kubectl rollout undo": it goes back to the version before, whether or not that one worked.
    [ -f .k3d/working.yaml ] || fail "$problem, and there is no earlier one to go back to"
    echo "Going back, because $problem."
    start .k3d/working.yaml || fail "the last working version does not start either"
    fail "$problem. The last working one runs again"
fi
mv .k3d/new.yaml .k3d/working.yaml

PROMETHEUS_URL=http://$node:30900 docker compose up -d --wait --no-deps grafana
docker compose up -d --no-deps replay
echo "Running $image in Kubernetes. Dashboard: http://localhost:3000"
