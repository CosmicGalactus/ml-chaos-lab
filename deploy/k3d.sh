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
programs="deployment/prometheus statefulset/worker statefulset/monitor deployment/api"
kube() { kubectl --context k3d-chaoslab --namespace chaoslab "$@"; }
fail() { echo "FAILED: $1" >&2; exit 1; }

# Everything that can go wrong without touching a running platform comes first.
for tool in docker k3d kubectl; do command -v $tool > /dev/null || fail "$tool is not installed"; done
if docker network inspect $network > /dev/null 2>&1; then
    docker network inspect $network | grep -q '"172.30.0.0/24"' ||
        fail "the network is from an older version. Run once, it keeps all data: docker compose down"
fi
if docker inspect $node > /dev/null 2>&1; then
    mounted=$(docker inspect $node --format '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Source}}{{end}}{{end}}')
    [ "$(basename "$mounted")" = "$DATASET" ] ||
        fail "the cluster has the data '$(basename "$mounted")'. Delete it first: k3d cluster delete chaoslab"
fi
BUILDX_NO_DEFAULT_ATTESTATIONS=1 docker compose build api   # they contain the time, so nothing would ever be unchanged

# The databases stay in Compose. Our programs must not run twice.
docker compose stop api worker monitor prometheus
docker compose up -d --wait redpanda redis postgres
mkdir -p .k3d
if docker inspect $node > /dev/null 2>&1; then
    k3d cluster start chaoslab
else
    rm -f .k3d/working.yaml
    k3d cluster create --config deploy/k3d.yaml
fi
k3d kubeconfig get chaoslab > "$KUBECONFIG"
chmod 600 "$KUBECONFIG"
for _ in $(seq 60); do kube get --raw /readyz > /dev/null 2>&1 && break; sleep 1; done

# Every version of the code gets its own name. Otherwise Kubernetes would not see a difference.
id=$(docker image inspect ml-chaos-lab --format '{{.Id}}')
image=ml-chaos-lab:${id:7:12}
docker tag ml-chaos-lab "$image"
prometheus=$(sed -n 's/^ *image: \(prom.*\)$/\1/p' deploy/k8s/prometheus.yaml)
docker image inspect "$prometheus" > /dev/null 2>&1 || docker pull "$prometheus"
platform=linux/$(docker version --format '{{.Server.Arch}}')
for name in "$image" "$prometheus"; do   # not "k3d image import", which reports success even if it failed
    if ! docker exec $node ctr -n k8s.io images ls -q | grep -q "$name"; then
        docker save --platform "$platform" "$name" | docker exec -i $node ctr -n k8s.io images import - > /dev/null
    fi
done
docker image rm "$image" > /dev/null   # the cluster has its own copy now

start() {
    kube apply -f "$1" > /dev/null
    for program in $programs; do
        kube rollout status "$program" --timeout 90s || return 1
    done
}
kubectl kustomize deploy | sed "s|ml-chaos-lab:dev|$image|" > .k3d/new.yaml
if ! start .k3d/new.yaml; then
    broken=$program
    kube get pods
    kube logs "$broken" --previous --tail 20 || kube logs "$broken" --tail 20 || true
    # Not "kubectl rollout undo": it goes back to the version before, whether or not that one worked.
    [ -f .k3d/working.yaml ] || fail "$broken does not start, and there is no earlier version to go back to"
    echo "$broken does not start. Going back to the last version that did."
    start .k3d/working.yaml || fail "the last working version does not start either"
    fail "the new version of $broken does not start. The last working one runs again"
fi
mv .k3d/new.yaml .k3d/working.yaml

PROMETHEUS_URL=http://$node:30900 docker compose up -d --wait --no-deps grafana
docker compose up -d --no-deps replay
echo "Running $image in Kubernetes. Dashboard: http://localhost:3000"
