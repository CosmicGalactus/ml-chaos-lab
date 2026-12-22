#!/usr/bin/env bash
# Start the platform with our programs in Kubernetes, or bring a running one up to date.
#
#     deploy/k3d.sh                        the real data, one simulated day per minute
#     DATASET=sample REPLAY_SPEED=7200 deploy/k3d.sh
#
# It can take over from "docker compose up" in the middle of the stream, and give back again:
#
#     k3d cluster delete chaoslab && docker compose up --build -d --wait
set -euo pipefail
cd "$(dirname "$0")/.."
export PROJECT=$PWD DATASET=${DATASET:-real} REPLAY_SPEED=${REPLAY_SPEED:-1440}
export KUBECONFIG=$PWD/.k3d/kubeconfig   # its own file, so other clusters are never touched
node=k3d-chaoslab-server-0
kube() { kubectl --context k3d-chaoslab --namespace chaoslab "$@"; }

# The databases stay in Compose. Our programs must not run twice.
docker compose stop api worker monitor prometheus
docker compose up -d --wait redpanda redis postgres
docker compose build api

mkdir -p .k3d
if ! k3d cluster list chaoslab > /dev/null 2>&1; then
    k3d cluster create --config deploy/k3d.yaml
else
    k3d cluster start chaoslab
fi
k3d kubeconfig get chaoslab > "$KUBECONFIG"
chmod 600 "$KUBECONFIG"
mounted=$(docker inspect "$node" --format '{{range .Mounts}}{{if eq .Destination "/data"}}{{.Source}}{{end}}{{end}}')
if [ "$(basename "$mounted")" != "$DATASET" ]; then
    echo "The cluster was created for the data '$(basename "$mounted")'. Delete it first: k3d cluster delete chaoslab"
    exit 1
fi

# Every version of the code gets its own name. Otherwise Kubernetes would not see a difference.
id=$(docker image inspect ml-chaos-lab --format '{{.Id}}')
image=ml-chaos-lab:${id:7:12}
docker tag ml-chaos-lab "$image"
prometheus=$(sed -n 's/^ *image: \(prom.*\)$/\1/p' deploy/k8s/prometheus.yaml)
docker image inspect "$prometheus" > /dev/null 2>&1 || docker pull "$prometheus"
platform=linux/$(docker version --format '{{.Server.Arch}}')
for name in "$image" "$prometheus"; do   # not "k3d image import", which reports success even if it failed
    if ! docker exec "$node" ctr -n k8s.io images ls -q | grep -q "$name"; then
        docker save --platform "$platform" "$name" | docker exec -i "$node" ctr -n k8s.io images import - > /dev/null
    fi
done

kubectl kustomize deploy | sed "s|ml-chaos-lab:dev|$image|" | kube apply -f - > /dev/null
for program in deployment/prometheus statefulset/worker statefulset/monitor deployment/api; do
    if ! kube rollout status "$program" --timeout 90s; then
        kube get pods
        kube logs "$program" --previous --tail 20 || kube logs "$program" --tail 20 || true
        echo "FAILED: $program does not start. Going back to the version before, if there is one."
        for each in statefulset/worker statefulset/monitor deployment/api; do
            kube rollout undo "$each" 2> /dev/null || echo "$each has no earlier version"
        done
        exit 1
    fi
done
docker image rm "$image" > /dev/null   # the cluster has its own copy now

PROMETHEUS_URL=http://$node:30900 docker compose up -d --wait --no-deps grafana
docker compose up -d --no-deps replay
echo "Running $image in Kubernetes. Dashboard: http://localhost:3000"
