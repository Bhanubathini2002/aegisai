#!/usr/bin/env bash
# Automated rollback: previous image tag (compose) or previous revision (k8s).
set -euo pipefail
if [ "${1:-compose}" = "k8s" ]; then
  kubectl rollout undo deployment/aegisai-api
  kubectl rollout status deployment/aegisai-api
else
  PREVIOUS_TAG="${PREVIOUS_TAG:?set PREVIOUS_TAG to the last known-good image tag}"
  docker compose pull api || true
  AEGIS_IMAGE_TAG="$PREVIOUS_TAG" docker compose up -d api worker
  curl -fsS http://localhost:8000/readyz
fi
echo "rollback complete"
