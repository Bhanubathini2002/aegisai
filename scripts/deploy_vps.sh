#!/usr/bin/env bash
# Deploy/update AegisAI API on the VPS (run ON the server in /opt/aegisai).
# First time: create .env server-side (JWT secret generated there; LLM_* copied
# server-to-server from the existing Grok proxy env — values never enter chat/repo),
# add the Caddy site, validate, reload.
set -euo pipefail
cd /opt/aegisai
git pull --ff-only || true
docker compose -f deploy/docker-compose.vps.yml pull api
docker compose -f deploy/docker-compose.vps.yml up -d
for i in $(seq 1 30); do
  curl -fsS http://127.0.0.1:3410/healthz && break || sleep 2
done
echo
curl -fsS http://127.0.0.1:3410/readyz || true
echo "deploy ok"
