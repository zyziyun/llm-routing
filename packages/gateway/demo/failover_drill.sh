#!/usr/bin/env bash
# Fault-injection drill against a REAL running gateway (uvicorn, not TestClient).
# The frontier tier is a pool of two clouds. The drill takes the preferred one
# down and shows, over HTTP: failover on error, the per-member breaker opening,
# the dead member being skipped, the half-open trial after cooldown, a 503 when
# every member is down, and the same path driven from the edge client.
# No keys, no GPU, no Redis.
#
#   bash demo/failover_drill.sh
set -euo pipefail

cd "$(dirname "$0")/.."
PORT=8138
BASE="http://localhost:$PORT"
EDGE_DIR="$(cd ../edge-client && pwd)"

export PYTHONPATH=src GW_LOG_LEVEL=ERROR
# deepseek is the best value, so it is selected first. sonnet is the backup.
export FRONTIER_POOL_JSON='[
  {"name":"deepseek","backend":"mock","model":"deepseek-chat","price_per_1k":0.0007,"competence":0.95,"base_latency_ms":40},
  {"name":"sonnet","backend":"mock","model":"claude-sonnet-5","price_per_1k":0.006,"competence":0.95,"base_latency_ms":40}
]'
export GW_BREAKER_FAIL_THRESHOLD=3 GW_BREAKER_COOLDOWN_S=3

GW=""
start() {  # start FAIL_MODELS
  GW_MOCK_FAIL_MODELS="$1" uvicorn gateway.app:app --port "$PORT" --log-level error >/tmp/gw_drill.log 2>&1 &
  GW=$!
  until curl -sf "$BASE/healthz" >/dev/null 2>&1; do sleep 0.2; done
}
stop() { kill "$GW" 2>/dev/null || true; wait "$GW" 2>/dev/null || true; }
trap stop EXIT

hr() { printf '%s\n' "------------------------------------------------------------"; }
N=0
# hard: sends a distinct hard prompt (so the cache never answers) and prints one line
hard() {
  N=$((N + 1))
  curl -s -w '\n%{http_code}' -X POST "$BASE/v1/chat/completions" -H "Authorization: Bearer dev-key" \
    -H 'Content-Type: application/json' \
    -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Prove lemma $N step by step and analyze the distributed consistency trade-offs.\"}]}" \
  | python3 -c 'import sys,json
body, code = sys.stdin.read().rsplit("\n", 1)
if code != "200":
    print("  http=%s  %s" % (code, json.loads(body).get("detail")))
else:
    g = json.loads(body)["x_gateway"]
    print("  http=200 tier=%-8s cloud=%-8s failovers=%s" % (g["tier"], g["frontier_cloud"], g["frontier_failovers"]))'
}
metrics() {
  curl -s "$BASE/metrics" | grep -E '^gw_(frontier_member_failures_total|breaker_trips_total)' | grep -v _created | sed 's/^/  /' || true
}

echo "== 1. both clouds healthy: the best-value cloud answers, nothing else is called =="
start ""
hard; hard
stop
hr
echo "== 2. deepseek goes down: each request fails over to sonnet =="
start "deepseek-chat"
hard; hard; hard
echo "   three failures inside the window open deepseek's own breaker:"
metrics
hr
echo "== 3. breaker open: deepseek is skipped, so no failed call is paid =="
hard; hard
hr
echo "== 4. after the 3 s cooldown: one trial call to deepseek (half-open), it fails, sonnet answers =="
sleep 4
hard
metrics
hr
echo "== 5. the whole path from the browser side: edge router -> redact -> gateway -> pool =="
(cd "$EDGE_DIR" && GATEWAY_URL="$BASE" node eval/e2e-gateway.ts)
stop
hr
echo "== 6. every cloud down: the tier fails and the gateway says so =="
start "deepseek-chat,claude-sonnet-5"
hard
