#!/usr/bin/env bash
# ------------------------------------------------------------
# ensure_server.sh — idempotent FastAPI launcher for gnn-memory.
#
# If the GNN Memory server is already responding on $GNN_API_URL,
# do nothing. Otherwise start it in the background, log to .gnn/server.log,
# and write the PID to .gnn/server.pid. The user's project root is
# discovered from $GNN_PROJECT_DIR (set by the plugin when invoked
# from a project) or falls back to the current working directory.
#
# Honours a pause file: if .gnn/.capture-paused exists, the server
# is *not* started (caller wants everything silent). Use case: a user
# is debugging the engine itself and doesn't want the plugin
# auto-spawning things.
# ------------------------------------------------------------

set -uo pipefail

PLUGIN_ROOT="${CLAUDE_PLUGIN_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
PROJECT_DIR="${GNN_PROJECT_DIR:-$(pwd)}"
API_URL="${GNN_API_URL:-http://127.0.0.1:8000}"
HEALTH_URL="${API_URL%/}/health"
GNN_DIR="${PROJECT_DIR}/.gnn"
PID_FILE="${GNN_DIR}/server.pid"
LOG_FILE="${GNN_DIR}/server.log"
PAUSE_FILE="${GNN_DIR}/.capture-paused"

mkdir -p "$GNN_DIR"

# 1. If the user has paused, leave the server alone.
if [[ -f "$PAUSE_FILE" ]]; then
  exit 0
fi

# 2. Already running AND ours? Confirm health + project dir match, then exit.
#    (A different gnn-memory server on the same port — e.g. another
#     project — is NOT ours; we must not silently adopt it.)
if curl -fsS --max-time 2 "$HEALTH_URL" >/dev/null 2>&1; then
  HEALTH_PROJECT="$(curl -fsS --max-time 2 "$HEALTH_URL" 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin).get("project_dir",""))' 2>/dev/null || true)"
  if [[ "$HEALTH_PROJECT" == "$PROJECT_DIR" ]]; then
    exit 0
  fi
  echo "[gnn-memory] port ${API_URL} is held by a different project (${HEALTH_PROJECT:-unknown}); will start ours on a free port." >&2
fi

# 3. Stale PID file from a previous crash? Clean it.
if [[ -f "$PID_FILE" ]]; then
  OLD_PID="$(cat "$PID_FILE" 2>/dev/null || true)"
  if [[ -n "$OLD_PID" ]] && kill -0 "$OLD_PID" 2>/dev/null; then
    # Process is alive but the health check failed — kill it and restart.
    kill "$OLD_PID" 2>/dev/null || true
    sleep 1
  fi
  rm -f "$PID_FILE"
fi

# 4. Launch the server detached, in the user's project dir.
cd "$PROJECT_DIR"
export GNN_PROJECT_DIR="$PROJECT_DIR"
export GNN_API_URL="$API_URL"
nohup python3 "$PLUGIN_ROOT/src/reactive-gnn-api-server.py" \
  > "$LOG_FILE" 2>&1 &
SERVER_PID=$!
echo "$SERVER_PID" > "$PID_FILE"

# 5. Poll for health, up to ~10s.
for _ in $(seq 1 20); do
  if curl -fsS --max-time 1 "$HEALTH_URL" >/dev/null 2>&1; then
    exit 0
  fi
  # If the process died, give up and surface the log tail.
  if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "[gnn-memory] server exited during startup. Last log lines:" >&2
    tail -n 30 "$LOG_FILE" >&2 || true
    rm -f "$PID_FILE"
    exit 1
  fi
  sleep 0.5
done

echo "[gnn-memory] server did not become healthy within 10s." >&2
tail -n 30 "$LOG_FILE" >&2 || true
exit 1
