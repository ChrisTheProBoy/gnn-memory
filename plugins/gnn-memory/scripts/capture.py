#!/usr/bin/env python3
"""
capture.py — append the most recent tool/edit events to .gnn_history.md.

Invoked from the Stop hook. Mirrors how .recall's capture.py works:
single append-only text log in the project root, one line per event,
respects .gnn/.capture-paused.

The Stop hook payload arrives as JSON on stdin. We extract the session
ID and a short description, then read the live graph node count from
the FastAPI server (so a fresh log line tells us "what just changed")
and append a one-line summary.

If anything goes wrong (server down, no stdin, paused), we exit
silently so the hook never blocks the user's workflow.
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone


def log(msg: str) -> None:
    """stderr-only diagnostics — stdout is reserved for hook output."""
    print(f"[gnn-memory] {msg}", file=sys.stderr)


def project_dir() -> str:
    return os.environ.get("GNN_PROJECT_DIR") or os.getcwd()


def gnn_dir() -> str:
    return os.path.join(project_dir(), ".gnn")


def pause_file() -> str:
    return os.path.join(gnn_dir(), ".capture-paused")


def history_file() -> str:
    return os.path.join(project_dir(), ".gnn_history.md")


def is_paused() -> bool:
    return os.path.exists(pause_file())


def read_stdin_payload() -> dict:
    """Best-effort read of the hook's stdin JSON; empty dict on failure."""
    try:
        data = sys.stdin.read()
        if not data:
            return {}
        return json.loads(data)
    except (json.JSONDecodeError, OSError):
        return {}


def fetch_graph_stats(api_url: str) -> tuple[int, int]:
    """Return (node_count, edge_count) from /health. (0, 0) on error."""
    try:
        with urllib.request.urlopen(f"{api_url.rstrip('/')}/health", timeout=2) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return int(body.get("graph_nodes", 0)), int(body.get("graph_edges", 0))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, OSError):
        return 0, 0


def main() -> int:
    if is_paused():
        return 0

    api_url = os.environ.get("GNN_API_URL", "http://127.0.0.1:8000")
    payload = read_stdin_payload()
    nodes, edges = fetch_graph_stats(api_url)

    ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    session = payload.get("session_id") or payload.get("conversation_id") or "-"
    stop_reason = payload.get("stop_reason") or payload.get("reason") or "stop"
    last_tool = payload.get("last_tool") or "-"

    line = (
        f"- {ts} session={session} stop_reason={stop_reason} "
        f"last_tool={last_tool} graph_nodes={nodes} graph_edges={edges}\n"
    )

    os.makedirs(gnn_dir(), exist_ok=True)
    with open(history_file(), "a", encoding="utf-8") as f:
        f.write(line)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:  # never let a hook error propagate
        log(f"capture failed: {exc}")
        sys.exit(0)
