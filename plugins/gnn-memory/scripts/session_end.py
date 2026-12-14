#!/usr/bin/env python3
"""
session_end.py — close the active GNN-Memory session on Claude shutdown.

If the harness exposes CLAUDE_SESSION_ID, POST /api/v1/session/close
with sync=True so the user gets a fresh context.md before exit. If the
session was started by this plugin, remove the PID file so the next
SessionStart restarts a clean server.

Always exits 0 — a SessionEnd hook that errors is a footgun.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request


def log(msg: str) -> None:
    print(f"[gnn-memory] {msg}", file=sys.stderr)


def project_dir() -> str:
    return os.environ.get("GNN_PROJECT_DIR") or os.getcwd()


def pause_file() -> str:
    return os.path.join(project_dir(), ".gnn", ".capture-paused")


def is_paused() -> bool:
    return os.path.exists(pause_file())


def post_session_close(api_url: str, session_id: str) -> dict | None:
    payload = json.dumps({"session_id": session_id, "sync": True}).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/api/v1/session/close",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, OSError) as exc:
        log(f"session/close failed: {exc}")
        return None


def read_stdin_payload() -> dict:
    try:
        data = sys.stdin.read()
        return json.loads(data) if data else {}
    except (json.JSONDecodeError, OSError):
        return {}


def main() -> int:
    if is_paused():
        return 0

    api_url = os.environ.get("GNN_API_URL", "http://127.0.0.1:8000")
    payload = read_stdin_payload()
    session_id = (
        os.environ.get("CLAUDE_SESSION_ID")
        or payload.get("session_id")
        or payload.get("conversation_id")
    )

    if session_id:
        result = post_session_close(api_url, session_id)
        if result:
            log(
                f"session closed: nodes_after={result.get('nodes_after')} "
                f"context={result.get('context_file_path')}"
            )
    else:
        log("no session id; skipped /api/v1/session/close")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        log(f"session_end failed: {exc}")
        sys.exit(0)
