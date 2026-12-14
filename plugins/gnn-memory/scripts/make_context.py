#!/usr/bin/env python3
"""
make_context.py — invoked by the /gnn:save slash command.

Calls POST /api/v1/session/close (sync) so the running GNN-Memory
server runs Layer 3 (PageRank + diffusion + pruning) and writes a
fresh context.md. Then prints the path the context was saved to, plus
the Goal and "Where we left off" lines for quick verification — the
same UX shape recall's make_context.py provides.

Lazy: Layer 3 (PageRank on a full graph) is only loaded on demand. If
the server is already up, this script does not import torch or
networkx itself — it just talks HTTP.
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


def is_paused() -> bool:
    return os.path.exists(os.path.join(project_dir(), ".gnn", ".capture-paused"))


def trigger_synthesis(api_url: str, session_id: str, output_path: str) -> dict | None:
    payload = json.dumps(
        {"session_id": session_id, "sync": True, "output_path": output_path}
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/api/v1/session/close",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, OSError) as exc:
        log(f"synthesis request failed: {exc}")
        return None


def read_context_head(path: str, n: int = 80) -> str:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return "".join(f.readlines()[:n])
    except OSError:
        return ""


def main() -> int:
    if is_paused():
        print("GNN-Memory capture is paused (.gnn/.capture-paused exists).", file=sys.stderr)
        return 0

    api_url = os.environ.get("GNN_API_URL", "http://127.0.0.1:8000")
    session_id = os.environ.get("CLAUDE_SESSION_ID") or "manual"
    output_path = os.path.join(project_dir(), "context.md")

    result = trigger_synthesis(api_url, session_id, output_path)
    if not result:
        print(
            "Failed to run Layer 3 synthesis. Is the gnn-memory server running? "
            f"(tried {api_url})",
            file=sys.stderr,
        )
        return 1

    print(f"Context saved to: {result.get('context_file_path', output_path)}")
    print(
        f"Pruned {result.get('pruned_count', 0)} nodes; "
        f"active {result.get('nodes_after', 0)} after synthesis "
        f"(duration_ms={result.get('duration_ms', 0)})."
    )
    head = read_context_head(result.get("context_file_path", output_path))
    if head:
        print("\n--- context.md (first 80 lines) ---")
        print(head)
    return 0


if __name__ == "__main__":
    sys.exit(main())
