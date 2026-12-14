#!/usr/bin/env python3
"""
solve.py — invoked by the /gnn:solve slash command.

Accepts a single quoted error string and POSTs it to
POST /api/v1/gnn/solve. Prints the returned `dense_context` (~400 tokens
of focused diagnostic context) and nothing else.

Lazy: this is the only path in the plugin that touches torch. The
FastAPI server keeps it out of process so the plugin starts cold in
under a second.
"""

from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.request


def log(msg: str) -> None:
    print(f"[gnn-memory] {msg}", file=sys.stderr)


def project_dir() -> str:
    return os.environ.get("GNN_PROJECT_DIR") or os.getcwd()


def is_paused() -> bool:
    return os.path.exists(os.path.join(project_dir(), ".gnn", ".capture-paused"))


_FRAME_RE = re.compile(r'File "([^"]+)", line (\d+), in (.+)')


def parse_traceback(trace: str) -> list[str]:
    """Convert a raw traceback string into a list of `File ... line N` frames."""
    return [f"File {m.group(1)}:{m.group(2)}" for m in _FRAME_RE.finditer(trace)] or [trace.strip()]


def parse_error(blob: str) -> dict:
    """
    Best-effort split a free-form error string into the four fields
    /api/v1/gnn/solve expects. If the user gave us a full traceback
    we pull the exception class, the message, the triggering file,
    and the stack frames out of it.
    """
    blob = blob.strip()
    if not blob:
        return {}

    # "Traceback (most recent call last):\n  File ...\nFooError: msg"
    lines = blob.splitlines()
    last = lines[-1] if lines else blob
    m = re.match(r"^([A-Za-z_][\w.]*(?:Error|Exception|Warning|Exit|Fail|StopIteration))(?::\s*(.*))?$", last)
    if m:
        error_type = m.group(1)
        message = m.group(2) or ""
    else:
        error_type, message = "Exception", blob

    frames = parse_traceback(blob)
    triggering_file = ""
    if frames:
        triggering_file = frames[0].split(":", 1)[0].replace("File ", "").strip()

    return {
        "error_type": error_type,
        "message": message,
        "triggering_file": triggering_file,
        "stack_trace": frames,
    }


def post_solve(api_url: str, payload: dict) -> dict | None:
    body = json.dumps(
        {
            "session_id": os.environ.get("CLAUDE_SESSION_ID") or "manual-solve",
            **payload,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{api_url.rstrip('/')}/api/v1/gnn/solve",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except (urllib.error.URLError, urllib.error.HTTPError, json.JSONDecodeError, OSError) as exc:
        log(f"/api/v1/gnn/solve failed: {exc}")
        return None


def main() -> int:
    if is_paused():
        print("GNN-Memory capture is paused (.gnn/.capture-paused exists).", file=sys.stderr)
        return 0

    if len(sys.argv) < 2:
        print(
            "Usage: solve.py \"<error message or full traceback>\"",
            file=sys.stderr,
        )
        return 2

    api_url = os.environ.get("GNN_API_URL", "http://127.0.0.1:8000")
    parsed = parse_error(" ".join(sys.argv[1:]))
    if not parsed.get("error_type"):
        print("Could not parse an error out of that input.", file=sys.stderr)
        return 2

    result = post_solve(api_url, parsed)
    if not result:
        print(
            f"Layer 2 inference unreachable at {api_url}. "
            "Confirm the gnn-memory plugin is enabled and the server is healthy.",
            file=sys.stderr,
        )
        return 1

    if result.get("status") == "error":
        print(f"Layer 2 returned an error: {result}", file=sys.stderr)
        return 1

    print(result.get("dense_context", "(no dense_context in response)"))
    print(
        f"\n[inference_time_ms={result.get('inference_time_ms', '?')} "
        f"vram_flushed={result.get('vram_flushed', '?')} "
        f"focus_nodes={len(result.get('focus_nodes', []))}]"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
