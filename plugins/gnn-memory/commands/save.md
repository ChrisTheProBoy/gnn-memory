---
description: Generate / overwrite context.md from the local GNN-Memory graph using the offline Layer 3 summarizer
allowed-tools: Bash
---

Generate (or overwrite) this project's `context.md` summary now, using
GNN-Memory's local offline Layer 3 synthesis (PageRank + diffusion + pruning).

Run with the Bash tool:

```
python3 "${CLAUDE_PLUGIN_ROOT}/scripts/make_context.py" || python "${CLAUDE_PLUGIN_ROOT}/scripts/make_context.py"
```

The script defaults to the current directory for `context.md` output and
reads `GNN_PROJECT_DIR` / `GNN_API_URL` from the plugin environment, so
no arguments are needed. The `|| python` fallback covers Windows where
the interpreter is `python`, not `python3`.

Then report back:

- On success it prints the path it wrote plus the Goal / "Where we left off" lines from `context.md`. Confirm the save and read the **Goal** and **Where we left off** sections back to the user.
- If the gnn-memory server is not running, `ensure_server.sh` should have been launched by the `SessionStart` hook. If `make_context.py` still can't reach it, surface the error verbatim — do not silently fall back.
- If `.gnn/.capture-paused` exists, the script exits early with a notice. Tell the user and suggest removing the file to resume.
