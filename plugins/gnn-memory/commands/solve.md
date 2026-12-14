---
description: Run targeted GAT inference (Layer 2) on a crash signature and return focused diagnostic context
allowed-tools: Bash
---

Run Layer 2 of the GNN-Memory engine against a stack trace. This is the
lazy path: torch is imported **only** when this command fires, and VRAM
is flushed immediately after. The FastAPI server itself does not need
torch to start.

Pass the error as a quoted argument. The script will POST it to
`/api/v1/gnn/solve` and print the ~400-token `dense_context` that the
local LLM should use to debug:

```
python3 "${CLAUDE_PLUGIN_ROOT}/scripts/solve.py" "ImportError: cannot import name 'Foo' from bar"
```

If the user did not provide an error message, ask them for the
exception type, the message, the triggering file, and the stack trace —
all four are required by the schema. Pipe the full traceback if they
have one; the script will split it into individual frames.

On success, surface the `dense_context` returned by the server and
explain that the GAT propagated failure states through the import graph
to identify the most likely upstream cause. If the server is
unreachable, surface the exact error and ask the user to confirm the
plugin is enabled.
