---
description: Show the local GNN-Memory history log (.gnn_history.md)
allowed-tools: Bash, Read
---

Show the tail of `.gnn_history.md` — the running local log of this and
prior sessions, written by the `Stop` hook. If it's large, show the last
~120 lines:

```
tail -n 120 .gnn_history.md
```

If the file doesn't exist, tell the user nothing has been logged yet
(logging starts once the plugin is active and the gnn-memory server is
reachable). To pause logging entirely, run `touch .gnn/.capture-paused`;
to resume, `rm .gnn/.capture-paused`.
