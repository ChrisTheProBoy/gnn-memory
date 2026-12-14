#!/usr/bin/env bash
# ------------------------------------------------------------
# gnn-memory.sh — DEPRECATED bootstrap script.
#
# As of the gnn-memory Claude Code plugin, you no longer need this
# script. Enable the plugin instead:
#
#     # in ~/.claude/settings.json
#     "enabledPlugins": { "gnn-memory@gnn-memory": true }
#
# The plugin's SessionStart hook auto-launches the FastAPI server;
# the /gnn:save, /gnn:show, /gnn:log, and /gnn:solve slash commands
# are wired automatically; no .mcp.json, no copied files.
#
# This script is kept only as a safety net for projects that still
# need the old manual install (e.g. CI without Claude Code). For
# the new path, delete this file.
# ------------------------------------------------------------

cat <<'EOF'
[gnn-memory] This bootstrap script is deprecated. Enable the gnn-memory
[gnn-memory] plugin in ~/.claude/settings.json instead:

[gnn-memory]     "enabledPlugins": { "gnn-memory@gnn-memory": true }

[gnn-memory] No action needed if the plugin is already enabled. See
[gnn-memory] plugins/gnn-memory/ for the new layout, or
[gnn-memory] plugins/gnn-memory/optional/mcp_shim.py for a manual
[gnn-memory] MCP-server shim if you really need one.
EOF
exit 0
