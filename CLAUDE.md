# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

### Build & Run

- **Start the server**: `python reactive-gnn-api-server.py`
  - The FastAPI server runs at `http://127.0.0.1:8000`
  - Press Ctrl+C to stop

- **Health check**: `GET http://127.0.0.1:8000/health`
  - Returns server status and engine name

### Testing

- **Layer 1 Tests**: `python test_layer1.py` (48 tests verifying AST parser, GraphDatabase, API endpoints, architecture compliance)
- **Layer 2 Tests**: `python test_layer2.py` (22 tests verifying subgraph isolation, tensorization, GAT propagation, VRAM flush, API E2E)
- **Layer 3 Tests**: `python test_layer3.py` (54 tests verifying PageRank + diffusion, pruning heuristics, 200-node scale benchmark, context.md synthesis, .gnn_graph.json serialization, and FastAPI E2E)
- **Integration Tests**: `python test_integration.py` (77 tests verifying full L1→L2→L3 lifecycle, multi-hop propagation, and live HTTP E2E)

### Development

- **Layer 1 (Live Structural Watcher)**: AST-based code parsing that updates an in-memory NetworkX graph. Runs on a single CPU thread with near-zero latency. See the architecture doc for details on the watchdog client and AST parser integration.

- **Layer 2 (Targeted Inference)**: Graph Attention Network that propagates failure states through the code graph when errors occur. Triggers on `POST /api/v1/gnn/solve`. Loads GPU model only on-demand and flushes VRAM immediately after.

- **Layer 3 (Batch Synthesis)**: PageRank and graph pruning triggered on session close. Generates `context.md` summarizing daily changes. Triggered via `POST /api/v1/session/close`.

## API Endpoints (background FastAPI server)

| Endpoint | Method | Description |
|---|---|---|
| `/api/v1/graph/update` | POST | Layer 1: Update codebase graph from AST parsing on file save |
| `/api/v1/gnn/solve` | POST | Layer 2: Run GNN on error stack trace, return focused diagnostic context |
| `/api/v1/session/close` | POST | Layer 3: Trigger session synthesis/pruning on close |
| `/health` | GET | Basic health check |

## Architecture Overview

This project implements a **3-tier hybrid memory architecture** for local autonomous agents:

### Layer 1: Live Structural Watcher (Zero VRAM)
- Maps codebase structure via AST parsing
- Updates NetworkX in-memory graph on file saves
- Near-zero cost: single CPU thread only

### Layer 2: Targeted Inference (Micro-Burst VRAM)
- Graph Attention Network (GAT) for failure state propagation
- Loads GPU model only on error trigger
- Returns ~400-token diagnostic context for the crashing code
- Immediately flushes VRAM after inference

### Layer 3: Batch Synthesis (Session End)
- PageRank + graph convolutions on full session graph
- Prunes abandoned/test/scratch files
- Generates `context.md` with daily structural changes

Key references:
- `Architecture Specification_ Reactive GNN Memory for Local Agents.md` - detailed design
- `reactive-gnn-memory-roadmap-v2.md` - step-by-step implementation roadmap
- `reactive-gnn-api-server.py` - FastAPI server contract

## Code Structure

- `reactive-gnn-api-server.py` - **Main production engine.** FastAPI server orchestrating all 3 layers and holding the in-memory NetworkX graph
- `mcp_server.py` - **MCP stdio shim** (thin transport adapter). Forwards `graph_update` / `gnn_solve` / `session_close` over HTTP to the FastAPI server above. Does **not** own the graph — keep one source of truth
- `layer1_watcher.py` - Layer 1: AST parser and live file watcher client
- `layer2_gnn.py` - Layer 2: Targeted GNN micro-burst inference and VRAM lifecycle
- `layer3_synthesis.py` - Layer 3: Batch PageRank synthesis, pruning, context.md, and graph serialization
- `rgm` - Thin client CLI wrapper
- `Architecture Specification_ Reactive GNN Memory for Local Agents.md` - High-level architecture
- `reactive-gnn-memory-roadmap-v2.md` - Implementation roadmap with phases
- `.claude/settings.local.json` - Claude configuration