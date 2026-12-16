# gnn-memory

A Claude Code plugin that gives coding agents structured, reactive memory using a graph neural network (GNN). It is designed to run on Linux, macOS or Windows.

> **Status:** Early and experimental. The three layers, graph database, MCP server and API server are built, with 123 tests passing. It has not yet been benchmarked against baselines.

## Contents

- [Why](#why)
- [Architecture](#architecture)
- [Components](#components)
- [Requirements](#requirements)
- [Installation](#installation)
- [Usage](#usage)
- [Troubleshooting](#troubleshooting)
- [Privacy](#privacy)
- [Roadmap](#roadmap)

## Why

Coding agents often rebuild context by re-reading the whole conversation in a new chat, or by using TF-IDF-style retrieval that matches words but misses how code connects. gnn-memory stores the codebase as a graph and retrieves the related parts, with the goal of saving tokens.

## Architecture

```
Code changes  ->  L1: AST watcher   ->  code graph
Stack trace   ->  L2: GNN inference ->  relevant subgraph
/save         ->  L3: synthesis     ->  context.md + saved graph
```

### L1: Live watcher

Watches your files, parses changes into abstract syntax trees (ASTs) and updates an in-memory NetworkX graph. It runs on the CPU only.

### L2: Subgraph inference

Triggered by a stack trace or an agent request. A graph attention network (GAT), built with PyTorch Geometric, picks out the relevant part of the graph.

### L3: Session synthesis

Runs on `/save` or when the IDE closes. It ranks nodes with PageRank and writes a `context.md` summary plus a serialized graph.

## Components

| Component | Role |
|---|---|
| `rgm` CLI | Command-line control: `watch`, `trace`, `save` |
| FastAPI daemon | Local background service |
| MCP server | Lets Claude Code query the memory |
| Graph database | Stores the code graph |

## Requirements

- Python with PyTorch and PyTorch Geometric
- Claude Code
- Designed to fit a GPU with 4 GB VRAM and free-tier OpenRouter limits

## Installation

**Linux and macOS**

```bash
git clone <repo-url> gnn-memory
cd gnn-memory
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

**Windows (PowerShell)**

```powershell
git clone <repo-url> gnn-memory
cd gnn-memory
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -e .
```

## Usage

1. Run `rgm watch` in your project to build the graph and keep it updated.
2. When you hit an error, run `rgm trace` to pull the related context.
3. At the end of a session, run `rgm save` to write `context.md` and the graph.

## Troubleshooting

| Problem | What to check |
|---|---|
| `rgm` command not found | The virtual environment is activated |
| PyTorch Geometric fails to install | Your Python and PyTorch versions are compatible with it |
| GPU runs out of memory | Close other GPU programs |
| Context looks outdated | `rgm watch` is running in the right folder |

## Privacy

`context.md` and the saved graph describe your code. Review them before committing or sharing.

## Roadmap

- [ ] Benchmark token use and retrieval quality against TF-IDF and full-history baselines
