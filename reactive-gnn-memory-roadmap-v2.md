# Reactive GNN Memory: Architectural Blueprint & Implementation Roadmap (v2)
This specification serves as a comprehensive, step-by-step development roadmap for implementing **Reactive GNN Memory**—a lightweight, event-driven memory engine designed for local autonomous agents operating on resource-constrained consumer hardware (e.g., local developer laptops with ≤4GB to 12GB VRAM) [6, 25]. 

This document is formatted as a **machine-readable codebase generation prompt** optimized for advanced coding agents (such as Claude Code) to build, test, and integrate the system end-to-end. It is fully synchronized with the local FastAPI server contract (`reactive-gnn-api-server.py`).

---

## 1. System Architecture Overview & High-Level Mechanics
Reactive GNN Memory solves the *context bottleneck* and *high token cost* of standard semantic search and GraphRAG [6, 25, 26]. Instead of using expensive LLM calls to read files, extract entities, and write Cypher queries into static databases (like Neo4j) [6, 26, 30], this architecture treats the codebase as an **active, hardware-aware computational circuit** [6, 30].

The workload is split into three strict execution boundaries to protect local VRAM, CPU cycles, and context windows [6, 27]:

```
+----------------------------------------------------------------------------+
| LAYER 1: Live Structural Watcher (Zero VRAM)                              |
|   FileSystem Event -> watchdog -> ast module -> FastAPI client POST       |
|   -> NetworkX (In-Memory RAM inside FastAPI daemon)                        |
+----------------------------------------------------------------------------+
                                     |
                         ROADBLOCK / STACK TRACE TRIGGER
                                     v
+----------------------------------------------------------------------------+
| LAYER 2: Targeted Inference (Micro-Burst VRAM - Sleeping by Default)      |
|   Isolate Subgraph -> PyTorch/DGL GAT -> State Weight Propagation          |
|   -> Extract Top-k Nodes -> precise 400-token LLM context [6, 28, 29]      |
+----------------------------------------------------------------------------+
                                     |
                            SESSION END / SAVE
                                     v
+----------------------------------------------------------------------------+
| LAYER 3: Batch Synthesis (Session End VRAM)                               |
|   Full Graph PageRank -> Snip abandoned nodes -> Serialize Graph           |
|   -> Synthesize daily changes into context.md [6, 29]                      |
+----------------------------------------------------------------------------+
```

---

## 2. Graph Schema & Representation
The system maintains an in-memory graph $G = (V, E)$ in RAM using `networkx` [27, 32] managed by a central background FastAPI daemon.

### Node Types ($V$) and Attributes:
*   `file`: Represents a physical source file.
    *   `path` (str): Absolute file path.
    *   `last_modified` (float): Unix timestamp.
*   `class`: Represents a class declaration.
    *   `name` (str): Fully qualified class name.
*   `function`: Represents a function or class method.
    *   `name` (str): Fully qualified name.
    *   `signature` (str): Argument and return types.
*   `variable`: Represents global or module-level variable allocations.
*   `import_statement`: Represents an external dependency link.

### Node Attribute Dictionary:
```python
{
    "type": "file" | "class" | "function" | "variable" | "import_statement",
    "name": str,
    "source_code": str,       # Truncated or stored in scratch/cache
    "activation_state": float, # Real-time mathematical weight [0.0, 1.0]
    "ast_loc": tuple(int, int) # Start and end line numbers
}
```

### Edge Types ($E$) and Attributes:
*   `DEFINES` (e.g., `file` $	o$ `class`, or `class` $	o$ `function`)
*   `CALLS` (e.g., `function` $	o$ `function`)
*   `IMPORTS` (e.g., `file` $	o$ `import_statement`)
*   `DEPENDS_ON` (e.g., `class` $	o$ `class` parent inheritance)

### Edge Attribute Dictionary:
```python
{
    "type": "DEFINES" | "CALLS" | "IMPORTS" | "DEPENDS_ON",
    "weight": float            # Initialized to 1.0, dynamically updated
}
```

---

## 3. Step-by-Step Implementation Roadmap

### Phase 1: Layer 1 - The Live Structural Watcher (Zero VRAM CPU-bound)
**Objective:** Map and maintain codebase geometry in real-time on a single background CPU thread with near-zero latency [27, 28].

1.  **Integrate File Watcher Client:** Use Python's `watchdog` library to listen for write events (`on_modified`, `on_created`) on directories containing source code files (filtering for `.py` or other configured language extensions).
2.  **Implement AST Parsing Engine:**
    *   Write a robust, CPU-optimized parser using the native `ast` module.
    *   Inherit from `ast.NodeVisitor` to implement custom extraction of:
        *   `ClassDef` (extract inheritances `bases` to map `DEPENDS_ON`).
        *   `FunctionDef` / `AsyncFunctionDef` (extract parameters, docstrings).
        *   `Call` (detect calls to local variables/functions to map `CALLS`).
        *   `Import` / `ImportFrom` (extract target imports to map `IMPORTS`).
3.  **Local Graph Synchronization via HTTP:**
    *   When a file triggers a modify event, the watcher client must:
        1. Parse the specific file's AST.
        2. Format the payload containing dependencies and classes.
        3. Send a `POST` request to `http://localhost:8000/api/v1/graph/update` with the parsed details.
    *   The background daemon server receives this, removes existing children of that file node, inserts the new AST nodes, and links edge relationships.
4.  **Write Tests for Layer 1:**
    *   Mock out directory modifications and verify payload generation and transmission.

---

### Phase 2: Layer 2 - Targeted Inference (Micro-Burst GPU-bound)
**Objective:** Propagate failure states dynamically through the graph using a GNN (GAT) to locate high-fidelity diagnostic pathways when errors strike [28, 30].

1.  **Construct PyTorch Geometric / DGL Conversion Bridge:**
    *   Write a translation utility inside the server daemon that extracts a localized subgraph around target "trigger" nodes (e.g., the nodes named in an error stack trace).
    *   Convert the NetworkX subgraph into a PyTorch Geometric `torch_geometric.data.Data` object (generating node embeddings via a lightweight local feature representation or small offline static encoder).
2.  **Design the Graph Attention Network (GAT) Layer:**
    *   Implement a 2-layer Graph Attention Network using `torch_geometric.nn.GATConv` [28].
    *   Define the message-passing behavior: 
        *   An error node's `activation_state` starts at $1.0$ (representing active failure propagation).
        *   Run forward propagation where attention coefficients dictate how much "failure weight" propagates upstream to dependent layers (e.g., if a DB connection node breaks, its activation propagates to the repository node, then to the API controller) [28].
3.  **Implement VRAM Micro-Burst Control Loop:**
    *   The GPU and PyTorch model must remain **entirely unloaded** from VRAM during standard editing [28, 32].
    *   On receiving a `POST /api/v1/gnn/solve` trigger:
        1. Load GAT weights into GPU memory.
        2. Run inference on the isolated subgraph (typically <100 nodes, taking <2 seconds) [28, 32].
        3. Capture final computed node activations.
        4. Completely delete the PyTorch model and call `torch.cuda.empty_cache()` to flush VRAM back to the system [28, 32].
4.  **Diagnostic Slicing for prompt compilation:**
    *   Sort the nodes in the subgraph by their post-propagation `activation_state`.
    *   Extract the source code of the top-k highest-weighted nodes (the "failure path") [29].
    *   Format these nodes into a highly compact, zero-noise, ~400-token contextual block for your local LLM (e.g., Llama 3 8B) [29, 32].
5.  **Write Tests for Layer 2:**
    *   Inject mock error stack traces.
    *   Verify that Layer 2 successfully runs the GNN, propagates weights correctly to dependent module nodes, and flushes VRAM entirely post-run.

---

### Phase 3: Layer 3 - Batch Synthesis (Session End PageRank & Compression)
**Objective:** Summarize daily workspace iterations, discard transient noise, and generate high-fidelity compressed memory [29].

1.  **Implement PageRank-Based Core Analysis:**
    *   On session-end triggers (IDE exit, git commit, or receiving `POST /api/v1/session/close`), evaluate the *entire* session graph [29].
    *   Calculate global node importance scores using networkx's PageRank algorithm combined with graph convolutions to detect the most structurally altered and interconnected paths.
2.  **Prune Transient Nodes:**
    *   Locate and snip out isolated branches, temporary scratchpad files, aborted debug files, and cold nodes that didn't participate in active execution.
3.  **Generate `context.md` Delta Summary:**
    *   Extract structural changes (e.g., "Class `UserManager` added method `verify_mfa`; `DatabaseConnector` updated with connection retry logic").
    *   Compile these structural adjustments into a dense, human-and-machine-readable `context.md` summary [29].
4.  **Serialize and Save Graph State:**
    *   Write the updated core graph topology to disk using a fast, compact serializer (e.g., GML, JSON graph format, or compressed binary pickle).
5.  **Write Tests for Layer 3:**
    *   Create a session graph with 200 nodes, including 20 tightly coupled core modifications and 50 isolated "scratchpad" nodes.
    *   Verify that running Layer 3 correctly prunes the isolated nodes and compiles a structured markdown summary.

---

## 4. Integration Guide, HTTP Server Contracts & CLI Interface
To enable seamless execution for automated developer agents like **Claude Code**, the background daemon is run as a FastAPI local server, paired with a thin-client CLI wrapper (`rgm`) to query it.

### A. Background FastAPI Server Contracts (`reactive-gnn-api-server.py`)

#### 1. Code Change Alert / Graph Update
*   **Endpoint:** `POST /api/v1/graph/update`
*   **Request Payload:**
    ```json
    {
      "filepath": "/workspace/src/auth.py",
      "language": "python",
      "dependencies": {
        "imports": ["jwt", "datetime", "database.connection"],
        "classes": [
          {
            "name": "Authenticator",
            "methods": ["verify_token", "generate_session"],
            "inherits_from": ["BaseAuth"]
          }
        ]
      }
    }
    ```
*   **Response:** `{"status": "success", "message": "Graph updated with AST modifications"}`

#### 2. GNN Trigger on Roadblock / Stack Trace
*   **Endpoint:** `POST /api/v1/gnn/solve`
*   **Request Payload:**
    ```json
    {
      "session_id": "session_9a8b7c",
      "error_type": "ImportError",
      "message": "cannot import name 'DatabaseConnection' from 'database.connection'",
      "triggering_file": "/workspace/src/auth.py",
      "stack_trace": [
        "File '/workspace/src/main.py', line 12, in <module>",
        "File '/workspace/src/auth.py', line 3, in <module>"
      ]
    }
    ```
*   **Response Payload:**
    ```json
    {
      "status": "success",
      "focus_nodes": ["/workspace/src/auth.py", "/workspace/src/database/connection.py"],
      "inference_time_ms": 142,
      "vram_flushed": true,
      "dense_context": "The class 'DatabaseConnection' was renamed to 'DbConn' in connection.py 3 hours ago during session_8f2a1b. This broke auth.py line 3, which still imports the old name. Depended paths: [main.py -> auth.py -> connection.py]."
    }
    ```

#### 3. Session End / Graph Synthesis
*   **Endpoint:** `POST /api/v1/session/close`
*   **Request Payload:** `{"session_id": "session_9a8b7c"}`
*   **Response:** `{"status": "processing", "message": "Background PageRank and compaction worker started"}`

---

### B. Command Line Interface (`rgm`) Thin Client
The `rgm` command-line utility acts as a thin wrapper that translates shell commands into localhost API requests targeting the FastAPI background daemon:

*   `rgm watch <dir>`: Starts the live background AST watcher client, capturing file writes and sending them via `POST /api/v1/graph/update` to the server.
*   `rgm trace "<stack_trace_string>"`: Dispatches the error payload via `POST /api/v1/gnn/solve` to trigger the server's GAT propagation, dumping the formatted prompt slice to `stdout`.
*   `rgm save`: Triggers session synthesis via `POST /api/v1/session/close` to prune the graph, serialize graph topology, and output `context.md`.

### Diagnostic Interface Input/Output Flow:
```json
// INPUT: rgm trace [JSON payload containing diagnostic context]
{
    "trigger_type": "exception",
    "stack_trace": "File \"app/db.py\", line 42, in connect\nConnectionRefusedError: [Errno 111] Connection refused",
    "active_file": "app/api/user.py"
}

// OUTPUT: [Precise prompt slice injected directly into Claude Code context]
== REACTIVE GNN MEMORY: DIAGNOSTIC SENSE PATHWAY ==
[Active failure path identified via GAT propagation]
1. Node: app/db.py -> Class: DatabaseConnector -> Function: connect() (Activation: 0.98)
   Code:
   def connect(self):
       # Connection implementation logic...
2. Node: app/services/user_service.py -> Class: UserService (Activation: 0.72)
   Code:
   class UserService:
       def __init__(self, db: DatabaseConnector):
           self.db = db
==================================================
```

---

## 5. Architectural Quality Gates & Verification Checklist
When implementing this architecture, check off the following non-negotiable systems-engineering principles:

- [ ] **Deterministic Parsing:** Ensure no LLM or ML components are called during Layer 1's live monitoring. It must execute purely via Python AST in under 50ms per save.
- [ ] **VRAM Isolation:** PyTorch, PyG/DGL, and CUDA models must be loaded dynamically inside Layer 2's trigger block and strictly garbage collected / empty_cached immediately after. Zero GPU residency during idle editing.
- [ ] **RAM-First Topology:** NetworkX must live in-memory using RAM inside the FastAPI daemon process, avoiding database network latency (like Cypher Neo4j calls) during live watch sweeps.
- [ ] **Deterministic Boundary Guardrails:** The context output must never contain hallucinated code or synthesized explanations—only strict physical extractions of the high-activation code nodes and structural attributes.
- [ ] **Interface Alignment:** Ensure the GNN engine, CLI client, and background watcher communicate exclusively through the standardized, validated FastAPI endpoints.
