import os
import time
import json
from typing import List, Dict, Any, Optional, Set
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, BackgroundTasks
import uvicorn
import networkx as nx

# Initialize FastAPI application
app = FastAPI(
    title="Reactive GNN Memory API Server",
    description="The local orchestration bridge between Layer 1 (AST Watcher), Layer 2 (Targeted GNN), and local AI Agents.",
    version="1.0.0"
)

from schemas import ClassInfo, DependencyPayload
from graph_database import GraphDatabase

# When run as a plugin, GNN_PROJECT_DIR tells the server where the
# user's project lives. Defaults to cwd (good for `python reactive-gnn-api-server.py`
# from the project root, which is how the tests run).
PROJECT_DIR = os.environ.get("GNN_PROJECT_DIR", os.getcwd())
GRAPH_PERSIST_PATH = os.path.join(PROJECT_DIR, ".gnn_graph.json")
DEFAULT_CONTEXT_PATH = os.path.join(PROJECT_DIR, "context.md")
DEFAULT_GRAPH_OUTPUT_PATH = GRAPH_PERSIST_PATH

class CodeChangeRequest(BaseModel):
    filepath: str = Field(..., description="Absolute path of the modified file")
    language: str = Field("python", description="Programming language of the codebase")
    dependencies: DependencyPayload = Field(..., description="Extracted physical dependencies from AST parsing")

# Initialize FastAPI application

class GnnSolveRequest(BaseModel):
    session_id: str = Field(..., description="Unique identifier for the current coding/debugging session")
    error_type: str = Field(..., description="The exception or error class thrown (e.g., ImportError, AttributeError)")
    message: str = Field(..., description="Detailed error message from the interpreter or terminal output")
    triggering_file: str = Field(..., description="Filepath where the execution crashed or the trace began")
    stack_trace: List[str] = Field(..., description="Ordered list of files/lines appearing in the execution traceback")

class SessionCloseRequest(BaseModel):
    session_id: str = Field(..., description="Unique identifier for the session being closed")
    output_path: Optional[str] = Field(None, description="Custom file path for generated context.md")
    graph_path: Optional[str] = Field(None, description="Custom file path for serialized .gnn_graph.json")
    compress: bool = Field(False, description="Whether to compress the serialized graph with gzip (.gz)")
    sync: bool = Field(False, description="Execute synchronously and return full synthesis metrics")

class SessionCloseResponse(BaseModel):
    status: str = Field("processing", description="Status of the close operation ('processing' or 'completed')")
    session_id: str = Field(..., description="Unique identifier for the closed session")
    nodes_before: Optional[int] = Field(None, description="Total graph nodes before synthesis")
    nodes_after: Optional[int] = Field(None, description="Active graph nodes retained after pruning")
    pruned_count: Optional[int] = Field(None, description="Count of dead-end / transient nodes pruned")
    pruned_nodes: Optional[List[str]] = Field(None, description="List of pruned node identifiers")
    context_file_path: Optional[str] = Field(None, description="Path where context.md was saved")
    graph_file_path: Optional[str] = Field(None, description="Path where graph topology was serialized")
    duration_ms: Optional[int] = Field(None, description="Synthesis execution duration in milliseconds")
    detail: Optional[str] = Field(None, description="Human-readable status detail")

class GnnSolveResponse(BaseModel):
    status: str = Field("success", description="Status of the optimization/inference call ('success' or 'error')")
    focus_nodes: List[str] = Field(..., description="Pruned high-fidelity filepaths related to the crash subgraph")
    inference_time_ms: int = Field(..., description="Time spent running the targeted GAT/message passing network")
    vram_flushed: bool = Field(True, description="Safety flag confirming the GPU was flushed post-inference")
    dense_context: str = Field(..., description="The synthesized contextual pathway that the local LLM needs to solve the bug")

# ==========================================
# 2. IN-MEMORY STATE: NetworkX Graph
# ==========================================

graph_db = GraphDatabase(persist_path=GRAPH_PERSIST_PATH)


# ==========================================
# 3. BACKGROUND TASKS
# ==========================================

def run_layer3_session_synthesis(
    session_id: str,
    output_path: Optional[str] = None,
    graph_path: Optional[str] = None,
    compress: bool = False
) -> Dict[str, Any]:
    """
    Executes Layer 3 of the architecture: running batch operations
    such as PageRank, convolutional diffusion, and full graph pruning when a session closes,
    compressing state into a single deterministic context.md file and serialized graph.
    """
    import layer3_synthesis

    print(f"[LAYER 3] Triggered Session Synthesis for ID: {session_id}")

    default_context_path = DEFAULT_CONTEXT_PATH
    default_graph_path = DEFAULT_GRAPH_OUTPUT_PATH

    config = layer3_synthesis.SynthesisConfig(
        context_output_path=output_path or default_context_path,
        graph_output_path=graph_path or default_graph_path,
        compressed_graph=compress
    )

    result = layer3_synthesis.run_synthesis(
        graph_db=graph_db,
        session_id=session_id,
        config=config,
        modified_nodes=graph_db.session_modified_nodes
    )

    print(f"[LAYER 3] Synthesis complete for {session_id} in {result.duration_ms}ms. "
          f"Pruned {len(result.pruned_nodes)} nodes. "
          f"Active nodes: {result.total_nodes_after}. "
          f"Saved context to: {result.context_file_path}")

    return {
        "status": "completed",
        "session_id": result.session_id,
        "nodes_before": result.total_nodes_before,
        "nodes_after": result.total_nodes_after,
        "pruned_count": len(result.pruned_nodes),
        "pruned_nodes": result.pruned_nodes,
        "context_file_path": result.context_file_path,
        "graph_file_path": result.graph_file_path,
        "duration_ms": result.duration_ms,
        "detail": "Batch synthesis, pruning, and graph serialization completed successfully."
    }


# ==========================================
# 4. API ENDPOINTS
# ==========================================

@app.post("/api/v1/graph/update", status_code=200, tags=["Layer 1: AST Watcher"])
async def update_graph(payload: CodeChangeRequest):
    """
    Endpoint called by the background AST directory watcher on file save.
    Updates the structural NetworkX layout in real-time with zero VRAM.
    """
    try:
        graph_db.update_node(payload.filepath, payload.dependencies)
        return {"status": "updated", "node": payload.filepath}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to update codebase graph: {str(e)}")


@app.delete("/api/v1/graph/node", tags=["Layer 1: AST Watcher"])
async def delete_graph_node(filepath: str):
    """
    Endpoint called by the watcher when a file is deleted or renamed.
    Drops the node and its incident edges so the graph stops propagating
    failure states through paths that no longer exist.
    """
    if graph_db.remove_node(filepath):
        return {"status": "removed", "node": os.path.abspath(filepath)}
    return {"status": "not_found", "node": filepath}


@app.post("/api/v1/gnn/solve", response_model=GnnSolveResponse, tags=["Layer 2: Targeted GNN"])
async def solve_crash(payload: GnnSolveRequest):
    """
    Endpoint called by local AI agents (e.g. Claude Code) when a terminal execution fails.
    Wakes up Layer 2, runs message-passing (GAT) on the targeted subgraph, and returns
    minimized, high-fidelity context while flushing the GPU memory immediately.
    """
    import layer2_gnn  # lazy import: `torch` loads only when a solve fires

    print(f"[LAYER 2] Roadblock Detected. Triggering active GNN reasoning on {payload.error_type}...")

    try:
        result = layer2_gnn.solve(payload, graph_db)
    except Exception as e:
        # Even on failure the GNN engine guarantees its VRAM flush internally.
        raise HTTPException(status_code=500, detail=f"Layer 2 inference failed: {str(e)}")

    return GnnSolveResponse(**result)


@app.post("/api/v1/session/close", response_model=SessionCloseResponse, tags=["Layer 3: Session Synthesis"])
async def close_session(payload: SessionCloseRequest, background_tasks: BackgroundTasks):
    """
    Gracefully tear down the active session. Executes Layer 3 batch operations
    (Personalized PageRank + Convolutional Diffusion, pruning dead ends/scratchpads,
    and generating deterministic context.md and serialized .gnn_graph.json).
    Supports synchronous execution (sync=True) or asynchronous background tasks.
    """
    if payload.sync:
        result = run_layer3_session_synthesis(
            session_id=payload.session_id,
            output_path=payload.output_path,
            graph_path=payload.graph_path,
            compress=payload.compress
        )
        return SessionCloseResponse(**result)

    background_tasks.add_task(
        run_layer3_session_synthesis,
        payload.session_id,
        payload.output_path,
        payload.graph_path,
        payload.compress
    )
    return SessionCloseResponse(
        status="processing",
        session_id=payload.session_id,
        detail="Layer 3 compression task scheduled in background."
    )


@app.get("/health", tags=["Utilities"])
async def health_check():
    """
    Basic utility healthcheck to verify server state.
    """
    node_count = graph_db.graph.number_of_nodes()
    edge_count = graph_db.graph.number_of_edges()
    return {
        "status": "healthy",
        "engine": "Reactive GNN Memory Server",
        "timestamp": time.time(),
        "graph_nodes": node_count,
        "graph_edges": edge_count,
        "project_dir": PROJECT_DIR,
        "graph_persist_path": GRAPH_PERSIST_PATH,
    }


# ==========================================
# 5. ENTRY POINT
# ==========================================

if __name__ == "__main__":
    print("----------------------------------------------------------------")
    print("Starting local Reactive GNN Memory API Server...")
    print("To run in production mode, use: uvicorn server:app --reload")
    print("----------------------------------------------------------------")
    port = int(os.environ.get("GNN_PORT", "8000"))
    uvicorn.run(app, host="127.0.0.1", port=port)
