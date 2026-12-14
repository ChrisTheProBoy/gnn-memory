#!/usr/bin/env python3
"""
Comprehensive Layer 3 Test Suite: Batch Synthesis & Session-End Compression

Tests:
  1. Personalized PageRank & Graph Convolutional Diffusion
  2. Deterministic Pruning & Whitelist Invariants
  3. Deterministic context.md Generation (Zero Hallucination)
  4. Graph Serialization & Deserialization (.gnn_graph.json / .gz)
  5. 200-Node Scale Benchmark (20 Core Edits + 50 Scratchpads)
  6. FastAPI E2E & Server Integration
"""

import os
import sys
import time
import json
import gzip
import shutil
import tempfile
import threading
import importlib.util
from typing import Any, Dict, List, Set
import networkx as nx

sys.path.insert(0, '/home/chris_sunny/GNN_memory')

PASS = 0
FAIL = 0


def report(name, passed, detail=""):
    global PASS, FAIL
    if passed:
        PASS += 1
        print(f"  ✅ PASS: {name}")
    else:
        FAIL += 1
        print(f"  ❌ FAIL: {name} — {detail}")


# Import Layer 1 & 3 modules
import layer3_synthesis as L3
from layer1_watcher import ClassInfo, DependencyPayload

# Import server
spec = importlib.util.spec_from_file_location(
    'server', '/home/chris_sunny/GNN_memory/reactive-gnn-api-server.py'
)
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)


# ============================================================
# TEST GROUP 1: Personalized PageRank & Graph Diffusion
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 1: Personalized PageRank & Graph Diffusion")
print("=" * 60)

# Empty graph
empty_g = nx.DiGraph()
scores_empty = L3.compute_structural_importance(empty_g)
report("Empty graph returns empty score dict", scores_empty == {})

# Single node graph
single_g = nx.DiGraph()
single_g.add_node("/workspace/single.py", type="file")
scores_single = L3.compute_structural_importance(single_g)
report("Single node graph returns score 1.0", scores_single.get("/workspace/single.py") == 1.0)

# Star graph with center dependency: A -> Center, B -> Center, C -> Center
star_g = nx.DiGraph()
center = "/workspace/center.py"
star_g.add_node(center, type="file")
for leaf in ["/workspace/leaf_a.py", "/workspace/leaf_b.py", "/workspace/leaf_c.py"]:
    star_g.add_node(leaf, type="file")
    star_g.add_edge(leaf, center, type="IMPORTS")

star_scores = L3.compute_structural_importance(star_g)
report("Center node has highest structural score in star topology",
       star_scores[center] == 1.0 and all(star_scores[l] < 1.0 for l in ["/workspace/leaf_a.py", "/workspace/leaf_b.py"]))

# Personalization boost on session-modified leaf
mod_leaf = "/workspace/leaf_a.py"
mod_scores = L3.compute_structural_importance(
    star_g,
    modified_nodes={mod_leaf},
    personalization_weight=4.0
)
report("Personalization boosts modified node score",
       mod_scores[mod_leaf] > star_scores[mod_leaf])

# Score range validity: all scores in [0.0, 1.0]
report("All structural scores normalized in range [0.0, 1.0]",
       all(0.0 <= s <= 1.0 for s in mod_scores.values()))

# Graph convolutional diffusion test: connected neighbor receives diffused importance
diff_g = nx.DiGraph()
diff_g.add_node("/a.py", type="file")
diff_g.add_node("/b.py", type="file")
diff_g.add_node("/c.py", type="file")
diff_g.add_edge("/a.py", "/b.py", type="IMPORTS")
diff_g.add_edge("/b.py", "/c.py", type="IMPORTS")

diff_scores = L3.compute_structural_importance(diff_g, gamma=0.70)
report("Graph diffusion smoothly propagates across 2-hop chain",
       diff_scores["/c.py"] > 0 and diff_scores["/b.py"] > 0 and diff_scores["/a.py"] > 0)


# ============================================================
# TEST GROUP 2: Deterministic Pruning & Whitelist Invariants
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 2: Deterministic Pruning & Whitelist Invariants")
print("=" * 60)

test_g = nx.DiGraph()

# Add various node types
main_file = "/workspace/src/main.py"
app_file = "/workspace/src/app.py"
db_file = "/workspace/src/db.py"
dead_file = "/workspace/src/abandoned_orphan.py"
scratch_file = "/workspace/src/scratch_calc.py"
temp_file = "/workspace/src/temp_debug.py"
modified_orphan = "/workspace/src/new_isolated_work.py"
base_class_file = "/workspace/src/custom_framework.py"
cold_test = "/workspace/tests/test_old_suite.py"

test_g.add_node(main_file, type="file", classes=[{"name": "App", "methods": ["run"], "inherits_from": []}])
test_g.add_node(app_file, type="file", classes=[])
test_g.add_node(db_file, type="file", classes=[{"name": "Database", "methods": ["connect"], "inherits_from": []}])
test_g.add_node(dead_file, type="file", classes=[])
test_g.add_node(scratch_file, type="file", classes=[])
test_g.add_node(temp_file, type="file", classes=[])
test_g.add_node(modified_orphan, type="file", classes=[])
test_g.add_node(base_class_file, type="file", classes=[{"name": "BasePlugin", "methods": ["init"], "inherits_from": ["PluginInterface"]}])
test_g.add_node(cold_test, type="file", classes=[])

# Add connections: main -> db
test_g.add_edge(main_file, db_file, type="IMPORTS")

# Run identification with session modification
prunable, reasons = L3.identify_prunable_nodes(
    test_g,
    modified_nodes={modified_orphan},
    whitelist_entrypoints=True
)

report("Identifies true dead-end orphan (in=0, out=0)", dead_file in prunable)
report("Identifies scratchpad file with in_degree=0", scratch_file in prunable)
report("Identifies temp/debug file with in_degree=0", temp_file in prunable)
report("Identifies cold unreferenced test file", cold_test in prunable)

# Whitelist Invariant 1: Standard entry points NEVER pruned
report("Whitelist Invariant 1: main.py is protected", main_file not in prunable)
report("Whitelist Invariant 1: app.py is protected even if isolated", app_file not in prunable)

# Whitelist Invariant 2: Session-modified files NEVER pruned
report("Whitelist Invariant 2: Session-modified orphan is protected", modified_orphan not in prunable)

# Whitelist Invariant 3: Connected core database is protected
report("Core connected dependency is protected", db_file not in prunable)

# Pruning immutability test
pruned_g, actually_pruned = L3.prune_graph(test_g, prunable)
report("Prune removes identified nodes from pruned copy",
       all(n not in pruned_g.nodes for n in [dead_file, scratch_file, temp_file, cold_test]))
report("Original Layer 1 graph remains unmutated",
       dead_file in test_g.nodes and scratch_file in test_g.nodes)
report("Pruned count matches prunable list", len(actually_pruned) == len(prunable))


# ============================================================
# TEST GROUP 3: Deterministic context.md Generation
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 3: Deterministic context.md Generation")
print("=" * 60)

temp_dir = tempfile.mkdtemp(prefix="gnn_layer3_test_")
context_file = os.path.join(temp_dir, "context.md")

# Build a rich graph for markdown generation
rich_g = nx.DiGraph()
auth_node = "/workspace/src/auth.py"
user_node = "/workspace/src/user.py"
db_node = "/workspace/src/db.py"

rich_g.add_node(auth_node, type="file", path=auth_node, imports=["jwt", "crypto"],
                classes=[{"name": "AuthService", "methods": ["verify_token", "create_jwt"], "inherits_from": ["BaseAuth"]}])
rich_g.add_node(user_node, type="file", path=user_node, imports=["auth", "db"],
                classes=[{"name": "UserManager", "methods": ["get_user", "update_user"], "inherits_from": []}])
rich_g.add_node(db_node, type="file", path=db_node, imports=["psycopg2"],
                classes=[{"name": "DatabaseConnection", "methods": ["query", "execute"], "inherits_from": []}])

rich_g.add_edge(user_node, auth_node, type="IMPORTS")
rich_g.add_edge(user_node, db_node, type="IMPORTS")

importance = L3.compute_structural_importance(rich_g)
pruned_list = ["/workspace/src/scratch_old.py"]
pruning_reasons_dict = {"/workspace/src/scratch_old.py": "Transient scratchpad with zero dependents"}

md_content = L3.generate_context_markdown(
    graph=rich_g,
    importance_scores=importance,
    pruned_nodes=pruned_list,
    pruning_reasons=pruning_reasons_dict,
    session_id="session_test_42",
    output_path=context_file,
    top_k=10,
    modified_nodes={auth_node}
)

report("Context file written to disk", os.path.exists(context_file))
report("Header contains Session ID", "Session ID: session_test_42" in md_content)
report("Header contains Summary statistics", "active nodes" in md_content and "pruned nodes" in md_content)
report("Section 1: Core Architectural Components present", "## 1. Core Architectural Components" in md_content)
report("Class metadata and methods accurately extracted", "AuthService(BaseAuth)" in md_content and "verify_token" in md_content)
report("Section 2: Session Structural Mutations present", "## 2. Session Structural Mutations" in md_content)
report("Section 2 highlights MODIFIED auth.py", "MODIFIED" in md_content and auth_node in md_content)
report("Section 3: Pruned Transient Artifacts lists reason", "Transient scratchpad with zero dependents" in md_content)
report("Section 4: Dependency Adjacencies present", "## 4. Top-Tier Dependency Adjacencies" in md_content and "user.py" in md_content)

# Determinism test: calling again with identical arguments produces identical content
md_content_2 = L3.generate_context_markdown(
    graph=rich_g,
    importance_scores=importance,
    pruned_nodes=pruned_list,
    pruning_reasons=pruning_reasons_dict,
    session_id="session_test_42",
    output_path=os.path.join(temp_dir, "context_2.md"),
    top_k=10,
    modified_nodes={auth_node}
)
# Compare ignoring timestamp line
def strip_timestamp(text):
    return "\n".join(l for l in text.splitlines() if not l.startswith("- Timestamp:"))

report("Deterministic output: Two runs on identical graph yield identical markdown",
       strip_timestamp(md_content) == strip_timestamp(md_content_2))


# ============================================================
# TEST GROUP 4: Graph Serialization & Deserialization
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 4: Graph Serialization & Deserialization")
print("=" * 60)

json_graph_path = os.path.join(temp_dir, ".gnn_graph.json")
gz_graph_path = os.path.join(temp_dir, ".gnn_graph.json.gz")

# Test plain JSON serialization
saved_path = L3.serialize_graph_state(
    graph=rich_g,
    output_path=json_graph_path,
    session_id="session_test_42",
    compressed=False
)
report("Serializes graph state to .gnn_graph.json", os.path.exists(json_graph_path))

with open(json_graph_path, "r", encoding="utf-8") as f:
    raw_json = json.load(f)
report("JSON schema contains graph metadata header", "graph" in raw_json and raw_json["graph"].get("schema_version") == "2.0.0")
report("JSON schema contains directed=True flag", raw_json.get("directed") is True)
report("JSON schema contains node list", len(raw_json.get("nodes", [])) == 3)
report("JSON schema contains links list", len(raw_json.get("links", [])) == 2)

# Test deserialization from plain JSON
loaded_g = L3.deserialize_graph_state(json_graph_path)
report("Deserializes back to NetworkX DiGraph", isinstance(loaded_g, nx.DiGraph))
report("Deserialized graph preserves node count", loaded_g.number_of_nodes() == rich_g.number_of_nodes())
report("Deserialized graph preserves edge count", loaded_g.number_of_edges() == rich_g.number_of_edges())
report("Deserialized graph preserves node attributes",
       loaded_g.nodes[auth_node].get("classes")[0]["name"] == "AuthService")

# Test gzip compressed serialization & deserialization
saved_gz = L3.serialize_graph_state(
    graph=rich_g,
    output_path=gz_graph_path,
    session_id="session_test_42",
    compressed=True
)
report("Serializes compressed graph state to .json.gz", os.path.exists(gz_graph_path))

loaded_gz_g = L3.deserialize_graph_state(gz_graph_path)
report("Deserializes compressed .json.gz back to NetworkX DiGraph",
       loaded_gz_g.number_of_nodes() == rich_g.number_of_nodes() and loaded_gz_g.number_of_edges() == rich_g.number_of_edges())


# ============================================================
# TEST GROUP 5: 200-Node Scale Benchmark (20 Core + 50 Scratch)
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 5: 200-Node Scale Benchmark (20 Core + 50 Scratch)")
print("=" * 60)

# Build a large 200-node graph:
# - 20 Core modified modules (densely connected hub)
# - 130 System modules (standard connected network)
# - 50 Isolated scratchpad/debug nodes (tmp_*, scratch_*, degree 0)
big_gdb = server.GraphDatabase()

core_nodes = [f"/workspace/src/core/module_{i}.py" for i in range(20)]
system_nodes = [f"/workspace/src/services/service_{i}.py" for i in range(130)]
scratch_nodes = [f"/workspace/scratch/tmp_scratch_{i}.py" for i in range(50)]

# Add core nodes and mark them modified
for i, c_node in enumerate(core_nodes):
    big_gdb.update_node(
        c_node,
        DependencyPayload(
            imports=[f"service_{j}" for j in range(max(0, i - 2), min(130, i + 3))],
            classes=[ClassInfo(name=f"CoreComponent{i}", methods=["execute", "process"])]
        )
    )

# Add 130 system nodes with standard chain/tree connections
for i, s_node in enumerate(system_nodes):
    target_idx = (i + 1) % 130
    big_gdb.update_node(
        s_node,
        DependencyPayload(
            imports=[f"service_{target_idx}"],
            classes=[ClassInfo(name=f"ServiceWorker{i}", methods=["serve"])]
        )
    )
    # Add real graph edges
    target_node = system_nodes[target_idx]
    big_gdb.graph.add_edge(s_node, target_node, type="IMPORTS")

# Connect core nodes to system nodes
for i, c_node in enumerate(core_nodes):
    for offset in range(3):
        s_idx = (i * 5 + offset) % 130
        big_gdb.graph.add_edge(c_node, system_nodes[s_idx], type="IMPORTS")
        # System nodes also call into core
        big_gdb.graph.add_edge(system_nodes[s_idx], c_node, type="IMPORTS")

# Add 50 isolated scratchpad dead-end nodes
for s_node in scratch_nodes:
    big_gdb.update_node(
        s_node,
        DependencyPayload(
            imports=[],
            classes=[ClassInfo(name="QuickScratch", methods=["test"])]
        )
    )

report("Benchmark graph created with exactly 200 nodes",
       big_gdb.graph.number_of_nodes() == 200)

# Run full Layer 3 synthesis
t_start = time.perf_counter()
bench_cfg = L3.SynthesisConfig(
    context_output_path=os.path.join(temp_dir, "bench_context.md"),
    graph_output_path=os.path.join(temp_dir, "bench_graph.json"),
    top_k_components=20
)

bench_result = L3.run_synthesis(
    graph_db=big_gdb,
    session_id="benchmark_session_200",
    config=bench_cfg,
    modified_nodes=set(core_nodes)
)
duration = (time.perf_counter() - t_start) * 1000

report("Synthesis execution time < 150ms", duration < 150, f"actual: {duration:.2f}ms")
report("All 50 scratchpad nodes pruned (100% recall)",
       len(bench_result.pruned_nodes) == 50 and all(s in bench_result.pruned_nodes for s in scratch_nodes))
report("Zero core or system modules pruned (0% false positives)",
       all(c not in bench_result.pruned_nodes for c in core_nodes) and
       all(s not in bench_result.pruned_nodes for s in system_nodes))
report("Active nodes after pruning equals 150", bench_result.total_nodes_after == 150)
report("Top-ranked components dominated by core modified nodes",
       sum(1 for item in bench_result.top_nodes if item["node"] in set(core_nodes)) >= 10)
report("Benchmark context.md created on disk", os.path.exists(bench_cfg.context_output_path))
report("Benchmark graph JSON created on disk", os.path.exists(bench_cfg.graph_output_path))


# ============================================================
# TEST GROUP 6: FastAPI E2E & Server Integration
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 6: FastAPI E2E & Server Integration")
print("=" * 60)

from fastapi.testclient import TestClient
client = TestClient(server.app)

# Populate server's live graph
server.graph_db.update_node(
    "/workspace/src/auth.py",
    DependencyPayload(
        imports=["jwt"],
        classes=[ClassInfo(name="AuthHandler", methods=["authenticate"])]
    )
)
server.graph_db.update_node(
    "/workspace/src/scratch_e2e.py",
    DependencyPayload(
        imports=[],
        classes=[]
    )
)

# Test synchronous session close endpoint
sync_payload = {
    "session_id": "e2e_session_close",
    "output_path": os.path.join(temp_dir, "e2e_context.md"),
    "graph_path": os.path.join(temp_dir, "e2e_graph.json"),
    "sync": True
}
response = client.post("/api/v1/session/close", json=sync_payload)
report("POST /api/v1/session/close (sync) returns 200 OK", response.status_code == 200)

resp_json = response.json()
report("Sync close returns status='completed'", resp_json.get("status") == "completed")
report("Sync close returns pruned_count >= 1", resp_json.get("pruned_count", 0) >= 1)
report("Sync close generated context.md", os.path.exists(resp_json.get("context_file_path", "")))
report("Sync close generated .gnn_graph.json", os.path.exists(resp_json.get("graph_file_path", "")))
report("Sync close includes duration_ms", isinstance(resp_json.get("duration_ms"), int))

# Test async background task session close endpoint
async_payload = {
    "session_id": "e2e_session_async",
    "sync": False
}
async_response = client.post("/api/v1/session/close", json=async_payload)
report("POST /api/v1/session/close (async) returns 200 OK", async_response.status_code == 200)
report("Async close returns status='processing'", async_response.json().get("status") == "processing")


# Clean up temp directory
shutil.rmtree(temp_dir, ignore_errors=True)

# ============================================================
# RESULTS SUMMARY
# ============================================================
print("\n" + "=" * 60)
print(f"RESULTS: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
print("=" * 60)

if FAIL == 0:
    print("🎉 Layer 3 (Batch Synthesis & Compression) is fully verified and working!")
    sys.exit(0)
else:
    print(f"❌ {FAIL} test(s) failed.")
    sys.exit(1)
