#!/usr/bin/env python3
"""
Comprehensive Layer 2 Test Suite: Targeted Inference (Micro-Burst VRAM GNN)

Tests: Subgraph extraction, Tensorization, GAT propagation, VRAM flush lifecycle,
and the FastAPI endpoint E2E.
"""

import os
import sys
import time
import json
import shutil
import tempfile
import threading
from typing import Any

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


# Ensure we can import the pieces safely without loading torch at module level.
import layer2_gnn as L2
from layer1_watcher import ClassInfo, DependencyPayload
import importlib.util
spec = importlib.util.spec_from_file_location('server', '/home/chris_sunny/GNN_memory/reactive-gnn-api-server.py')
server = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server)

# Create a deterministic mock payload
class MockPayload:
    def __init__(self, session="s1", error="Err", msg="msg", trig="", trace=None):
        self.session_id = session
        self.error_type = error
        self.message = msg
        self.triggering_file = trig
        self.stack_trace = trace or []

# ============================================================
# TEST DATA SEEDING
# ============================================================
test_dir = tempfile.mkdtemp(prefix="gnn_layer2_test_")
db_py = os.path.join(test_dir, "db.py")
repo_py = os.path.join(test_dir, "repo.py")
api_py = os.path.join(test_dir, "api.py")
util_py = os.path.join(test_dir, "util.py")

with open(db_py, "w") as f:
    f.write("class Database:\n    def connect(self):\n        pass\n")
with open(repo_py, "w") as f:
    f.write("import db\nclass Repo:\n    def get(self):\n        pass\n")
with open(api_py, "w") as f:
    f.write("import repo\nimport util\nclass Api:\n    def run(self):\n        pass\n")
with open(util_py, "w") as f:
    f.write("def helper():\n    pass\n")

# Fresh graph DB instance
gdb = server.GraphDatabase()
gdb.update_node(db_py, DependencyPayload(classes=[ClassInfo(name="Database", methods=["connect"])]))
gdb.update_node(repo_py, DependencyPayload(imports=["db"], classes=[ClassInfo(name="Repo", methods=["get"])]))
gdb.update_node(api_py, DependencyPayload(imports=["repo", "util"], classes=[ClassInfo(name="Api", methods=["run"])]))
gdb.update_node(util_py, DependencyPayload(classes=[ClassInfo(name="Helper")]))

# Manually insert edges since the GraphDatabase's fast logic uses exact module paths matching.
# We want: db <- repo <- api -> util
gdb.graph.add_edge(repo_py, db_py, type="IMPORTS")
gdb.graph.add_edge(api_py, repo_py, type="IMPORTS")
gdb.graph.add_edge(api_py, util_py, type="IMPORTS")


print("\n" + "=" * 60)
print("TEST GROUP 1: Subgraph Isolation")
print("=" * 60)

# Simulate crash in db_py called by repo_py
payload = MockPayload(trig=db_py, trace=[f'File "{repo_py}", line 3, in <module>'])
sub = L2.extract_subgraph(payload, gdb)

report("Seeds trigger node correctly", db_py in sub.nodes and sub.nodes[db_py].get('_is_trigger'))
report("Includes trace nodes", repo_py in sub.nodes and sub.nodes[repo_py].get('_in_trace'))
report("Expands to dependents (API included)", api_py in sub.nodes)
report("Includes external target representations", "util" in sub.nodes or util_py in sub.nodes)
report("Number of nodes bounded", sub.number_of_nodes() <= 10)


print("\n" + "=" * 60)
print("TEST GROUP 2: Tensorization Bridge & VRAM Limits")
print("=" * 60)

import torch

device = torch.device("cpu")
X, edge_index, nmap, seed_mask = L2.graph_to_tensors(sub, payload, device=device)

report("Feature tensor built correctly", X.shape == (sub.number_of_nodes(), L2.FEATURE_DIM))
report("Seed mask flags trigger files", seed_mask.sum().item() >= 1)
report("Original graph un-mutated", "_is_trigger" not in gdb.graph.nodes[db_py])

# Verify edge orientation: importer <- importee (dependent <- crash)
# repo -> db in L1 stores edge (repo, db). edge_index inside GAT should be (db, repo)
db_idx = nmap.get(db_py)
repo_idx = nmap.get(repo_py)
if db_idx is not None and repo_idx is not None:
    found_flow = False
    for i in range(edge_index.shape[1]):
        if edge_index[0, i] == db_idx and edge_index[1, i] == repo_idx:
            found_flow = True
    report("Message passing edges flow crash -> dependent", found_flow)
else:
    report("Message passing edges flow", False, "nodes missing")


print("\n" + "=" * 60)
print("TEST GROUP 3: GAT Propagation & Micro-Burst Lifecycle")
print("=" * 60)

# Run solver internally. It should propagate db_py's activation to repo_py.
resp_dict = L2.solve(payload, gdb)

# Verify vram flush actually sets module-level to None
report("Model unloaded cleanly (VRAM flush)", getattr(L2, "_model", None) is None)

focus = resp_dict["focus_nodes"]
report("Focus nodes extracted", len(focus) > 0)
report("Trigger node prioritized", focus[0] == db_py, f"got {focus[0]} vs {db_py}")
if len(focus) > 1:
    report("Dependent node activated", focus[1] == repo_py or focus[1] == api_py, f"got {focus[1]}")


print("\n" + "=" * 60)
print("TEST GROUP 4: Diagnostic Slicing (Zero Hallucination)")
print("=" * 60)

ctx = resp_dict["dense_context"]
report("Returns string payload", isinstance(ctx, str))
report("Contains physical node label", db_py in ctx)
report("Contains code logic from file", "class Database:" in ctx)
report("Restricts output size", len(ctx.split()) < 800)


print("\n" + "=" * 60)
print("TEST GROUP 5: FastAPI E2E (Solve Endpoint)")
print("=" * 60)

import urllib.request

def start_server():
    import uvicorn
    import importlib.util
    spec = importlib.util.spec_from_file_location('server2', '/home/chris_sunny/GNN_memory/reactive-gnn-api-server.py')
    srv = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(srv)
    # Seed its GDB
    srv.graph_db = gdb
    uvicorn.run(srv.app, host="127.0.0.1", port=8322, log_level="error")

t = threading.Thread(target=start_server, daemon=True)
t.start()
time.sleep(2)

e2e_payload = {
    "session_id": "e2e_1",
    "error_type": "ConnectionError",
    "message": "Failed to connect to db",
    "triggering_file": db_py,
    "stack_trace": [f'File "{repo_py}", line 3']
}

try:
    req = urllib.request.Request(
        "http://127.0.0.1:8322/api/v1/gnn/solve",
        data=json.dumps(e2e_payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    resp = urllib.request.urlopen(req, timeout=10)
    result = json.loads(resp.read().decode())

    report("E2E Solve returns 200 JSON", resp.status == 200)
    report("E2E Status success", result.get("status") == "success")
    report("vram_flushed boolean returned", result.get("vram_flushed") is True)
    report("dense_context string returned", isinstance(result.get("dense_context"), str) and len(result.get("dense_context")) > 0)
    report("inference_time_ms metric returned", isinstance(result.get("inference_time_ms"), int))
except Exception as e:
    report("E2E Solve API", False, str(e))


shutil.rmtree(test_dir, ignore_errors=True)

print("\n" + "=" * 60)
print(f"RESULTS: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
print("=" * 60)

sys.exit(0 if FAIL == 0 else 1)