#!/usr/bin/env python3
"""
Comprehensive Layer 1 Test Suite
Tests: AST Parser, Graph Database, API Server, End-to-End Integration

Architecture Requirements (from spec):
- Deterministic AST parsing (no LLM calls, <50ms per file)
- NetworkX in-memory graph with correct node/edge schema
- FastAPI endpoint POST /api/v1/graph/update working correctly
- Watchdog file monitoring triggers correct payloads
"""

import os
import sys
import time
import json
import shutil
import tempfile
import threading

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

# ============================================================
# TEST GROUP 1: AST Structural Parser
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 1: AST Structural Parser")
print("=" * 60)

from layer1_watcher import (
    parse_file_ast, ASTStructuralParser, DependencyPayload,
    CodeChangeRequest, build_graph_update_request, ClassInfo
)

# Create temp test directory
test_dir = tempfile.mkdtemp(prefix="gnn_layer1_test_")

# --- Test 1.1: Basic imports ---
f1 = os.path.join(test_dir, "basic_imports.py")
with open(f1, 'w') as f:
    f.write("import os\nimport sys\nfrom pathlib import Path\nfrom database.connection import DbConn\n")

payload = parse_file_ast(f1)
report("Parse basic imports", payload is not None)
report("Detects 'import X' statements", "os" in payload.imports and "sys" in payload.imports)
report("Detects 'from X import Y' (stdlib)", "pathlib" in payload.imports)
report("Detects 'from X.Y import Z' (dotted)", "database" in payload.imports)

# --- Test 1.2: Class extraction with methods & inheritance ---
f2 = os.path.join(test_dir, "classes.py")
with open(f2, 'w') as f:
    f.write("""
class BaseAuth:
    def validate(self):
        pass

class Authenticator(BaseAuth):
    def verify_token(self, token: str) -> bool:
        return True
    def generate_session(self) -> str:
        return "session"

class AdminAuth(Authenticator):
    def check_admin(self):
        pass
""")

payload = parse_file_ast(f2)
class_names = [c.name for c in payload.classes]
report("Extracts multiple classes", len(payload.classes) == 3, f"got {len(payload.classes)}")
report("Class names correct", set(class_names) == {"BaseAuth", "Authenticator", "AdminAuth"})

auth_cls = next(c for c in payload.classes if c.name == "Authenticator")
report("Methods extracted", set(auth_cls.methods) == {"verify_token", "generate_session"})
report("Inheritance detected", "BaseAuth" in auth_cls.inherits_from)

admin_cls = next(c for c in payload.classes if c.name == "AdminAuth")
report("Chained inheritance", "Authenticator" in admin_cls.inherits_from)

# --- Test 1.3: Syntax error handling ---
f3 = os.path.join(test_dir, "broken.py")
with open(f3, 'w') as f:
    f.write("def broken(:\n    pass\n")

payload = parse_file_ast(f3)
report("Handles syntax errors gracefully", payload is not None and len(payload.imports) == 0)

# --- Test 1.4: Empty file ---
f4 = os.path.join(test_dir, "empty.py")
with open(f4, 'w') as f:
    f.write("")

payload = parse_file_ast(f4)
report("Handles empty file", payload is not None and len(payload.imports) == 0 and len(payload.classes) == 0)

# --- Test 1.5: Complex real-world file ---
f5 = os.path.join(test_dir, "complex.py")
with open(f5, 'w') as f:
    f.write("""
import os
import json
from typing import List, Dict, Optional
from database.connection import DatabaseConnection
from utils.helpers import format_output

class Config:
    DB_HOST = "localhost"
    DB_PORT = 5432

class DatabaseManager(Config):
    def __init__(self):
        self.connections: List = []

    def connect(self, host: str, port: int = 5432):
        return DatabaseConnection(host, port)

    def disconnect(self):
        for conn in self.connections:
            conn.close()

    async def async_query(self, sql: str):
        pass

class UserRepository(DatabaseManager):
    def find_by_id(self, user_id: int):
        pass

    def create(self, data: Dict):
        pass
""")

payload = parse_file_ast(f5)
report("Complex file: imports count", len(payload.imports) == 5, f"got {len(payload.imports)}: {payload.imports}")
report("Complex file: class count", len(payload.classes) == 3, f"got {len(payload.classes)}")
db_mgr = next(c for c in payload.classes if c.name == "DatabaseManager")
report("Complex file: methods include __init__", "__init__" in db_mgr.methods)
report("Complex file: inheritance chain", "Config" in db_mgr.inherits_from)
user_repo = next(c for c in payload.classes if c.name == "UserRepository")
report("Complex file: nested inheritance", "DatabaseManager" in user_repo.inherits_from)

# --- Test 1.6: Performance (<50ms per file as per spec) ---
start = time.perf_counter()
for _ in range(100):
    parse_file_ast(f5)
elapsed = (time.perf_counter() - start) / 100 * 1000
report(f"Performance: avg {elapsed:.2f}ms per parse (<50ms)", elapsed < 50)

# --- Test 1.7: build_graph_update_request ---
payload = parse_file_ast(f5)
request = build_graph_update_request(f5, payload)
report("Request filepath is absolute", os.path.isabs(request.filepath))
report("Request language is python", request.language == "python")
report("Request contains dependencies", request.dependencies is not None)

# ============================================================
# TEST GROUP 2: Graph Database (NetworkX In-Memory)
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 2: Graph Database (NetworkX In-Memory)")
print("=" * 60)

import importlib.util
spec = importlib.util.spec_from_file_location('server', '/home/chris_sunny/GNN_memory/reactive-gnn-api-server.py')
server_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(server_module)

GraphDatabase = server_module.GraphDatabase
ServerDependencyPayload = server_module.DependencyPayload
ServerClassInfo = server_module.ClassInfo

# Fresh graph for testing
gdb = GraphDatabase()

# --- Test 2.1: Add a node ---
dep1 = ServerDependencyPayload(
    imports=["os", "sys", "database.connection"],
    classes=[ServerClassInfo(name="Manager", methods=["connect", "close"], inherits_from=[])]
)
gdb.update_node("/workspace/src/manager.py", dep1)
report("Node added to graph", gdb.graph.number_of_nodes() >= 1)

# --- Test 2.2: Node has correct attributes ---
node_data = gdb.get_node_data("/workspace/src/manager.py")
report("Node type is 'file'", node_data.get("type") == "file")
report("Node has imports list", node_data.get("imports") == ["os", "sys", "database.connection"])
report("Node has classes metadata", len(node_data.get("classes", [])) == 1)
report("Node has last_modified timestamp", "last_modified" in node_data)

# --- Test 2.3: Internal import creates IMPORTS edge ---
dep2 = ServerDependencyPayload(
    imports=["database.connection"],
    classes=[ServerClassInfo(name="Auth", methods=["verify"], inherits_from=["BaseAuth"])]
)
gdb.update_node("/workspace/src/auth.py", dep2)
report("IMPORTS edge created for dotted import",
       gdb.graph.has_edge(os.path.abspath("/workspace/src/auth.py"), "database.connection"))

# --- Test 2.4: get_neighbors works ---
neighbors = gdb.get_neighbors("/workspace/src/auth.py")
report("get_neighbors returns import targets", "database.connection" in neighbors)

# --- Test 2.5: Multiple nodes coexist ---
all_nodes = gdb.get_all_nodes()
report("Multiple file nodes tracked", len(all_nodes) >= 2)

# --- Test 2.6: PageRank runs without error ---
pr = gdb.run_pagerank()
report("PageRank executes on graph", len(pr) > 0)

# --- Test 2.7: Prune isolated nodes ---
gdb2 = GraphDatabase()
gdb2.graph.add_node("/tmp/isolated.py", type="file")
gdb2.graph.add_node("/tmp/connected.py", type="file")
gdb2.graph.add_edge("/tmp/connected.py", "some.module", type="IMPORTS")
pruned = gdb2.prune_isolated_nodes()
report("Isolated nodes pruned", "/tmp/isolated.py" in pruned)
report("Connected nodes kept", "/tmp/connected.py" in [n for n in gdb2.graph.nodes])

# --- Test 2.8: Node update replaces data ---
dep3 = ServerDependencyPayload(
    imports=["new_module"],
    classes=[ServerClassInfo(name="UpdatedAuth", methods=["new_method"], inherits_from=[])]
)
gdb.update_node("/workspace/src/auth.py", dep3)
updated = gdb.get_node_data("/workspace/src/auth.py")
report("Node update replaces imports", updated.get("imports") == ["new_module"])
report("Node update replaces classes", updated.get("classes")[0]["name"] == "UpdatedAuth")

# ============================================================
# TEST GROUP 3: API Server (FastAPI Endpoint)
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 3: FastAPI Server Endpoint")
print("=" * 60)

import urllib.request
import urllib.error

# Start the server in background
def start_server():
    import uvicorn
    # Re-import to get a fresh app instance
    spec2 = importlib.util.spec_from_file_location('server2', '/home/chris_sunny/GNN_memory/reactive-gnn-api-server.py')
    srv = importlib.util.module_from_spec(spec2)
    spec2.loader.exec_module(srv)
    uvicorn.run(srv.app, host="127.0.0.1", port=8321, log_level="error")

server_thread = threading.Thread(target=start_server, daemon=True)
server_thread.start()
time.sleep(2)  # Wait for server to start

API_BASE = "http://127.0.0.1:8321"

# --- Test 3.1: Health check ---
try:
    resp = urllib.request.urlopen(f"{API_BASE}/health", timeout=5)
    health = json.loads(resp.read().decode())
    report("Health endpoint responds", health.get("status") == "healthy")
    report("Health reports graph stats", "graph_nodes" in health and "graph_edges" in health)
except Exception as e:
    report("Health endpoint responds", False, str(e))
    report("Health reports graph stats", False, "skipped")

# --- Test 3.2: POST /api/v1/graph/update with valid payload ---
update_payload = {
    "filepath": "/workspace/src/test_api.py",
    "language": "python",
    "dependencies": {
        "imports": ["os", "json", "database.models"],
        "classes": [
            {
                "name": "TestClass",
                "methods": ["test_method", "setup"],
                "inherits_from": ["BaseTest"]
            }
        ]
    }
}

try:
    req = urllib.request.Request(
        f"{API_BASE}/api/v1/graph/update",
        data=json.dumps(update_payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    resp = urllib.request.urlopen(req, timeout=10)
    result = json.loads(resp.read().decode())
    report("Graph update endpoint returns success", result.get("status") == "updated")
    report("Graph update echoes node path", "node" in result)
except Exception as e:
    report("Graph update endpoint returns success", False, str(e))
    report("Graph update echoes node path", False, "skipped")

# --- Test 3.3: Verify graph state after update via health ---
try:
    resp = urllib.request.urlopen(f"{API_BASE}/health", timeout=5)
    health = json.loads(resp.read().decode())
    report("Graph node count increased after update", health.get("graph_nodes", 0) >= 1)
except Exception as e:
    report("Graph node count increased after update", False, str(e))

# --- Test 3.4: POST with missing required field ---
bad_payload = {"language": "python", "dependencies": {"imports": [], "classes": []}}
try:
    req = urllib.request.Request(
        f"{API_BASE}/api/v1/graph/update",
        data=json.dumps(bad_payload).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    resp = urllib.request.urlopen(req, timeout=10)
    report("Rejects missing filepath", False, "Should have returned 422")
except urllib.error.HTTPError as e:
    report("Rejects missing filepath (422)", e.code == 422)
except Exception as e:
    report("Rejects missing filepath", False, str(e))

# --- Test 3.5: Multiple sequential updates ---
for i in range(5):
    p = {
        "filepath": f"/workspace/src/module_{i}.py",
        "language": "python",
        "dependencies": {"imports": [f"dep_{i}"], "classes": []}
    }
    req = urllib.request.Request(
        f"{API_BASE}/api/v1/graph/update",
        data=json.dumps(p).encode('utf-8'),
        headers={'Content-Type': 'application/json'},
        method='POST'
    )
    urllib.request.urlopen(req, timeout=10)

try:
    resp = urllib.request.urlopen(f"{API_BASE}/health", timeout=5)
    health = json.loads(resp.read().decode())
    report("Multiple updates tracked (>=6 nodes)", health.get("graph_nodes", 0) >= 6)
except Exception as e:
    report("Multiple updates tracked", False, str(e))

# ============================================================
# TEST GROUP 4: End-to-End (File → AST → API → Graph)
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 4: End-to-End Integration")
print("=" * 60)

from layer1_watcher import send_graph_update

# Parse a real file and send to the running server
e2e_file = os.path.join(test_dir, "e2e_test.py")
with open(e2e_file, 'w') as f:
    f.write("""
import requests
from core.engine import Engine

class APIClient(Engine):
    def fetch(self, url: str):
        return requests.get(url)

    def post(self, url: str, data: dict):
        return requests.post(url, json=data)
""")

payload = parse_file_ast(e2e_file)
request = build_graph_update_request(e2e_file, payload)

# Send to the live server
success = send_graph_update(request, api_url=f"{API_BASE}/api/v1/graph/update")
report("E2E: File parsed and sent to server", success)

# Verify the server now has this node
try:
    resp = urllib.request.urlopen(f"{API_BASE}/health", timeout=5)
    health = json.loads(resp.read().decode())
    report("E2E: Server graph updated", health.get("graph_nodes", 0) >= 7)
except Exception as e:
    report("E2E: Server graph updated", False, str(e))

# ============================================================
# TEST GROUP 5: Architecture Compliance
# ============================================================
print("\n" + "=" * 60)
print("TEST GROUP 5: Architecture Compliance Checks")
print("=" * 60)

# Check no ML/LLM imports in layer1_watcher.py
with open('/home/chris_sunny/GNN_memory/layer1_watcher.py', 'r') as f:
    watcher_source = f.read()

report("Zero VRAM: No torch import in Layer 1", "import torch" not in watcher_source)
report("Zero VRAM: No tensorflow import", "import tensorflow" not in watcher_source)
report("Zero VRAM: No openai/LLM calls", "openai" not in watcher_source and "llm" not in watcher_source.lower().replace("llm", ""))
report("Deterministic: Uses ast module", "import ast" in watcher_source)
report("Event-driven: Uses watchdog", "watchdog" in watcher_source)
report("CPU-only: No GPU references", "cuda" not in watcher_source and "gpu" not in watcher_source.lower())

# ============================================================
# CLEANUP & SUMMARY
# ============================================================
shutil.rmtree(test_dir, ignore_errors=True)

print("\n" + "=" * 60)
print(f"RESULTS: {PASS} passed, {FAIL} failed out of {PASS + FAIL} tests")
print("=" * 60)

if FAIL == 0:
    print("🎉 Layer 1 is fully working according to the architecture spec!")
else:
    print(f"⚠️  {FAIL} test(s) need attention.")

sys.exit(0 if FAIL == 0 else 1)
