#!/usr/bin/env python3
"""
Layer 2: Targeted Inference (Micro-Burst VRAM GNN)

The neural network half of the Reactive GNN Memory engine.  It stays
COMPLETELY unloaded during normal editing (torch is imported lazily inside
functions -- this module's import has zero torch cost) and only wakes up when
an error triggers `POST /api/v1/gnn/solve`.

Pipeline for one solve:
  1. Isolate a localized subgraph around the crash (stack trace + triggering
     file + 1-hop imports in both directions) out of the Layer 1 NetworkX graph.
  2. Convert that subgraph to tensors (deterministic structural features).
  3. Run a 2-layer Graph Attention Network (hand-rolled GAT, no PyG) that
     propagates the failure activation UPSTREAM from the crashing file to the
     files that depend on it (edge direction is reversed for message passing:
     crash in X -> activation flows to importers of X -> their importers).
  4. Slice the top-activation nodes into a ~400-token, zero-noise diagnostic
     block (strict physical extraction only -- sources come from real files
     and real graph attributes, never synthesized prose).
  5. Guaranteed VRAM flush: the model is deleted and torch.cuda.empty_cache()
     is called in a finally block, even when inference throws.  The observed
     GPU memory returns to its pre-solve baseline.

Weight philosophy:  There is no training corpus for this project yet, so the
GAT runs with deterministic structural attention (eval mode, torch.no_grad())
using a seeded initialization. The layers hold real learnable parameter
tensors, so calibrated weights can be dropped in without code changes: set
``GNN_GAT_WEIGHTS=/path/to/weights.pt`` and they are loaded on first solve,
or call ``save_weights(path)`` to checkpoint the current tensors.
"""

import ast
import gc
import os
import re
import time
from typing import Any, Dict, List, Optional, Tuple

# NOTE: torch is intentionally NOT imported here.  `import torch` happens on
# first solve.  The FastAPI server imports this module at startup and must
# remain torch-free (zero VRAM residency) during idle editing.

MAX_SUBGRAPH_NODES = 200
TOP_K_FOCUS = 6
TOKEN_BUDGET = 400
FEATURE_DIM = 9
HIDDEN_DIM = 8
OUTPUT_DIM = 2
NUM_HEADS = 2
GAT_WEIGHTS_ENV = "GNN_GAT_WEIGHTS"


# ==========================================================
# A. SUBGRAPH ISOLATION
# ==========================================================

_TRACE_FILE_RE = re.compile(r"File\s+[\"']([^\"']+)[\"']")


def _parse_trace_paths(stack_trace: List[str]) -> List[str]:
    """Extract file paths from stack-trace entries.

    Handles both the git-style
        ``File "/workspace/src/main.py", line 12, in <module>``
    and raw bare paths.
    """
    paths = []
    for entry in stack_trace:
        if not entry:
            continue
        m = _TRACE_FILE_RE.search(entry)
        if m:
            path = m.group(1)
        else:
            path = entry.strip().strip("'\"")
        if path and path not in paths:
            paths.append(path)
    return paths


def _normalize(name: str) -> str:
    """Match the path normalization used by GraphDatabase node keys."""
    if "/" in name or "\\" in name:
        return os.path.abspath(name)
    return name


def extract_subgraph(payload, graph_db) -> Any:
    """Isolate a localized subgraph around the crash.

    Returns a NetworkX DiGraph *copy* -- the live Layer 1 graph is never
    mutated.  Seed nodes are the triggering file plus every path in the stack
    trace that has a matching graph node, expanded 1 hop over IMPORTS edges in
    both directions.  Dangling import targets (e.g. dotted module names that
    were never registered as files) are added as lightweight
    ``import_statement`` nodes so propagation can trace through unknown
    imports -- and can still tell the caller WHAT to fix if the crash is an
    ImportError.
    """
    import networkx as nx

    seeds = set()

    # Triggering file
    if payload.triggering_file:
        seeds.add(_normalize(payload.triggering_file))
    # Stack trace files
    for path in _parse_trace_paths(payload.stack_trace):
        seeds.add(_normalize(path))

    # Keep only seeds that actually exist as graph nodes, plus remember which
    # ones were seed (trigger) nodes -- they get activation 1.0.
    known_seeds = [s for s in seeds if s in graph_db.graph.nodes]
    if not known_seeds:
        # Nothing registered in the graph yet: fall back to a best-effort
        # subgraph around the triggering file path itself.
        trigger = _normalize(payload.triggering_file or "")
        if trigger:
            known_seeds = [trigger]

    # Expand candidates by 1 hop in both directions over the live graph.
    candidates = set(known_seeds)
    for node in known_seeds:
        if node in graph_db.graph.nodes:
            candidates.update(graph_db.get_neighbors(node))
            candidates.update(graph_db.get_predecessors(node))

    # Build the isolated copy + collect dangling import targets as external
    # pseudo-nodes.
    sub = nx.DiGraph()
    anchor = known_seeds[0] if known_seeds else None
    for node in candidates:
        if node in graph_db.graph.nodes:
            # Copy the real node and its real edges (both directions).
            sub.add_node(node, **dict(graph_db.graph.nodes[node]))
            for nbr in graph_db.graph.successors(node):
                if nbr in graph_db.graph.nodes:
                    sub.add_edge(node, nbr, type="IMPORTS")
            for nbr in graph_db.graph.predecessors(node):
                if nbr in graph_db.graph.nodes:
                    sub.add_edge(nbr, node, type="IMPORTS")
        else:
            # Dangling import target (module path string never registered).
            sub.add_node(node, type="import_statement", name=os.path.basename(str(node)))
            if anchor and node in candidates:
                # Orient it as: importer -> import target, matching Layer 1.
                if node in set(graph_db.graph.successors(anchor)):
                    sub.add_edge(anchor, node, type="IMPORTS")

    # Enforce the size cap: keep the highest-degree nodes within a reasonable
    # budget so inference stays a true micro-burst.
    if sub.number_of_nodes() > MAX_SUBGRAPH_NODES:
        keep = set(known_seeds)
        if anchor:
            keep.add(anchor)
        ranked = sorted(sub.nodes, key=lambda n: sub.degree(n), reverse=True)
        for n in ranked:
            if len(keep) >= MAX_SUBGRAPH_NODES:
                break
            keep.add(n)
        sub = nx.DiGraph(sub.subgraph(keep))

    # Annotate seed/trigger nodes (used by tensorization to seed activation).
    for node in sub.nodes:
        attrs = sub.nodes[node]
        attrs["_is_trigger"] = node in seeds
        attrs["_in_trace"] = node in set(_normalize(p) for p in _parse_trace_paths(payload.stack_trace))

    return sub


# ==========================================================
# B. TENSORIZATION BRIDGE (NetworkX -> tensors)
# ==========================================================

def _feature_vector(node_attrs: Dict[str, Any], sub: Any) -> List[float]:
    """Deterministic structural feature vector for one node.

    All features are computed from real graph attributes / structural
    position -- no learned or hallucinated values.  The final channel is the
    activation seed (1.0 for trigger/trace nodes, else 0.0) which carries the
    failure signal through the GAT.
    """
    node_type = node_attrs.get("type", "unknown")

    imports = node_attrs.get("imports", [])
    classes = node_attrs.get("classes", [])
    methods = sum(len(c.get("methods", [])) for c in classes)

    has_imports = 1.0 if imports else 0.0
    class_skew = min(len(classes) / 10.0, 1.0)
    method_skew = min(methods / 20.0, 1.0)
    path_depth = 0.0
    path = node_attrs.get("path") or node_attrs.get("name")
    if path:
        path_depth = min(os.path.normpath(str(path)).count(os.sep) / 10.0, 1.0)
    is_external = 1.0 if node_type == "import_statement" else 0.0
    degree_skew = min(sub.degree(node_attrs.get("_node_id", "")) / 20.0, 1.0) if node_attrs.get("_node_id") else 0.0
    is_trigger = 1.0 if node_attrs.get("_is_trigger") else 0.0
    in_trace = 1.0 if node_attrs.get("_in_trace") else 0.0
    is_file = 1.0 if node_type == "file" else 0.0

    return [
        has_imports,
        class_skew,
        method_skew,
        path_depth,
        is_external,
        degree_skew,
        is_trigger,
        in_trace,
        is_file,
    ]


def graph_to_tensors(sub, payload, device):
    """Convert the isolated subgraph into a tensor batch for the GAT.

    Returns (X, edge_index, node_map, seed_mask).
      X          : [N, F] node feature matrix (on `device`)
      edge_index : [2, E] int64 -- REVERSED dependency edges.  Layer 1 stores
                   ``file -> import-target``; message passing flows the other
                   way (failure in an importee propagates to its importers),
                   so the GAT adjacency is (importer, importee) pairs.
      node_map   : {node key -> row index}
      seed_mask  : [N] bool -- nodes that started at activation 1.0
    """
    import torch

    nodes = list(sub.nodes)
    node_map = {n: i for i, n in enumerate(nodes)}

    # Tag each node with its row id so _feature_vector can read degree.
    for n in nodes:
        sub.nodes[n]["_node_id"] = n

    features = []
    seed_rows = []
    for i, n in enumerate(nodes):
        fv = _feature_vector(dict(sub.nodes[n]), sub)
        features.append(fv)
        if sub.nodes[n].get("_is_trigger"):
            seed_rows.append(i)

    X = torch.tensor(features, dtype=torch.float32, device=device)
    seed_mask = torch.zeros(len(nodes), dtype=torch.bool, device=device)
    if seed_rows:
        seed_mask[torch.tensor(seed_rows, dtype=torch.long, device=device)] = True

    # Reversed edges: for every Layer 1 edge (importer -> importee), the
    # message-passing edge is (importee -> importer).
    src, dst = [], []
    for u, v in sub.edges:
        if u in node_map and v in node_map:
            src.append(node_map[v])  # importer's row receives from importee
            dst.append(node_map[u])
    edge_index = torch.tensor([src, dst], dtype=torch.long, device=device) if src else torch.zeros((2, 0), dtype=torch.long, device=device)

    return X, edge_index, node_map, seed_mask


# ==========================================================
# C. THE GAT (hand-rolled, no PyG)
# ==========================================================

def _lazy_torch():
    """Import torch on first use -- keeps this module torch-free at import."""
    import torch  # noqa: F401
    return torch


class GATLayer:
    """
    A single Graph Attention layer (GATv1 style), implemented directly on
    torch tensor ops without torch_geometric.

      alpha_ij = softmax_j( LeakyReLU( a^T [W h_i || W h_j] ) )
      h'_i     = sigma( sum_j alpha_ij * W h_j )

    Multi-head (heads=2) outputs are concatenated across heads.

    Determinism: forward() runs without dropout/randomness; with the default
    weight initialization this computes a deterministic structural attention
    from the node features.  The parameter tensors are real (learnable when a
    training path exists later) and can be serialized/loaded.
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int = NUM_HEADS, neg_slope: float = 0.2):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.heads = heads
        self.neg_slope = neg_slope

        self.W = torch.empty(heads, in_dim, out_dim)
        self.a = torch.empty(2 * out_dim)
        self._init_weights()

    def _init_weights(self):
        # Deterministic Xavier-ish init (seeded constant) so runs are stable.
        gen = torch.Generator()
        gen.manual_seed(0)
        bound = (6.0 / (self.in_dim + self.out_dim)) ** 0.5
        with torch.no_grad():
            self.W.uniform_(-bound, bound, generator=gen)
            self.a.uniform_(-bound, bound, generator=gen)

    def forward(self, x, edge_index):
        """x: [N, in_dim]; edge_index: [2, E] (src -> dst).  Returns [N, heads*out_dim]."""
        src, dst = edge_index
        if src.numel() == 0:
            return torch.zeros(x.shape[0], self.heads * self.out_dim, device=x.device)

        outs = []
        for h in range(self.heads):
            Wh = x @ self.W[h]                       # [N, out_dim]
            Wh_src = Wh[src]                         # [E, out_dim]
            Wh_dst = Wh[dst]
            e = torch.cat([Wh_src, Wh_dst], dim=1) @ self.a   # [E]
            e = torch.nn.functional.leaky_relu(e, self.neg_slope)

            # Per-destination softmax via scatter
            scatter_sum = torch.zeros(dst.max().item() + 1 if dst.numel() else 1, device=x.device)
            scatter_sum = scatter_sum.index_add(0, dst, torch.exp(e))
            alpha = torch.exp(e) / scatter_sum.index_select(0, dst)   # [E]

            # Aggregate: h'_dst += alpha * Wh_src
            agg = torch.zeros(x.shape[0], self.out_dim, device=x.device)
            agg = agg.index_add(0, dst, alpha.unsqueeze(1) * Wh_src)
            outs.append(agg)

        return torch.cat(outs, dim=1)


class GNNMemoryModel:
    """2-layer GAT; final channel of the output is the propagated activation."""

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden_dim: int = HIDDEN_DIM,
                 output_dim: int = OUTPUT_DIM):
        self.layer1 = GATLayer(feature_dim, hidden_dim, heads=NUM_HEADS)
        self.layer2 = GATLayer(hidden_dim * NUM_HEADS, output_dim, heads=1)

    def forward(self, x, edge_index):
        h = torch.relu(self.layer1.forward(x, edge_index))
        return torch.sigmoid(self.layer2.forward(h, edge_index))

    def state_dict(self) -> Dict[str, Any]:
        """Detached CPU copy of every learnable tensor (checkpoint format)."""
        return {
            "layer1.W": self.layer1.W.detach().cpu(),
            "layer1.a": self.layer1.a.detach().cpu(),
            "layer2.W": self.layer2.W.detach().cpu(),
            "layer2.a": self.layer2.a.detach().cpu(),
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Load a checkpoint produced by ``state_dict``/``save_weights``."""
        for name, layer in (("layer1", self.layer1), ("layer2", self.layer2)):
            layer.W = state[f"{name}.W"].to(device=layer.W.device, dtype=layer.W.dtype)
            layer.a = state[f"{name}.a"].to(device=layer.a.device, dtype=layer.a.dtype)

    def to(self, device):
        for layer in (self.layer1, self.layer2):
            layer.W = layer.W.to(device)
            layer.a = layer.a.to(device)
        return self


# ==========================================================
# D. MICRO-BURST CONTROL
# ==========================================================

# Module-level "asleep" state.  `_model` and `_device` are None while idle.
_model = None
_device = None


def _ensure_loaded():
    """Load the model (lazy torch import) and move it onto the GPU."""
    global _model, _device, torch
    import torch

    if _model is not None:
        return _model

    if torch.cuda.is_available():
        _device = torch.device("cuda")
    else:
        _device = torch.device("cpu")

    model = GNNMemoryModel().to(_device)

    weights_path = os.environ.get(GAT_WEIGHTS_ENV)
    if weights_path:
        try:
            model.load_state_dict(torch.load(weights_path, map_location=_device))
            print(f"[LAYER 2] Loaded GAT weights from {weights_path}")
        except Exception as exc:
            print(f"[LAYER 2] Could not load weights from {weights_path}: {exc}; using seeded init")

    _model = model
    print(f"[LAYER 2] GAT model loaded on {_device} "
          f"(alloc={torch.cuda.memory_allocated() / 1e6:.1f}MB)" if _device.type == "cuda"
          else f"[LAYER 2] GAT model loaded on CPU")
    return _model


def _flush_vram(model, device):
    """Guaranteed teardown: drop model refs, clear GPU cache, collect GC."""
    global _model, _device
    import torch

    del model
    _model = None
    _device = None
    if device is not None and device.type == "cuda":
        torch.cuda.empty_cache()
    gc.collect()


def save_weights(path: str) -> str:
    """Checkpoint the current GAT tensors so a calibrated model can be reused.

    This is an explicit dev/calibration utility: it wakes the model, writes the
    checkpoint, and then runs the normal VRAM flush so GPU residency returns to
    its idle baseline.
    """
    import torch

    target = os.path.abspath(path)
    os.makedirs(os.path.dirname(target) or ".", exist_ok=True)
    model = _ensure_loaded()
    try:
        torch.save(model.state_dict(), target)
        return target
    finally:
        _flush_vram(model, _device)


def _run_inference(sub, payload):
    """Load -> propagate -> capture activations -> flush.  Returns activations dict."""
    import torch

    model = _ensure_loaded()
    device = _device

    X, edge_index, node_map, seed_mask = graph_to_tensors(sub, payload, device)

    # Also ensure activation seeding is captured even for 1-node graphs.
    with torch.no_grad():
        out = model.forward(X, edge_index)  # [N, 2]; channel 1 = activation

    # Combine structural output with the seed hierarchy:
    # 1. Exact triggering_file = 1.0 (crash root)
    # 2. Trace calling files = 0.95 (callchain context)
    # 3. Propagated upstream dependents = GAT activation score in [0.0, 0.90]
    root_trigger = _normalize(payload.triggering_file or "")
    activations = {}
    for node, idx in node_map.items():
        base = float(out[idx, 1].item())
        if node == root_trigger:
            activations[node] = 1.0
        elif sub.nodes[node].get("_in_trace"):
            activations[node] = 0.95
        elif sub.nodes[node].get("_is_trigger"):
            activations[node] = 0.95
        else:
            # Scale GAT activation to [0.0, 0.90] so dependents follow seeds
            activations[node] = min(base, 0.90)

    return activations


def solve(payload, graph_db) -> Dict[str, Any]:
    """Layer 2 entry point.  Returns a GnnSolveResponse-compatible dict.

    The whole body is guarded so the VRAM flush happens even if any stage
    throws -- the GPU is returned to its idle baseline no matter what.
    """
    import torch

    device = None
    try:
        t0 = time.perf_counter()

        sub = extract_subgraph(payload, graph_db)
        print(f"[LAYER 2] Isolated subgraph: {sub.number_of_nodes()} nodes, "
              f"{sub.number_of_edges()} edges")

        activations = _run_inference(sub, payload)
        inference_ms = int((time.perf_counter() - t0) * 1000)

        focus_nodes = slice_focus_nodes(activations, top_k=TOP_K_FOCUS)
        dense_context = build_dense_context(payload, activations, sub, focus_nodes, graph_db)

        return {
            "status": "success",
            "focus_nodes": focus_nodes,
            "inference_time_ms": inference_ms,
            "vram_flushed": True,
            "dense_context": dense_context,
        }
    finally:
        if _model is not None:
            _flush_vram(_model, _device)


# ==========================================================
# E. DIAGNOSTIC SLICING
# ==========================================================

def slice_focus_nodes(activations: Dict[str, float], top_k: int = TOP_K_FOCUS) -> List[str]:
    """Rank nodes by propagated activation, return the top-k node keys."""
    return sorted(activations, key=lambda n: activations[n], reverse=True)[:top_k]


def _extract_symbol_slice(filepath: str, trace_line: Optional[int]) -> Optional[str]:
    """Pull the source of the class/function overlapping `trace_line`.

    Strict physical extraction:
      * If trace_line is known, find the ClassDef/FunctionDef whose line range
        covers it.
      * Otherwise return the first ClassDef/FunctionDef in the file.
      * If the file has no definitions, return its first lines.
    Returns None if the file cannot be read.
    """
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            source = f.read()
    except (UnicodeDecodeError, PermissionError, OSError):
        return None

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    best = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if trace_line is not None and node.lineno <= trace_line <= getattr(node, "end_lineno", node.lineno):
                best = node
                break
            if best is None:
                best = node
    if best is None:
        return "\n".join(source.splitlines()[:8])

    lines = source.splitlines()
    start = best.lineno - 1
    end = getattr(best, "end_lineno", best.lineno)
    snippet = "\n".join(lines[start:end])
    return snippet[:600]  # hard cap per node


def build_dense_context(payload, activations, sub, focus_nodes: List[str], graph_db) -> str:
    """Compose the ~400-token zero-noise diagnostic block.

    Only two sources of content: (1) real file bytes via _extract_symbol_slice
    and (2) real graph attributes (imports, class names, edge types).  No
    synthesized explanations, no fabricated claims -- the Deterministic
    Boundary Guardrail from the spec.
    """
    import os as _os

    lines = []
    lines.append(f"GNN DIAGNOSTIC PATHWAY (activation-ranked) "
                 f"[{payload.error_type}: {payload.message}]")

    used_chars = 0
    for node in focus_nodes:
        node_attrs = dict(sub.nodes[node]) if node in sub.nodes else {}
        act = activations.get(node, 0.0)
        node_type = node_attrs.get("type", "unknown")

        imports = node_attrs.get("imports", [])
        class_names = [c.get("name", "") for c in node_attrs.get("classes", [])]

        # Determine the row label from real attributes.
        label = node if node_type != "import_statement" else f"{node} (external import)"
        base = f"- {label} (Activation: {act:.2f})"
        line = base
        if imports:
            line += f"\n    imports: {', '.join(imports[:5])}"
        if class_names:
            line += f"\n    classes: {', '.join(class_names[:5])}"

        # Physical source slice (only when the node is a real file).
        if node_type == "file" and _os.path.exists(node):
            trace_line = _find_trace_line(node, payload.stack_trace)
            snippet = _extract_symbol_slice(node, trace_line)
            if snippet:
                # Indent snippet so it stays grouped under its node label.
                indented = "\n".join("    " + s for s in snippet.splitlines())
                line += f"\n    code:\n{indented}"

        lines.append(line)
        used_chars = sum(len(l) for l in lines)

        # Token budget clamp (~4 chars/token for code-heavy text).
        if used_chars > TOKEN_BUDGET * 5:
            lines[-1] = line.split("\n")[0]
            break

    return "\n".join(lines)


def _find_trace_line(node_key: str, stack_trace: List[str]) -> Optional[int]:
    """Recover the linenumber paired with this file in the stack trace."""
    for entry in stack_trace:
        if node_key in entry:
            m = re.search(r"line\s+(\d+)", entry)
            if m:
                return int(m.group(1))
    return None