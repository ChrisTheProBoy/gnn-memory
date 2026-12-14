#!/usr/bin/env python3
"""
Layer 3: Batch Synthesis & Session-End Compression (Zero VRAM / CPU-Bound)

Orchestrates session-end graph consolidation:
  1. Personalized PageRank + Graph Convolutional Diffusion for structural centrality.
  2. Deterministic pruning of dead-ends, scratchpads, and cold unreferenced artifacts.
  3. Generation of deterministic, zero-hallucination `context.md` architectural summaries.
  4. Fast serialization / deserialization of graph topology (.gnn_graph.json / .gz).
"""

import os
import re
import json
import gzip
import time
import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple
import networkx as nx


# ==========================================================
# 1. CONFIGURATION & DATA STRUCTURES
# ==========================================================

@dataclass
class SynthesisConfig:
    pagerank_alpha: float = 0.85
    personalization_weight: float = 3.0
    diffusion_gamma: float = 0.70
    whitelist_entrypoints: bool = True
    prune_scratchpads: bool = True
    context_output_path: str = "/home/chris_sunny/GNN_memory/context.md"
    graph_output_path: str = "/home/chris_sunny/GNN_memory/.gnn_graph.json"
    compressed_graph: bool = False
    apply_pruning: bool = True
    top_k_components: int = 15


@dataclass
class SynthesisResult:
    session_id: str
    total_nodes_before: int
    total_nodes_after: int
    pruned_nodes: List[str]
    pruning_reasons: Dict[str, str]
    top_nodes: List[Dict[str, Any]]
    context_file_path: str
    graph_file_path: str
    duration_ms: int


PROTECTED_BASENAMES = {
    "main.py",
    "app.py",
    "server.py",
    "__init__.py",
    "cli.py",
    "manage.py",
    "wsgi.py",
    "asgi.py",
    "index.py",
}

SCRATCHPAD_PATTERNS = [
    re.compile(r"^.*(scratch|tmp|temp|snippet|dump|scratchpad|sandbox).*$", re.IGNORECASE),
    re.compile(r"^.*test_scratch.*\.py$", re.IGNORECASE),
]

COLD_TEST_PATTERNS = [
    re.compile(r"^.*(test_.*|.*_test)\.py$", re.IGNORECASE),
]


# ==========================================================
# 2. STRUCTURAL IMPORTANCE & GRAPH DIFFUSION
# ==========================================================

def compute_structural_importance(
    graph: nx.DiGraph,
    modified_nodes: Optional[Set[str]] = None,
    alpha: float = 0.85,
    gamma: float = 0.70,
    personalization_weight: float = 3.0,
) -> Dict[str, float]:
    """
    Computes global structural importance using Personalized PageRank followed
    by symmetric normalized graph convolutional diffusion.

    Args:
        graph: In-memory NetworkX DiGraph from Layer 1.
        modified_nodes: Set of file paths modified during the active session.
        alpha: PageRank damping factor (default: 0.85).
        gamma: Retention ratio for PageRank vs neighborhood diffusion (default: 0.70).
        personalization_weight: Weight boost beta for session edits (default: 3.0).

    Returns:
        Dict mapping node_id to normalized structural score in [0.0, 1.0].
    """
    if graph.number_of_nodes() == 0:
        return {}

    nodes = list(graph.nodes)
    if len(nodes) == 1:
        return {nodes[0]: 1.0}

    modified_nodes = modified_nodes or set()

    # Step 1: Compute Personalized PageRank Vector
    p_vector = {}
    for node in nodes:
        p_vector[node] = personalization_weight if node in modified_nodes else 1.0

    sum_p = sum(p_vector.values())
    if sum_p > 0:
        p_vector = {k: v / sum_p for k, v in p_vector.items()}
    else:
        p_vector = {k: 1.0 / len(nodes) for k in nodes}

    try:
        pr_scores = nx.pagerank(
            graph, alpha=alpha, personalization=p_vector, max_iter=100, tol=1e-6
        )
    except Exception:
        # Fallback to uniform distribution if PageRank fails to converge
        pr_scores = {n: 1.0 / len(nodes) for n in nodes}

    # Step 2: 1-Hop Graph Convolutional Diffusion S^(1)
    # Undirected adjacency with self-loops: A_tilde = A + A^T + I
    # S^(1)(u) = gamma * PR(u) + (1 - gamma) * sum_{v in N(u)} [1 / sqrt(D_u * D_v)] * PR(v)
    degrees = {}
    for n in nodes:
        neighbors = set(graph.successors(n)) | set(graph.predecessors(n))
        degrees[n] = len(neighbors) + 1  # +1 for self-loop

    diffused_scores = {}
    for u in nodes:
        neighbors = set(graph.successors(u)) | set(graph.predecessors(u))
        # Self-loop contribution
        self_weight = 1.0 / degrees[u]
        diffusion_sum = self_weight * pr_scores.get(u, 0.0)

        for v in neighbors:
            edge_norm = 1.0 / math.sqrt(degrees[u] * degrees[v])
            diffusion_sum += edge_norm * pr_scores.get(v, 0.0)

        diffused_scores[u] = gamma * pr_scores.get(u, 0.0) + (1.0 - gamma) * diffusion_sum

    # Step 3: Normalize to [0.0, 1.0]
    max_score = max(diffused_scores.values()) if diffused_scores else 1.0
    if max_score <= 0:
        max_score = 1.0

    return {n: round(score / max_score, 4) for n, score in diffused_scores.items()}


# ==========================================================
# 3. DETERMINISTIC PRUNING & HEURISTIC IDENTIFICATION
# ==========================================================

def identify_prunable_nodes(
    graph: nx.DiGraph,
    modified_nodes: Optional[Set[str]] = None,
    whitelist_entrypoints: bool = True,
) -> Tuple[List[str], Dict[str, str]]:
    """
    Identifies dead-end, scratchpad, and transient cold nodes with exact rationales.
    Strictly preserves whitelisted entry points, session-modified non-scratch files,
    and framework classes.

    Returns:
        Tuple of (list_of_prunable_node_ids, dict_of_node_to_pruning_reason).
    """
    modified_nodes = modified_nodes or set()
    prunable_nodes: List[str] = []
    pruning_reasons: Dict[str, str] = {}

    for node in list(graph.nodes):
        node_attrs = graph.nodes[node]
        node_type = node_attrs.get("type", "file")
        base_name = os.path.basename(str(node))

        # Whitelist Rule 1: Standard entry points -> PROTECTED
        if whitelist_entrypoints and base_name in PROTECTED_BASENAMES:
            continue

        # Whitelist Rule 2: Framework class inheritance preservation -> PROTECTED
        classes = node_attrs.get("classes", [])
        has_framework_base = any(len(c.get("inherits_from", [])) > 0 for c in classes)
        if has_framework_base and graph.in_degree(node) > 0:
            continue

        in_degree = graph.in_degree(node)
        out_degree = graph.out_degree(node)

        # Rule 1: Scratchpad & Debug Artifacts with in_degree == 0
        # (Pruned regardless of session edit since they are transient scratch files)
        is_scratch = any(pattern.match(base_name) for pattern in SCRATCHPAD_PATTERNS)
        if is_scratch and in_degree == 0:
            prunable_nodes.append(node)
            pruning_reasons[node] = "Transient scratchpad/debug artifact with zero inbound dependents"
            continue

        # Whitelist Rule 3: General non-scratchpad files modified in active session -> PROTECTED
        if node in modified_nodes:
            continue

        # Rule 2: Isolated True Dead-Ends (degree = 0)
        if in_degree == 0 and out_degree == 0:
            prunable_nodes.append(node)
            pruning_reasons[node] = "Zero degree isolated dead-end node"
            continue

        # Rule 3: Cold Dangling Leaves & Unreferenced Tests
        if node_type == "import_statement" and in_degree == 0:
            prunable_nodes.append(node)
            pruning_reasons[node] = "Unreferenced dangling external import leaf"
            continue

        is_cold_test = any(pattern.match(base_name) for pattern in COLD_TEST_PATTERNS)
        if is_cold_test and in_degree == 0:
            prunable_nodes.append(node)
            pruning_reasons[node] = "Cold unreferenced test suite not modified in active session"
            continue

    return prunable_nodes, pruning_reasons


def prune_graph(
    graph: nx.DiGraph,
    prunable_nodes: List[str],
) -> Tuple[nx.DiGraph, List[str]]:
    """
    Creates an isolated copy of the graph and removes all prunable nodes without mutating
    the original Layer 1 graph.
    """
    pruned_g = graph.copy()
    actually_pruned = []
    for node in prunable_nodes:
        if node in pruned_g.nodes:
            pruned_g.remove_node(node)
            actually_pruned.append(node)
    return pruned_g, actually_pruned


# ==========================================================
# 4. DETERMINISTIC CONTEXT.MD COMPILATION
# ==========================================================

def generate_context_markdown(
    graph: nx.DiGraph,
    importance_scores: Dict[str, float],
    pruned_nodes: List[str],
    pruning_reasons: Dict[str, str],
    session_id: str,
    output_path: str,
    top_k: int = 15,
    modified_nodes: Optional[Set[str]] = None,
) -> str:
    """
    Generates 100% deterministic, zero-hallucination context.md summarizing
    structural architectural topology, session mutations, and pruned artifacts.
    """
    modified_nodes = modified_nodes or set()
    timestamp_str = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    lines = [
        "# Reactive GNN Memory - Session Architectural Context",
        "",
        f"- Session ID: {session_id}",
        f"- Timestamp: {timestamp_str}",
        f"- Summary: {graph.number_of_nodes()} active nodes, {len(pruned_nodes)} pruned nodes, {graph.number_of_edges()} edges",
        "",
        "## 1. Core Architectural Components (Ranked by Structural Centrality)",
    ]

    # Rank active nodes by score
    active_scores = {
        n: importance_scores.get(n, 0.0)
        for n in graph.nodes
        if graph.nodes[n].get("type") == "file"
    }
    sorted_nodes = sorted(active_scores.items(), key=lambda x: (-x[1], x[0]))[:top_k]

    if not sorted_nodes:
        lines.append("- (No active file components registered)")
    else:
        for node, score in sorted_nodes:
            attrs = graph.nodes[node]
            classes = attrs.get("classes", [])
            inbound = sorted(list(graph.predecessors(node)))
            outbound = sorted(list(graph.successors(node)))

            lines.append(f"- File: `{node}` (Importance Score: {score:.4f})")
            if classes:
                cls_descs = []
                for c in classes:
                    name = c.get("name", "")
                    bases = c.get("inherits_from", [])
                    base_str = f"({', '.join(bases)})" if bases else ""
                    methods = c.get("methods", [])
                    cls_descs.append(f"`{name}{base_str}` -> methods: {methods}")
                lines.append(f"  - Classes: {'; '.join(cls_descs)}")
            if inbound:
                lines.append(f"  - Inbound Dependents (Imported By): {inbound[:5]}")
            if outbound:
                lines.append(f"  - Outbound Dependencies (Imports): {outbound[:5]}")

    lines.append("")
    lines.append("## 2. Session Structural Mutations")
    if not modified_nodes:
        lines.append("- (No file modifications recorded in this session)")
    else:
        for mod_node in sorted(list(modified_nodes)):
            if mod_node in graph.nodes:
                attrs = graph.nodes[mod_node]
                classes = attrs.get("classes", [])
                imports = attrs.get("imports", [])
                lines.append(f"- `MODIFIED` `{mod_node}`")
                if classes:
                    cls_descs = [
                        f"`{c.get('name')}` -> methods: {c.get('methods', [])}"
                        for c in classes
                    ]
                    lines.append(f"  - Classes: {'; '.join(cls_descs)}")
                if imports:
                    lines.append(f"  - Imports: {imports}")
            else:
                lines.append(f"- `REMOVED/UNTRACKED` `{mod_node}`")

    lines.append("")
    lines.append("## 3. Pruned Transient Artifacts")
    if not pruned_nodes:
        lines.append("- (No transient artifacts pruned)")
    else:
        for p_node in sorted(pruned_nodes):
            reason = pruning_reasons.get(p_node, "Dead-end branch")
            lines.append(f"- `{p_node}` (Reason: {reason})")

    lines.append("")
    lines.append("## 4. Top-Tier Dependency Adjacencies")
    edges_to_show = []
    for u, v, data in graph.edges(data=True):
        edge_type = data.get("type", "IMPORTS")
        # Prioritize edges involving top nodes
        if u in dict(sorted_nodes) or v in dict(sorted_nodes):
            edges_to_show.append((u, v, edge_type))

    edges_to_show = sorted(edges_to_show, key=lambda x: (x[0], x[1]))[:25]
    if not edges_to_show:
        lines.append("- (No inter-module dependency edges)")
    else:
        for u, v, etype in edges_to_show:
            lines.append(f"- `{u}` -> `{v}` [{etype}]")

    content = "\n".join(lines) + "\n"

    # Write to target path if specified
    if output_path:
        out_dir = os.path.dirname(os.path.abspath(output_path))
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(content)

    return content


# ==========================================================
# 5. GRAPH SERIALIZATION & DESERIALIZATION
# ==========================================================

def serialize_graph_state(
    graph: nx.DiGraph,
    output_path: str,
    session_id: str,
    compressed: bool = False,
) -> str:
    """
    Serializes the NetworkX graph state to standardized JSON node-link format.
    Supports optional gzip compression (.gz).
    """
    try:
        data = nx.node_link_data(graph, edges="links")
    except TypeError:
        data = nx.node_link_data(graph)

    data["graph"] = {
        "session_id": session_id,
        "timestamp": time.time(),
        "schema_version": "2.0.0",
        "node_count": graph.number_of_nodes(),
        "edge_count": graph.number_of_edges(),
    }

    json_bytes = json.dumps(data, indent=2, ensure_ascii=False).encode("utf-8")
    out_dir = os.path.dirname(os.path.abspath(output_path))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    target_path = output_path
    if compressed or output_path.endswith(".gz"):
        if not target_path.endswith(".gz"):
            target_path += ".gz"
        with gzip.open(target_path, "wb") as f:
            f.write(json_bytes)
    else:
        with open(target_path, "wb") as f:
            f.write(json_bytes)

    return os.path.abspath(target_path)


def deserialize_graph_state(input_path: str) -> nx.DiGraph:
    """
    Reconstructs an in-memory NetworkX DiGraph from a serialized JSON or .gz file.
    """
    abs_path = os.path.abspath(input_path)
    if not os.path.exists(abs_path):
        raise FileNotFoundError(f"Serialized graph file not found: {abs_path}")

    if abs_path.endswith(".gz"):
        with gzip.open(abs_path, "rt", encoding="utf-8") as f:
            data = json.load(f)
    else:
        with open(abs_path, "r", encoding="utf-8") as f:
            data = json.load(f)

    # Rebuild graph via node_link_graph
    edges_key = "links" if "links" in data else "edges"
    try:
        g = nx.node_link_graph(data, directed=True, multigraph=False, edges=edges_key)
    except TypeError:
        g = nx.node_link_graph(data, directed=True, multigraph=False)
    return g


# ==========================================================
# 6. ORCHESTRATOR ENTRY POINT
# ==========================================================

def run_synthesis(
    graph_db: Any,
    session_id: str,
    config: Optional[SynthesisConfig] = None,
    modified_nodes: Optional[Set[str]] = None,
) -> SynthesisResult:
    """
    Main execution orchestrator for Layer 3 session synthesis.

    Pipeline:
      1. Calculate Personalized PageRank + Convolutional Diffusion.
      2. Identify and prune dead-end / transient nodes on isolated graph copy.
      3. Generate deterministic context.md.
      4. Serialize pruned graph to disk.
      5. Drop the pruned nodes from the live Layer 1 graph (session is over).
      6. Return structured SynthesisResult.
    """
    t0 = time.perf_counter()
    cfg = config or SynthesisConfig()
    live_graph = graph_db.graph

    nodes_before = live_graph.number_of_nodes()

    # 1. Compute Structural Centrality
    scores = compute_structural_importance(
        graph=live_graph,
        modified_nodes=modified_nodes,
        alpha=cfg.pagerank_alpha,
        gamma=cfg.diffusion_gamma,
        personalization_weight=cfg.personalization_weight,
    )

    # 2. Identify & Execute Pruning
    prunable_nodes, pruning_reasons = identify_prunable_nodes(
        graph=live_graph,
        modified_nodes=modified_nodes,
        whitelist_entrypoints=cfg.whitelist_entrypoints,
    )

    pruned_graph, actually_pruned = prune_graph(live_graph, prunable_nodes)

    # 3. Generate context.md
    context_path = os.path.abspath(cfg.context_output_path)
    generate_context_markdown(
        graph=pruned_graph,
        importance_scores=scores,
        pruned_nodes=actually_pruned,
        pruning_reasons=pruning_reasons,
        session_id=session_id,
        output_path=context_path,
        top_k=cfg.top_k_components,
        modified_nodes=modified_nodes,
    )

    # 4. Serialize Pruned Graph
    graph_path = os.path.abspath(cfg.graph_output_path)
    serialized_path = serialize_graph_state(
        graph=pruned_graph,
        output_path=graph_path,
        session_id=session_id,
        compressed=cfg.compressed_graph,
    )

    # 5. Apply the same pruning to the live Layer 1 graph. Pruning used to be
    #    report-only, which meant the daemon kept the same dead nodes forever
    #    and re-pruned them on every close. The pruned *copy* above is still
    #    what gets written to disk.
    if cfg.apply_pruning and actually_pruned:
        if hasattr(graph_db, "remove_nodes"):
            graph_db.remove_nodes(actually_pruned)
        else:
            for node in actually_pruned:
                if node in live_graph.nodes:
                    live_graph.remove_node(node)
        if hasattr(graph_db, "clear_session_modifications"):
            graph_db.clear_session_modifications()

    duration_ms = int((time.perf_counter() - t0) * 1000)

    # Extract top node summary
    top_ranked = []
    sorted_scores = sorted(scores.items(), key=lambda x: -x[1])[:cfg.top_k_components]
    for n, s in sorted_scores:
        if n in pruned_graph.nodes:
            top_ranked.append({
                "node": n,
                "importance_score": s,
                "type": pruned_graph.nodes[n].get("type", "file"),
            })

    return SynthesisResult(
        session_id=session_id,
        total_nodes_before=nodes_before,
        total_nodes_after=pruned_graph.number_of_nodes(),
        pruned_nodes=actually_pruned,
        pruning_reasons=pruning_reasons,
        top_nodes=top_ranked,
        context_file_path=context_path,
        graph_file_path=serialized_path,
        duration_ms=duration_ms,
    )
