import json
import os
import time
from typing import Any, Dict, List, Optional, Set

import networkx as nx

from schemas import DependencyPayload


# Directories/files whose presence marks the root of the project a source file
# belongs to. Import resolution is bounded by this root so a local module name
# (e.g. ``utils``) can never accidentally resolve to something in $HOME or /usr.
_PROJECT_MARKERS = (
    ".git",
    ".gnn",
    ".gnn_graph.json",
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "requirements.txt",
)

# Hard caps so Layer 1 stays well inside its "<50ms per save" budget.
_MAX_IMPORTS_PER_FILE = 100
_MAX_ROOT_SEARCH_DEPTH = 12


def _find_project_root(start_dir: str) -> Optional[str]:
    """Walk up from ``start_dir`` to the nearest directory holding a project marker."""
    current = os.path.abspath(start_dir)
    for _ in range(_MAX_ROOT_SEARCH_DEPTH):
        if any(os.path.exists(os.path.join(current, marker)) for marker in _PROJECT_MARKERS):
            return current
        parent = os.path.dirname(current)
        if parent == current:
            return None
        current = parent
    return None


class GraphDatabase:
    """
    In-memory graph database using NetworkX as specified in the architecture.
    Stores codebase structure as a directed graph with nodes (files, classes, functions)
    and edges (imports, definitions, calls).

    When `persist_path` is set, the graph is saved to disk after each update
    and reloaded on construction if the file already exists. This makes
    "always-on capture" survive server restarts.
    """
    def __init__(self, persist_path: Optional[str] = None):
        # NetworkX directed graph
        self.graph = nx.DiGraph()
        # Track last modified timestamps
        self.last_modified: Dict[str, float] = {}
        # Track nodes modified during active session
        self.session_modified_nodes: Set[str] = set()
        # Optional disk-backed persistence
        self.persist_path = persist_path
        if persist_path and os.path.exists(persist_path):
            self.load_graph(persist_path)

    # ----------------------------------------------------------
    # Import resolution
    # ----------------------------------------------------------

    def _search_roots(self, filepath: str) -> List[str]:
        """Directories to try when resolving a module imported by ``filepath``.

        Always includes the importer's own directory (sibling modules); when a
        project root is discovered, every directory up to it is added so
        ``from src.models import X`` resolves from nested packages too.
        """
        importer_dir = os.path.dirname(os.path.abspath(filepath))
        project_root = _find_project_root(importer_dir)
        roots: List[str] = []
        current = importer_dir
        while True:
            roots.append(current)
            if project_root is None:
                break
            if os.path.normcase(current) == os.path.normcase(project_root):
                break
            parent = os.path.dirname(current)
            if parent == current:
                break
            current = parent
        return roots

    def resolve_import(self, filepath: str, module: str) -> Optional[str]:
        """Resolve a dotted module name to the absolute path of a real file.

        Returns None when no matching ``<module>.py`` / ``<module>/__init__.py``
        exists inside the importer's project. That keeps unresolved imports as
        explicit dangling references instead of inventing nodes for stdlib or
        third-party packages.
        """
        module = (module or "").strip()
        if not module or module.startswith("."):
            return None

        parts = module.replace("\\", ".").replace("/", ".").split(".")
        if not all(part.isidentifier() for part in parts):
            return None

        relative = os.path.join(*parts)
        importer_abs = os.path.abspath(filepath)
        for root in self._search_roots(filepath):
            for candidate in (
                os.path.join(root, relative + ".py"),
                os.path.join(root, relative, "__init__.py"),
            ):
                candidate = os.path.abspath(candidate)
                # Never resolve a file to itself.
                if candidate != importer_abs and os.path.isfile(candidate):
                    return candidate
        return None

    def _ensure_file_node(self, path: str) -> str:
        """Register a resolved import target as a real file node if it's new.

        The node is marked ``unparsed`` until the watcher sends its AST, so
        downstream consumers know it has no class/import metadata yet.
        """
        path = os.path.abspath(path)
        if path in self.graph.nodes:
            return path
        now = time.time()
        self.graph.add_node(
            path,
            type="file",
            path=path,
            last_modified=now,
            imports=[],
            classes=[],
            unparsed=True,
        )
        self.last_modified[path] = now
        return path

    # ----------------------------------------------------------
    # Layer 1 updates
    # ----------------------------------------------------------

    def update_node(self, filepath: str, data: DependencyPayload):
        """
        Update or add a file node with its structural metadata.
        This is called by Layer 1 watcher on file save.

        Import edges are resolved against real files on disk: an intra-project
        import points at the imported file's absolute path, so Layer 2 can
        propagate over connected file nodes instead of dangling module strings.
        """
        abs_path = os.path.abspath(filepath)
        self.session_modified_nodes.add(abs_path)

        # Prepare node attributes
        node_data = {
            "type": "file",
            "path": abs_path,
            "last_modified": time.time(),
            "imports": data.imports,
            "modules": list(getattr(data, "modules", [])),
            "classes": [
                {
                    "name": cls.name,
                    "methods": cls.methods,
                    "inherits_from": cls.inherits_from
                }
                for cls in data.classes
            ],
            "unparsed": False,
        }

        # Add/update the node in the graph
        self.graph.add_node(abs_path, **node_data)
        self.last_modified[abs_path] = time.time()

        # Drop stale outgoing IMPORTS edges: a file that removed an import must
        # not keep a ghost dependency forever. Incoming edges are left alone.
        for _, target, edge_data in list(self.graph.out_edges(abs_path, data=True)):
            if edge_data.get("type", "IMPORTS") == "IMPORTS":
                self.graph.remove_edge(abs_path, target)

        # Rebuild edges from the current AST payload. Full dotted module paths
        # resolve to real files; a payload that only carries top-level imports
        # (older clients / direct library use) still resolves what it can.
        targets = list(getattr(data, "modules", [])) or list(data.imports)
        for imp in targets[:_MAX_IMPORTS_PER_FILE]:
            resolved = self.resolve_import(abs_path, imp)
            if resolved is not None:
                self._ensure_file_node(resolved)
                self.graph.add_edge(abs_path, resolved, type="IMPORTS", import_name=imp)
                continue

            # Unresolved dotted module: keep the module name as a lightweight
            # import_statement node so L2 can still see WHICH import is broken.
            if "." in imp or "/" in imp or "\\" in imp:
                if imp not in self.graph.nodes:
                    self.graph.add_node(imp, type="import_statement", name=imp)
                self.graph.add_edge(abs_path, imp, type="IMPORTS", import_name=imp)

        # Garbage-collect dangling module-name nodes that no longer have an
        # importer (e.g. the import was removed from the only file using it).
        for node in list(self.graph.nodes):
            if (
                self.graph.nodes[node].get("type") == "import_statement"
                and self.graph.in_degree(node) == 0
            ):
                self.graph.remove_node(node)

        # Persist after every update if a path was configured
        if self.persist_path:
            self.save_graph(self.persist_path)

        print(f"[GRAPH] Updated physical node: {abs_path} with {len(data.imports)} imports, {len(data.classes)} classes")

    def remove_node(self, filepath: str) -> bool:
        """Remove a file node (and its edges) after a delete/rename event.

        Returns True when a node was actually removed. Bookkeeping entries are
        cleared so the graph, timestamps and session set stay consistent.
        """
        key = filepath if filepath in self.graph.nodes else os.path.abspath(filepath)
        if key not in self.graph.nodes:
            return False

        self.graph.remove_node(key)
        self.last_modified.pop(key, None)
        self.session_modified_nodes.discard(key)

        if self.persist_path:
            self.save_graph(self.persist_path)

        print(f"[GRAPH] Removed node: {key}")
        return True

    def remove_nodes(self, nodes: List[str]) -> List[str]:
        """Bulk-remove nodes, persisting the graph only once at the end."""
        removed = []
        for node in nodes:
            key = node if node in self.graph.nodes else os.path.abspath(node)
            if key not in self.graph.nodes:
                continue
            self.graph.remove_node(key)
            self.last_modified.pop(key, None)
            self.session_modified_nodes.discard(key)
            removed.append(key)

        if removed and self.persist_path:
            self.save_graph(self.persist_path)
        return removed

    def get_neighbors(self, filepath: str) -> List[str]:
        """Get neighbor nodes (imports/dependents) of a given file node."""
        abs_path = os.path.abspath(filepath) if "/" in filepath or "\\" in filepath else filepath
        neighbors = list(self.graph.successors(abs_path))
        return [n for n in neighbors if n in self.graph.nodes]

    def get_predecessors(self, filepath: str) -> List[str]:
        """Get predecessor nodes (files that import this file)."""
        abs_path = os.path.abspath(filepath) if "/" in filepath or "\\" in filepath else filepath
        predecessors = list(self.graph.predecessors(abs_path))
        return [n for n in predecessors if n in self.graph.nodes]

    def get_node_data(self, filepath: str) -> Optional[Dict[str, Any]]:
        """Get stored metadata for a node."""
        abs_path = os.path.abspath(filepath) if "/" in filepath or "\\" in filepath else filepath
        if abs_path in self.graph.nodes:
            return self.graph.nodes[abs_path]
        return None

    def get_all_nodes(self) -> List[str]:
        """Get all registered file node paths."""
        return [n for n in self.graph.nodes if self.graph.nodes[n].get("type") == "file"]

    def run_pagerank(self, alpha: float = 0.85) -> Dict[str, float]:
        """Run PageRank on the full graph to identify core structural changes."""
        try:
            pr = nx.pagerank(self.graph, alpha=alpha)
            return pr
        except Exception as e:
            print(f"[GRAPH] PageRank error: {e}")
            return {}

    def prune_isolated_nodes(self) -> List[str]:
        """Remove nodes with no connections (dead ends, scratchpads)."""
        to_remove = []
        for node in list(self.graph.nodes):
            if self.graph.in_degree(node) == 0 and self.graph.out_degree(node) == 0:
                if self.graph.nodes[node].get("type") == "file":
                    to_remove.append(node)

        for node in to_remove:
            self.graph.remove_node(node)
            if node in self.last_modified:
                del self.last_modified[node]

        return to_remove

    def clear_session_modifications(self):
        """Reset the set of session-modified nodes."""
        self.session_modified_nodes.clear()

    def save_graph(self, path: Optional[str] = None) -> bool:
        """
        Serialize the current graph to JSON.

        Format: {"nodes": [...attrs], "edges": [[src, dst, type], ...],
                 "session_modified_nodes": [...], "last_modified": {...}}.
        Compact and human-debuggable; no NetworkX pickling.
        """
        path = path or self.persist_path
        if not path:
            return False
        try:
            nodes = [
                {"id": n, **self.graph.nodes[n]}
                for n in self.graph.nodes
            ]
            edges = [
                [u, v, self.graph.edges[u, v].get("type", "")]
                for u, v in self.graph.edges
            ]
            payload = {
                "version": 1,
                "nodes": nodes,
                "edges": edges,
                "session_modified_nodes": sorted(self.session_modified_nodes),
                "last_modified": self.last_modified,
            }
            os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
            with open(path, "w", encoding="utf-8") as f:
                json.dump(payload, f, indent=2)
            return True
        except Exception as e:
            print(f"[GRAPH] Failed to save graph to {path}: {e}")
            return False

    def load_graph(self, path: Optional[str] = None) -> bool:
        """
        Reload a previously-saved graph, replacing the in-memory state.
        Returns True on success, False if the file is missing or malformed.
        """
        path = path or self.persist_path
        if not path or not os.path.exists(path):
            return False
        try:
            with open(path, "r", encoding="utf-8") as f:
                payload = json.load(f)
            self.graph = nx.DiGraph()
            for n in payload.get("nodes", []):
                nid = n.pop("id")
                self.graph.add_node(nid, **n)
            for u, v, etype in payload.get("edges", []):
                self.graph.add_edge(u, v, type=etype or "IMPORTS")
            self.session_modified_nodes = set(payload.get("session_modified_nodes", []))
            self.last_modified = {k: float(v) for k, v in payload.get("last_modified", {}).items()}
            return True
        except Exception as e:
            print(f"[GRAPH] Failed to load graph from {path}: {e}")
            return False
