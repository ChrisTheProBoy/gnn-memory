#!/usr/bin/env python3
"""
Layer 1: Live Structural Watcher (Zero VRAM CPU-bound)

This module implements the file system watcher that monitors source code directories
for changes, parses AST to extract structural information (classes, functions, imports),
and sends updates to the Reactive GNN Memory API server.

It uses:
- watchdog: for filesystem event detection
- Python's built-in ast module: for deterministic code parsing (no LLM calls)
- FastAPI server: for real-time graph updates via POST /api/v1/graph/update
"""

import os
import sys
import time
import ast
import json
import threading
from typing import List, Dict, Any, Set, Optional
from pathlib import Path

# watchdog imports
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

# FastAPI client for sending graph updates
try:
    import urllib.request
    import urllib.error
except ImportError:
    pass


class ClassInfo:
    """Metadata about a parsed class."""

    def __init__(self, name: str, methods: List[str] = None, inherits_from: List[str] = None):
        self.name = name
        self.methods = methods if methods is not None else []
        self.inherits_from = inherits_from if inherits_from is not None else []


class DependencyPayload:
    """Payload sent to the API server with extracted dependencies.

    ``imports`` keeps the historical top-level module names; ``modules`` keeps
    the full dotted paths as written (``src.models`` rather than ``src``) so
    the server can resolve them to real files instead of dangling strings.
    """

    def __init__(self, imports: List[str] = None, classes: List[ClassInfo] = None,
                 modules: List[str] = None):
        self.imports = imports if imports is not None else []
        self.classes = classes if classes is not None else []
        self.modules = modules if modules is not None else []


class CodeChangeRequest:
    """Request payload for the /api/v1/graph/update endpoint."""

    def __init__(self, filepath: str, language: str = "python", dependencies: DependencyPayload = None):
        self.filepath = filepath
        self.language = language
        self.dependencies = dependencies if dependencies is not None else DependencyPayload()


class ASTStructuralParser(ast.NodeVisitor):
    """
    AST-based code parser that extracts structural information:
    - Classes (with methods and inheritance)
    - Import statements
    - Function definitions
    """

    def __init__(self, filepath: str):
        self.filepath = filepath
        self.imports: List[str] = []
        self.modules: List[str] = []
        self.classes: List[ClassInfo] = []
        self.functions: List[Dict[str, Any]] = []

    def parse(self, source_code: str) -> DependencyPayload:
        """Parse source code and extract all structural elements."""
        try:
            tree = ast.parse(source_code, filename=self.filepath)
        except SyntaxError as e:
            print(f"[AST Parser] Syntax error in {self.filepath}: {e}")
            return DependencyPayload()

        self.visit(tree)
        return DependencyPayload(
            imports=self.imports,
            classes=self.classes,
            modules=self.modules
        )

    def visit_Import(self, node: ast.Import):
        """Extract `import foo` statements."""
        for alias in node.names:
            import_name = alias.name
            # Track top-level module name
            top_level = import_name.split('.')[0] if '.' in import_name else import_name
            self.imports.append(top_level)
            if import_name not in self.modules:
                self.modules.append(import_name)
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom):
        """Extract `from foo import bar` statements."""
        if node.module:
            module_name = node.module
            top_level = module_name.split('.')[0]
            self.imports.append(top_level)
            if module_name not in self.modules:
                self.modules.append(module_name)
        self.generic_visit(node)

    def visit_ClassDef(self, node: ast.ClassDef):
        """Extract class definitions with methods and inheritance."""
        methods = []
        for item in node.body:
            if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
                method_name = item.name
                methods.append(method_name)

        inherits_from = []
        for base in node.bases:
            if isinstance(base, ast.Name):
                inherits_from.append(base.id)
            elif isinstance(base, ast.Attribute):
                inherits_from.append(base.attr)

        class_info = ClassInfo(
            name=node.name,
            methods=methods,
            inherits_from=inherits_from
        )
        self.classes.append(class_info)

        # Continue visiting child nodes
        self.generic_visit(node)

    def visit_FunctionDef(self, node: ast.FunctionDef):
        """Extract function definitions."""
        # Track top-level and nested functions
        self.functions.append({
            "name": node.name,
            "lineno": node.lineno,
            "args": [arg.arg for arg in node.args.args],
        })
        self.generic_visit(node)

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef):
        """Extract async function definitions."""
        self.functions.append({
            "name": node.name,
            "lineno": node.lineno,
            "args": [arg.arg for arg in node.args.args],
        })
        self.generic_visit(node)


def parse_file_ast(filepath: str) -> Optional[DependencyPayload]:
    """
    Read a file and parse its AST to extract structural dependencies.

    Returns DependencyPayload with imports and classes, or None if file can't be read.
    """
    try:
        with open(filepath, 'r', encoding='utf-8') as f:
            source_code = f.read()
    except (UnicodeDecodeError, PermissionError, OSError) as e:
        print(f"[AST Parser] Could not read {filepath}: {e}")
        return None

    parser = ASTStructuralParser(filepath)
    payload = parser.parse(source_code)

    return payload


def build_graph_update_request(filepath: str, payload: DependencyPayload) -> CodeChangeRequest:
    """Build a CodeChangeRequest ready for POST to the API server."""
    return CodeChangeRequest(
        filepath=os.path.abspath(filepath),
        language="python",
        dependencies=payload
    )


def send_graph_update(request: CodeChangeRequest, api_url: str = "http://127.0.0.1:8000/api/v1/graph/update") -> bool:
    """
    Send a graph update payload to the FastAPI server.

    Returns True if the update was successful, False otherwise.
    """
    import http.client
    import urllib.parse

    # Build the JSON payload
    payload_dict = {
        "filepath": request.filepath,
        "language": request.language,
        "dependencies": {
            "imports": request.dependencies.imports,
            "modules": getattr(request.dependencies, "modules", []),
            "classes": [
                {
                    "name": cls.name,
                    "methods": cls.methods,
                    "inherits_from": cls.inherits_from
                }
                for cls in request.dependencies.classes
            ]
        }
    }

    try:
        json_data = json.dumps(payload_dict).encode('utf-8')
        req = urllib.request.Request(
            api_url,
            data=json_data,
            headers={'Content-Type': 'application/json'},
            method='POST'
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            result = response.read().decode('utf-8')
            print(f"[Watcher] Graph update sent for {os.path.basename(request.filepath)}: {result}")
            return True
    except urllib.error.HTTPError as e:
        print(f"[Watcher] HTTP error sending graph update for {request.filepath}: {e.code} - {e.read().decode('utf-8')}")
        return False
    except Exception as e:
        print(f"[Watcher] Error sending graph update for {request.filepath}: {e}")
        return False


def _graph_node_url(api_url: str) -> str:
    """Derive the DELETE endpoint from the graph-update endpoint URL."""
    base = api_url.rstrip("/")
    if base.endswith("/graph/update"):
        return base[: -len("/update")] + "/node"
    return base + "/node"


def send_graph_delete(filepath: str, api_url: str = "http://127.0.0.1:8000/api/v1/graph/update") -> bool:
    """Tell the server a file is gone so its node and edges are dropped."""
    import urllib.parse

    query = urllib.parse.urlencode({"filepath": os.path.abspath(filepath)})
    url = f"{_graph_node_url(api_url)}?{query}"
    try:
        req = urllib.request.Request(
            url,
            headers={'Content-Type': 'application/json'},
            method='DELETE'
        )
        with urllib.request.urlopen(req, timeout=10) as response:
            result = response.read().decode('utf-8')
            print(f"[Watcher] Deleted node for {os.path.basename(filepath)}: {result}")
            return True
    except urllib.error.HTTPError as e:
        print(f"[Watcher] HTTP error deleting {filepath}: {e.code} - {e.read().decode('utf-8')}")
        return False
    except Exception as e:
        print(f"[Watcher] Error deleting {filepath}: {e}")
        return False


class StructuralWatcherHandler(FileSystemEventHandler):
    """
    watchdog event handler that triggers AST parsing on file changes.
    """

    def __init__(self, watch_dir: str, api_url: str = "http://127.0.0.1:8000/api/v1/graph/update"):
        super().__init__()
        self.watch_dir = os.path.abspath(watch_dir)
        self.api_url = api_url
        self.debounce_delay = 0.5  # seconds to debounce rapid saves
        self._pending: Dict[str, threading.Timer] = {}
        self._lock = threading.Lock()

    def _is_watched_python_file(self, filepath: str) -> bool:
        abs_path = os.path.abspath(filepath)
        return abs_path.startswith(self.watch_dir) and abs_path.endswith('.py')

    def _debounced_update(self, filepath: str):
        """Schedule an AST update, cancelling any earlier one for the same path."""
        abs_path = os.path.abspath(filepath)
        if not self._is_watched_python_file(abs_path):
            return

        with self._lock:
            previous = self._pending.pop(abs_path, None)
            if previous is not None:
                previous.cancel()
            timer = threading.Timer(self.debounce_delay, self._flush_update, args=(abs_path,))
            timer.daemon = True
            self._pending[abs_path] = timer
            timer.start()

    def _flush_update(self, abs_path: str):
        """Parse and forward one file update (runs on the debounce timer)."""
        with self._lock:
            self._pending.pop(abs_path, None)

        if not self._is_watched_python_file(abs_path):
            return

        # Parse the AST
        payload = parse_file_ast(abs_path)
        if payload is None:
            return

        # Build and send the request
        request = build_graph_update_request(abs_path, payload)
        success = send_graph_update(request, self.api_url)

        if success:
            print(f"[Watcher] Updated graph for {os.path.basename(abs_path)}")

    def flush_pending(self):
        """Cancel queued updates so no timer fires after shutdown."""
        with self._lock:
            timers = list(self._pending.values())
            self._pending.clear()
        for timer in timers:
            timer.cancel()

    def on_modified(self, event):
        """Called when a file is modified."""
        if event.is_directory:
            return
        self._debounced_update(event.src_path)

    def on_created(self, event):
        """Called when a file is created."""
        if event.is_directory:
            return
        self._debounced_update(event.src_path)

    def on_deleted(self, event):
        """Remove the node so the graph stops propagating through dead files."""
        if event.is_directory:
            return
        if self._is_watched_python_file(event.src_path):
            send_graph_delete(event.src_path, self.api_url)

    def on_moved(self, event):
        """A rename is a delete of the old path plus an update of the new one."""
        if event.is_directory:
            return
        src_path = getattr(event, "src_path", "")
        dest_path = getattr(event, "dest_path", "")
        if src_path and self._is_watched_python_file(src_path):
            send_graph_delete(src_path, self.api_url)
        if dest_path and self._is_watched_python_file(dest_path):
            self._debounced_update(dest_path)


class StructuralWatcher:
    """
    Main watcher class that sets up the watchdog observer and runs the background monitoring loop.
    """

    def __init__(self, watch_dir: str, api_url: str = "http://127.0.0.1:8000/api/v1/graph/update",
                 poll_interval: float = 1.0):
        self.watch_dir = os.path.abspath(watch_dir)
        self.api_url = api_url
        self.poll_interval = poll_interval
        self.observer = Observer()
        self.event_handler = StructuralWatcherHandler(watch_dir, api_url)
        self.running = False

    def start(self):
        """Start watching the directory for file changes."""
        if not os.path.isdir(self.watch_dir):
            print(f"[Watcher] Directory does not exist: {self.watch_dir}")
            return False

        self.observer.schedule(self.event_handler, self.watch_dir, recursive=True)
        self.observer.start()
        self.running = True

        print(f"[Watcher] Started watching directory: {self.watch_dir}")
        print(f"[Watcher] Sending updates to API: {self.api_url}")
        print(f"[Watcher] Monitoring Python files (*.py) recursively")

        return True

    def stop(self):
        """Stop the watcher."""
        self.running = False
        self.event_handler.flush_pending()
        self.observer.stop()
        self.observer.join()
        print("[Watcher] Stopped")


def run_watcher_continuous(watch_dir: str, api_url: str = "http://127.0.0.1:8000/api/v1/graph/update",
                           interval: float = 1.0):
    """
    Run the watcher in continuous mode.
    This is a convenience function that sets up and runs the watcher loop.
    """
    watcher = StructuralWatcher(watch_dir, api_url, interval)

    if not watcher.start():
        return

    try:
        while watcher.running:
            time.sleep(interval)
    except KeyboardInterrupt:
        print("\n[Watcher] KeyboardInterrupt received, shutting down...")
    finally:
        watcher.stop()


if __name__ == "__main__":
    # Simple test mode - watch a directory and print updates
    import argparse

    parser = argparse.ArgumentParser(description="Layer 1 Live Structural Watcher")
    parser.add_argument("directory", nargs="?", default=".", help="Directory to watch (default: current)")
    parser.add_argument("--api-url", default="http://127.0.0.1:8000/api/v1/graph/update",
                        help="API endpoint URL")
    parser.add_argument("--test-file", help="Test parsing a specific file instead of watching")

    args = parser.parse_args()

    if args.test_file:
        # Test mode: parse a specific file
        filepath = os.path.abspath(args.test_file)
        if os.path.exists(filepath):
            print(f"[TEST] Parsing file: {filepath}")
            payload = parse_file_ast(filepath)
            if payload:
                print(f"  Imports: {payload.imports}")
                for cls in payload.classes:
                    print(f"  Class: {cls.name}")
                    print(f"    Methods: {cls.methods}")
                    print(f"    Inherits from: {cls.inherits_from}")
            else:
                print("  Failed to parse file")
        else:
            print(f"[TEST] File not found: {filepath}")
    else:
        # Watch mode
        print(f"Starting Live Structural Watcher on: {args.directory}")
        print(f"API endpoint: {args.api_url}")
        print("Press Ctrl+C to stop...\n")
        run_watcher_continuous(args.directory, args.api_url)