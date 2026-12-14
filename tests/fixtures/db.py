"""Database layer: the leaf of the ui -> service -> db chain."""


class DatabaseConnection:
    """A minimal database connection used by the service layer."""

    def __init__(self, dsn: str = "sqlite:///:memory:"):
        self.dsn = dsn
        self._open = False

    def connect(self) -> bool:
        """Open the connection. Returns True on success."""
        self._open = True
        return True

    def query(self, sql: str) -> list:
        """Run a query against the database."""
        if not self._open:
            raise RuntimeError("not connected")
        return [{"sql": sql}]

    async def aquery(self, sql: str) -> list:
        """Async variant of query."""
        if not self._open:
            raise RuntimeError("not connected")
        return [{"sql": sql, "async": True}]


def get_connection(dsn: str = "sqlite:///:memory:") -> DatabaseConnection:
    """Factory used by callers that want a fresh connection."""
    return DatabaseConnection(dsn)