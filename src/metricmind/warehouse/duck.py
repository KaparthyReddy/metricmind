"""DuckDB warehouse adapter.

Defense in depth, on top of the SQL policy engine: the connection is read-only, external file
and network access is disabled, the configuration is locked (SQL cannot turn it back on), memory
is capped, every query runs on its own cursor with a wall-clock timeout and a row cap."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Any

import duckdb

from ..errors import QueryFailed, QueryTimeout


@dataclass
class QueryResult:
    columns: list[str]
    types: list[str]
    rows: list[tuple]
    truncated: bool = False
    elapsed_ms: float = 0.0
    sql: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    def records(self, json_safe: bool = False) -> list[dict[str, Any]]:
        out = [dict(zip(self.columns, r)) for r in self.rows]
        if json_safe:
            for rec in out:
                for k, v in rec.items():
                    if isinstance(v, (date, datetime)):
                        rec[k] = v.isoformat()
        return out

    def scalar(self) -> Any:
        return self.rows[0][0] if self.rows else None

    def to_markdown(self, max_rows: int = 20) -> str:
        head = "| " + " | ".join(self.columns) + " |"
        sep = "|" + "|".join("---" for _ in self.columns) + "|"
        body = ["| " + " | ".join("" if v is None else str(v) for v in r) + " |" for r in self.rows[:max_rows]]
        more = [f"... {len(self.rows) - max_rows} more rows"] if len(self.rows) > max_rows else []
        return "\n".join([head, sep, *body, *more])


class Warehouse:
    def __init__(self, path: str | Path, *, max_rows: int = 1000, timeout_s: float = 20.0,
                 memory_limit: str = "1GB") -> None:
        self.path = Path(path)
        if not self.path.exists():
            raise QueryFailed(f"warehouse not found: {self.path}",
                              suggestions=["run: metricmind data generate"])
        self.max_rows = max_rows
        self.timeout_s = timeout_s
        self._con = duckdb.connect(str(self.path), read_only=True)
        self._con.execute(f"SET memory_limit='{memory_limit}'")
        self._con.execute("SET enable_external_access=false")
        self._con.execute("SET lock_configuration=true")

    def close(self) -> None:
        self._con.close()

    # ------------------------------------------------------------------ queries
    def execute(self, sql: str, params: list[Any] | None = None, *, max_rows: int | None = None,
                timeout_s: float | None = None) -> QueryResult:
        cap = max_rows or self.max_rows
        limit_s = timeout_s if timeout_s is not None else self.timeout_s
        cur = self._con.cursor()
        timer = threading.Timer(limit_s, cur.interrupt) if limit_s else None
        t0 = time.perf_counter()
        try:
            if timer:
                timer.start()
            cur.execute(sql, params or [])
            desc = cur.description or []
            cols = [d[0] for d in desc]
            types = [str(d[1]) for d in desc]
            rows = cur.fetchmany(cap + 1)
        except duckdb.Error as e:
            interrupted = isinstance(e, getattr(duckdb, "InterruptException", ())) or "interrupt" in str(e).lower()
            if interrupted:
                raise QueryTimeout(f"the query was stopped after {limit_s:g}s") from e
            raise QueryFailed(str(e)) from e
        finally:
            if timer:
                timer.cancel()
            cur.close()
        return QueryResult(columns=cols, types=types, rows=[tuple(r) for r in rows[:cap]],
                           truncated=len(rows) > cap, elapsed_ms=(time.perf_counter() - t0) * 1000, sql=sql)

    # ------------------------------------------------------------------ metadata
    def as_of(self) -> date:
        """The last day of data: trailing windows ('last 90 days') end here, not at today's date."""
        v = self.execute("SELECT value FROM meta WHERE key = 'as_of'").scalar()
        return date.fromisoformat(str(v))

    def meta(self) -> dict[str, str]:
        return {k: v for k, v in self.execute("SELECT key, value FROM meta").rows}

    def tables(self) -> dict[str, list[tuple[str, str]]]:
        res = self.execute(
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = 'main' ORDER BY table_name, ordinal_position", max_rows=10000)
        out: dict[str, list[tuple[str, str]]] = {}
        for t, c, ty in res.rows:
            out.setdefault(t, []).append((c, ty))
        return out
