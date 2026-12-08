"""Tamper-evident audit log: append-only JSON lines, each record carrying the hash of the previous
one. Editing, deleting or reordering any record breaks the chain and `verify()` reports where.

One process should write a given file (the API process). Sinks (e.g. DynamoDB, added later) receive
every record after it has been written locally."""
from __future__ import annotations

import hashlib
import json
import os
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..logging import get_logger

log = get_logger("metricmind.audit")
GENESIS = "0" * 64


def _canonical(body: dict[str, Any]) -> str:
    return json.dumps(body, sort_keys=True, separators=(",", ":"), default=str)


def _hash(rec: dict[str, Any]) -> str:
    body = {k: v for k, v in rec.items() if k != "hash"}
    return hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()


class AuditLog:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._sinks: list[Callable[[dict[str, Any]], None]] = []
        self._seq, self._prev = self._load_tail()

    def add_sink(self, fn: Callable[[dict[str, Any]], None]) -> None:
        self._sinks.append(fn)

    def _load_tail(self) -> tuple[int, str]:
        if not self.path.exists() or self.path.stat().st_size == 0:
            return 0, GENESIS
        last = ""
        with open(self.path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    last = line
        rec = json.loads(last)
        return int(rec["seq"]), str(rec["hash"])

    def record(self, **fields: Any) -> dict[str, Any]:
        with self._lock:
            rec: dict[str, Any] = {"seq": self._seq + 1,
                                   "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                                   **fields, "prev_hash": self._prev}
            rec["hash"] = _hash(rec)
            line = _canonical(rec)
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
                f.flush()
                os.fsync(f.fileno())
            self._seq, self._prev = rec["seq"], rec["hash"]
        for sink in self._sinks:
            try:
                sink(rec)
            except Exception:  # noqa: BLE001 - a broken sink must never break the request
                log.exception("audit sink failed")
        return rec

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, "r", encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def tail(self, n: int = 10) -> list[dict[str, Any]]:
        return self.read_all()[-n:]

    def verify(self) -> tuple[bool, int, str | None]:
        """Returns (ok, records checked, description of the first problem)."""
        prev, seq = GENESIS, 0
        if not self.path.exists():
            return True, 0, None
        with open(self.path, "r", encoding="utf-8") as f:
            for lineno, line in enumerate(f, 1):
                if not line.strip():
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    return False, seq, f"line {lineno}: not valid JSON"
                if rec.get("seq") != seq + 1:
                    return False, seq, f"line {lineno}: expected seq {seq + 1}, found {rec.get('seq')} (a record was removed or reordered)"
                if rec.get("prev_hash") != prev:
                    return False, seq, f"line {lineno} (seq {rec.get('seq')}): the chain is broken"
                if rec.get("hash") != _hash(rec):
                    return False, seq, f"line {lineno} (seq {rec.get('seq')}): the record was modified"
                prev, seq = rec["hash"], rec["seq"]
        return True, seq, None
