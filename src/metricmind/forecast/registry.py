"""A directory of trained models: <base>/<version>/{model.pt, meta.json} and a `current` pointer."""
from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from ..errors import CatalogError

_VERSION = re.compile(r"^[A-Za-z0-9._-]{1,64}$")


class ModelRegistry:
    def __init__(self, base: str | Path) -> None:
        self.base = Path(base)

    def _check(self, version: str) -> str:
        if not _VERSION.match(version):
            raise CatalogError(f"'{version}' is not a valid model version")
        return version

    def path(self, version: str) -> Path:
        return self.base / self._check(version)

    def versions(self) -> list[str]:
        if not self.base.exists():
            return []
        return sorted(p.name for p in self.base.iterdir() if p.is_dir() and (p / "meta.json").exists())

    def current_version(self) -> str | None:
        try:
            v = (self.base / "current").read_text(encoding="utf-8").strip()
        except OSError:
            return None
        return v if _VERSION.match(v) and (self.base / v / "meta.json").exists() else None

    def meta(self, version: str) -> dict[str, Any]:
        return json.loads((self.path(version) / "meta.json").read_text(encoding="utf-8"))

    def promote(self, version: str) -> None:
        if version not in self.versions():
            raise CatalogError(f"there is no model version '{version}'", suggestions=self.versions()[-3:])
        tmp = self.base / "current.tmp"
        tmp.write_text(version, encoding="utf-8")
        os.replace(tmp, self.base / "current")

    def save(self, write_weights: Callable[[Path], None], meta: dict[str, Any], *, version: str | None = None,
             promote: bool = True) -> str:
        v = self._check(version or datetime.now(timezone.utc).strftime("v%Y%m%d%H%M%S"))
        d = self.base / v
        if d.exists():
            raise CatalogError(f"the model version '{v}' already exists")
        d.mkdir(parents=True)
        write_weights(d / "model.pt")
        (d / "meta.json").write_text(json.dumps({**meta, "version": v}, indent=2, default=str), encoding="utf-8")
        if promote:
            self.promote(v)
        return v
