"""Automatic repair of tool errors that a better argument can fix, within strict limits:

  * a misspelt metric name is corrected only to a CLOSE match (similarity >= 0.8);
  * a breakdown by a dimension the metric cannot support is dropped.

Never repaired: filters (a wrong filter value or a filter on an unavailable dimension means the question
was misunderstood; silently changing it would answer a different question), access denials, policy
violations. Every repair is reported in the answer."""
from __future__ import annotations

import copy
import difflib
from typing import Any

from ..catalog import Catalog
from ..catalog.core import norm
from .models import ToolCall


class HeuristicRepairer:
    def __init__(self, catalog: Catalog, cutoff: float = 0.8) -> None:
        self.catalog = catalog
        self.cutoff = cutoff
        self._labels: dict[str, str] = {}
        for m in catalog.metrics.values():
            for label in [m.name, *m.synonyms]:
                self._labels[norm(label)] = m.name

    def repair(self, call: ToolCall, error: dict[str, Any], ctx: Any = None) -> ToolCall | None:
        code = error.get("code")
        if code == "unknown_metric":
            return self._metrics(call)
        if code == "invalid_query":
            return self._dimensions(call, error)
        return None

    def _closest(self, text: str) -> str | None:
        hit = difflib.get_close_matches(norm(text), list(self._labels), n=1, cutoff=self.cutoff)
        return self._labels[hit[0]] if hit else None

    def _metrics(self, call: ToolCall) -> ToolCall | None:
        args = copy.deepcopy(call.args)
        changes: list[str] = []

        def fix(name: Any) -> str | None:
            if not isinstance(name, str) or self.catalog.find_metric(name):
                return name if isinstance(name, str) else None
            best = self._closest(name)
            if best:
                changes.append(f"'{name}' to '{best}'")
            return best

        if isinstance(args.get("metrics"), list):
            fixed = [fix(n) for n in args["metrics"]]
            if any(n is None for n in fixed):
                return None
            args["metrics"] = fixed
        elif isinstance(args.get("metric"), str):
            one = fix(args["metric"])
            if one is None:
                return None
            args["metric"] = one
        else:
            return None
        if not changes:
            return None
        return ToolCall(id=call.id, tool=call.tool, args=args, purpose="corrected the metric name " + ", ".join(changes))

    def _dimensions(self, call: ToolCall, error: dict[str, Any]) -> ToolCall | None:
        avail = (error.get("detail") or {}).get("available_dimensions")
        if not isinstance(avail, list):
            return None
        args = copy.deepcopy(call.args)
        dims = args.get("dimensions")
        if not isinstance(dims, list) or not dims:
            return None
        for f in args.get("filters") or []:                       # a filter on an unavailable dimension: do not broaden
            name = f.get("dimension") if isinstance(f, dict) else None
            dim = self.catalog.find_dimension(name) if isinstance(name, str) else None
            if dim is None or dim.name not in avail:
                return None
        keep: list[Any] = []
        dropped: list[Any] = []
        for d in dims:
            dim = self.catalog.find_dimension(d) if isinstance(d, str) else None
            (keep if dim is not None and dim.name in avail else dropped).append(d)
        if not dropped:
            return None
        args["dimensions"] = keep
        return ToolCall(id=call.id, tool=call.tool, args=args,
                        purpose=f"dropped the breakdown by {', '.join(str(d) for d in dropped)}: "
                                f"not available for the requested metric(s)")
