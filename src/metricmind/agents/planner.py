"""Turns an understood question (Parsed) into a Plan: an ordered list of tool calls. Deterministic: the
same Parsed always gives the same plan. Every argument dict is valid input for its tool's argument model."""
from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from ..catalog import Catalog, TimeRange
from .models import Plan, ToolCall
from .nlu import Parsed

DRIVER_ORDER = ("channel", "region", "category", "brand", "store_format", "segment", "country")
MAX_DRIVER_DIMS = 3
DEFAULT_HORIZON = 28
MAX_HORIZON = 180


@dataclass
class PlanContext:
    as_of: date
    has_docs: bool = True
    has_forecaster: bool = False


def _filters(p: Parsed) -> list[dict[str, Any]]:
    return [f.model_dump(mode="json") for f in p.filters]


def _time(p: Parsed) -> dict[str, Any] | None:
    if p.time is None or p.time.is_empty():
        return None
    return p.time.model_dump(mode="json", exclude_none=True)


def _baseline(p: Parsed) -> Any:
    b = p.baseline
    if isinstance(b, TimeRange):
        return b.model_dump(mode="json", exclude_none=True)
    return b if b in ("previous_period", "previous_year") else "previous_period"


def _strip_sql(question: str) -> str:
    return re.sub(r"^\s*sql\s*:\s*", "", question, flags=re.I).strip()


def build_plan(p: Parsed, catalog: Catalog, ctx: PlanContext) -> Plan:
    assumptions = list(p.assumptions)
    steps: list[ToolCall] = []

    def step(tool: str, args: dict[str, Any], purpose: str) -> None:
        steps.append(ToolCall(id=f"s{len(steps) + 1}", tool=tool, args=args, purpose=purpose))

    intent = p.intent
    metrics = list(p.metrics)
    if intent in ("metric", "compare", "explain", "describe", "rank", "forecast") and not metrics:
        intent = "docs"                                   # nothing to compute: look in the documents instead

    if intent == "sql":
        step("sql", {"sql": _strip_sql(p.question)}, "run your SQL through the access policy")

    elif intent == "catalog":
        step("list_metrics", {}, "list the metrics you may use")

    elif intent == "describe":
        step("describe_metric", {"metric": metrics[0]}, f"look up the definition of {metrics[0]}")

    elif intent == "docs":
        step("doc_search", {"query": p.question[:500], "k": 6, "max_per_doc": 4}, "search the company documents")

    elif intent == "forecast":
        horizon = p.horizon_days or DEFAULT_HORIZON
        if horizon > MAX_HORIZON:
            assumptions.append(f"the forecast horizon was limited to {MAX_HORIZON} days")
            horizon = MAX_HORIZON
        if p.horizon_days is None:
            assumptions.append(f"no horizon given: forecasting the next {DEFAULT_HORIZON} days")
        if len(metrics) > 1:
            assumptions.append(f"forecasting {metrics[0]} only")
        step("forecast", {"metric": metrics[0], "dimensions": p.dimensions, "filters": _filters(p),
                          "horizon_days": horizon}, f"forecast {metrics[0]}")

    elif intent in ("metric", "rank"):
        args: dict[str, Any] = {"metrics": metrics, "dimensions": p.dimensions, "filters": _filters(p)}
        t = _time(p)
        if t:
            args["time"] = t
        else:
            assumptions.append(f"no period given: used all data through {ctx.as_of}")
        if p.grain:
            args["grain"] = p.grain
        if intent == "rank" and p.dimensions:
            args["order_by"] = [{"field": metrics[0], "desc": p.descending}]
            args["limit"] = p.limit or 5
            if p.limit is None:
                assumptions.append("no number given: showing the top 5")
        elif p.limit:
            args["limit"] = p.limit
        elif p.dimensions and not p.grain:
            args["limit"] = 50
        step("metric_query", args, "query the certified metrics")

    elif intent == "compare":
        t = _time(p)
        if t is None:
            if p.baseline == "previous_year":
                t = {"last": "12m"}
                assumptions.append("no period given: compared the last 12 months with the same 12 months a year earlier")
            else:
                t = {"last": "30d"}
                assumptions.append("no period given: compared the last 30 days with the 30 days before")
        args = {"metrics": metrics, "dimensions": p.dimensions, "filters": _filters(p), "time": t,
                "baseline": _baseline(p)}
        if p.limit:
            args["limit"] = p.limit
        step("metric_compare", args, "compare with the baseline period")

    elif intent == "explain":
        t = _time(p)
        if t is None:
            return Plan(intent="clarify", assumptions=assumptions,
                        message="To explain a change I need to know which period you mean.",
                        suggestions=[f"Why did {metrics[0].replace('_', ' ')} change in 2025-Q3?",
                                     f"Why did {metrics[0].replace('_', ' ')} change last month?"])
        metric = metrics[0]
        if len(metrics) > 1:
            assumptions.append(f"explaining {metric} only")
        base = _baseline(p)
        filters = _filters(p)
        step("metric_compare", {"metrics": [metric], "filters": filters, "time": t, "baseline": base},
             f"how much did {metric} change")
        pinned = {f.dimension for f in p.filters if f.op == "="}
        avail = catalog.available_dimensions([metric])
        candidates: list[str] = []
        for d in [*p.dimensions, *DRIVER_ORDER]:
            if d in avail and d not in pinned and d not in candidates:
                candidates.append(d)
        for d in candidates[:MAX_DRIVER_DIMS]:
            step("metric_compare", {"metrics": [metric], "dimensions": [d], "filters": filters, "time": t,
                                    "baseline": base, "limit": 20}, f"where did the change come from: by {d}")
        if ctx.has_docs:
            step("doc_search", {"query": p.question[:500], "k": 4}, "look for a documented explanation")

    return Plan(intent=intent, steps=steps, assumptions=assumptions)
