"""The tools an agent can call. Each tool validates its arguments (a typed model), goes through the
Guard or DocsGuard (so every access rule and audit record applies), and returns an Observation.
A tool never raises to its caller: failures come back as Observations with ok=False."""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from decimal import Decimal
from typing import Any, Callable, Union

from pydantic import BaseModel, Field, ValidationError
from typing import Literal

from ..catalog import Catalog, Filter, MetricQuery, TimeRange, resolve_time_range
from ..catalog.query import add_months
from ..errors import AccessDenied, InvalidQuery, MetricMindError, ToolError
from ..governance import Guard, GovernedResult, Principal
from ..governance.docs_guard import DocsGuard
from ..logging import get_logger
from .models import Observation, ToolCall
from .ports import ForecastProvider, ForecastSpec

log = get_logger("metricmind.agents.tools")


@dataclass
class ToolContext:
    principal: Principal
    guard: Guard
    catalog: Catalog
    as_of: date
    docs: DocsGuard | None = None
    forecaster: ForecastProvider | None = None
    request_id: str = ""
    question: str | None = None
    doc_min_dense: float = 0.30
    doc_min_bm25: float = 5.0


# ---------------------------------------------------------------------------------------------- argument models
class MetricCompareArgs(BaseModel):
    metrics: list[str] = Field(min_length=1)
    dimensions: list[str] = Field(default_factory=list)
    filters: list[Filter] = Field(default_factory=list)
    time: TimeRange
    baseline: Union[Literal["previous_period", "previous_year"], TimeRange] = "previous_period"
    limit: int | None = Field(default=None, ge=1, le=200)


class DocSearchArgs(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    k: int = Field(default=4, ge=1, le=8)
    max_per_doc: int = Field(default=2, ge=1, le=4)
    tags: list[str] = Field(default_factory=list)
    trusted_only: bool = False


class DescribeArgs(BaseModel):
    metric: str = Field(min_length=1, max_length=100)


class SqlArgs(BaseModel):
    sql: str = Field(min_length=1, max_length=6000)


class ForecastArgs(BaseModel):
    metric: str
    dimensions: list[str] = Field(default_factory=list)
    filters: list[Filter] = Field(default_factory=list)
    horizon_days: int = Field(default=28, ge=1, le=180)


class NoArgs(BaseModel):
    pass


# ---------------------------------------------------------------------------------------------- helpers
def _jv(v: Any) -> Any:
    if isinstance(v, (date, datetime)):
        return v.isoformat()[:10]
    if isinstance(v, Decimal):
        return float(v)
    return v


def _numbers(rows: list[list[Any]]) -> list[float]:
    out: list[float] = []
    for row in rows:
        for v in row:
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                out.append(float(v))
    return out


def _uniq(*lists: list[str]) -> list[str]:
    out: list[str] = []
    for lst in lists:
        for x in lst:
            if x not in out:
                out.append(x)
    return out

def _filter_texts(catalog: Catalog, filters: list[Filter]) -> list[str]:
    """Human-readable filters, shown in every answer so a reader can see which slice a number covers."""
    ops = {"not_in": "not in"}
    out: list[str] = []
    for f in filters:
        try:
            dim = catalog.dimension(f.dimension).name
        except MetricMindError:
            dim = f.dimension
        val = ", ".join(str(x) for x in f.value) if isinstance(f.value, list) else str(f.value)
        out.append(f"{dim} {ops.get(f.op, f.op)} {val}")
    return out

def previous_calendar(period: str) -> str | None:
    """'2025-08' -> '2025-07', '2025-Q1' -> '2024-Q4', '2025' -> '2024'; None for anything else."""
    if len(period) == 4 and period.isdigit():
        return f"{int(period) - 1:04d}"
    if len(period) == 7 and period[4] == "-" and period[5:].isdigit():
        y, m = int(period[:4]), int(period[5:])
        return f"{y:04d}-{m - 1:02d}" if m > 1 else f"{y - 1:04d}-12"
    if len(period) == 7 and period[4:6].upper() == "-Q":
        y, q = int(period[:4]), int(period[6])
        return f"{y:04d}-Q{q - 1}" if q > 1 else f"{y - 1:04d}-Q4"
    return None


def shift_period_year(period: str) -> str | None:
    """The same period one year earlier ('2025-Q3' -> '2024-Q3'); None for anything else."""
    if len(period) >= 4 and period[:4].isdigit():
        return f"{int(period[:4]) - 1:04d}{period[4:]}"
    return None


def _resolve_baseline(a: MetricCompareArgs, cur: tuple[date, date], as_of: date) -> tuple[tuple[date, date], str]:
    b = a.baseline
    if isinstance(b, TimeRange):
        r = resolve_time_range(b, as_of)
        if r is None:
            raise InvalidQuery("the baseline period is empty")
        return r, "the baseline period you gave"
    if b == "previous_year":
        if a.time.period:
            sp = shift_period_year(a.time.period)
            r = resolve_time_range(TimeRange(period=sp), as_of) if sp else None
            if r:
                return r, "the same period one year earlier"
        return (add_months(cur[0], -12), add_months(cur[1], -12)), "the same dates one year earlier"
    if a.time.period:
        pp = previous_calendar(a.time.period)
        r = resolve_time_range(TimeRange(period=pp), as_of) if pp else None
        if r:
            return r, "the previous calendar period"
    length = (cur[1] - cur[0]).days + 1
    end = cur[0] - timedelta(days=1)
    return (end - timedelta(days=length - 1), end), "the preceding period of the same length"


def error_observation(call: ToolCall, err: dict[str, Any]) -> Observation:
    return Observation(id="", step=call.id, tool=call.tool, kind="error", ok=False,
                       summary=f"{call.tool} failed: {err.get('message', 'unknown error')}", error=err)


def _table_obs(tool: str, gr: GovernedResult, cat: Catalog) -> Observation:
    res = gr.result
    units: dict[str, str] = {}
    for c in res.columns:
        if c in cat.metrics:
            units[c] = cat.metrics[c].unit
        elif gr.grain and c == gr.grain:
            units[c] = "date"
        else:
            units[c] = "text"
    rows = [[_jv(v) for v in r] for r in res.rows]
    what = ", ".join(gr.metrics) if gr.metrics else "SQL result"
    by_cols = gr.dimensions + ([gr.grain] if gr.grain else [])
    by = f" by {', '.join(by_cols)}" if by_cols else ""
    when = f" ({gr.time_range[0]}..{gr.time_range[1]})" if gr.time_range else ""
    data = {"columns": list(res.columns), "units": units, "rows": rows, "row_count": len(rows),
            "truncated": res.truncated, "metrics": gr.metrics, "dimensions": gr.dimensions, "grain": gr.grain,
            "time_range": [d.isoformat() for d in gr.time_range] if gr.time_range else None,
            "as_of": gr.as_of, "sql": gr.sql, "tables": gr.tables}
    return Observation(
        id="", step="", tool=tool, kind="table", ok=True, summary=f"{what}{by}{when}: {len(rows)} row(s)",
        data=data, numbers=_numbers(rows) + [float(len(rows))], uncertified=list(gr.uncertified), notes=list(gr.notes),
        rls_tables=list(gr.rls_tables),
        queries=[{"request_id": g.request_id, "kind": g.kind, "sql": g.sql, "tables": g.tables,
                  "row_filters": g.rls_tables, "period": label, "params": [_jv(p) for p in g.params]}
                 for g, label in ((cur, "current"), (base, "baseline"))])


# ---------------------------------------------------------------------------------------------- tool implementations
def run_metric_query(ctx: ToolContext, a: MetricQuery) -> Observation:
    gr = ctx.guard.metric_query(ctx.principal, a, request_id=ctx.request_id or None, question=ctx.question)
    obs = _table_obs("metric_query", gr, ctx.catalog)
    obs.data["filters"] = _filter_texts(ctx.catalog, a.filters)
    return obs


def run_sql(ctx: ToolContext, a: SqlArgs) -> Observation:
    gr = ctx.guard.sql(ctx.principal, a.sql, request_id=ctx.request_id or None, question=ctx.question)
    return _table_obs("sql", gr, ctx.catalog)


def run_metric_compare(ctx: ToolContext, a: MetricCompareArgs) -> Observation:
    cat = ctx.catalog
    cur_rng = resolve_time_range(a.time, ctx.as_of)
    if cur_rng is None:
        raise InvalidQuery("a comparison needs a time period (for example 2025-Q3 or last 90d)",
                           suggestions=["2025-Q3", "last 90d"])
    base_rng, base_label = _resolve_baseline(a, cur_rng, ctx.as_of)

    def run(rng: tuple[date, date]) -> GovernedResult:
        q = MetricQuery(metrics=a.metrics, dimensions=a.dimensions, filters=a.filters,
                        time=TimeRange(start=rng[0], end=rng[1]))
        return ctx.guard.metric_query(ctx.principal, q, request_id=ctx.request_id or None, question=ctx.question)

    cur, base = run(cur_rng), run(base_rng)
    metrics, dims = cur.metrics, cur.dimensions
    nd = len(dims)

    def index(gr: GovernedResult) -> dict[tuple, dict[str, Any]]:
        return {tuple(r[:nd]): {m: r[nd + i] for i, m in enumerate(metrics)} for r in gr.result.rows}

    ci, bi = index(cur), index(base)
    keys = list(ci) + [k for k in bi if k not in ci]
    columns = list(dims)
    units: dict[str, str] = {d: "text" for d in dims}
    roles: dict[str, str] = {d: "dim" for d in dims}
    for m in metrics:
        u = cat.metrics[m].unit
        for suffix, role, unit in (("current", "current", u), ("baseline", "baseline", u), ("delta", "delta", u),
                                   ("pct", "pct", "ratio")):
            col = f"{m}__{suffix}"
            columns.append(col)
            units[col], roles[col] = unit, role

    rows: list[list[Any]] = []
    for key in keys:
        cm, bm = ci.get(key, {}), bi.get(key, {})
        row: list[Any] = [_jv(k) for k in key]
        for m in metrics:
            c, b = cm.get(m), bm.get(m)
            if cat.metrics[m].unit in ("currency", "count", "units"):        # a missing group means zero activity
                c = 0.0 if c is None else c
                b = 0.0 if b is None else b
            delta = None if (c is None or b is None) else c - b
            pct = None if (delta is None or b in (None, 0)) else delta / b
            row += [c, b, delta, pct]
        rows.append(row)
    if dims:
        rows.sort(key=lambda r: -abs(r[nd + 2] or 0.0))
    rows = rows[: a.limit or 20]

    data = {"columns": columns, "units": units, "roles": roles, "rows": rows, "row_count": len(rows),
            "metrics": metrics, "dimensions": dims,
            "filters": _filter_texts(cat, a.filters),
            "current_range": [d.isoformat() for d in cur_rng], "baseline_range": [d.isoformat() for d in base_rng],
            "baseline_label": base_label, "as_of": cur.as_of,
            "truncated": cur.result.truncated or base.result.truncated}
    return Observation(
        id="", step="", tool="metric_compare", kind="compare", ok=True,
        summary=(f"{', '.join(metrics)}: {cur_rng[0]}..{cur_rng[1]} versus {base_rng[0]}..{base_rng[1]} "
                 f"({base_label}), {len(rows)} row(s)"),
        data=data, numbers=_numbers(rows) + [float(len(rows))],
        uncertified=_uniq(cur.uncertified, base.uncertified), notes=_uniq(cur.notes, base.notes),
        rls_tables=_uniq(cur.rls_tables, base.rls_tables),
        queries=[{"request_id": g.request_id, "kind": g.kind, "sql": g.sql, "tables": g.tables,
                  "row_filters": g.rls_tables, "period": label}
                 for g, label in ((cur, "current"), (base, "baseline"))])


def run_doc_search(ctx: ToolContext, a: DocSearchArgs) -> Observation:
    if ctx.docs is None:
        raise ToolError("document search is not available: there is no document index",
                        suggestions=["metricmind docs ingest"])
    hits = ctx.docs.search(ctx.principal, a.query, k=a.k, max_per_doc=a.max_per_doc, tags=a.tags or None,
                           trusted_only=a.trusted_only, request_id=ctx.request_id or None, question=ctx.question)
    rows: list[dict[str, Any]] = []
    for h in hits:
        relevant = (h.bm25_score or 0.0) >= ctx.doc_min_bm25 or (h.dense_score or 0.0) >= ctx.doc_min_dense
        c = h.chunk
        rows.append({"chunk_id": c.id, "doc_id": c.doc_id, "title": c.title, "heading": c.heading,
                     "classification": c.classification, "trust": c.trust, "date": c.date, "text": c.text,
                     "score": round(h.score, 6), "dense": h.dense_score, "bm25": h.bm25_score,
                     "suspicious": h.suspicious, "relevant": relevant})
    n_rel = sum(1 for r in rows if r["relevant"])
    docs = sorted({r["doc_id"] for r in rows if r["relevant"]})
    return Observation(
        id="", step="", tool="doc_search", kind="docs", ok=True,
        summary=f"{n_rel} relevant passage(s) of {len(rows)} retrieved" + (f" from: {', '.join(docs)}" if docs else ""),
        data={"query": a.query, "hits": rows, "relevant": n_rel}, suspicious=any(r["suspicious"] for r in rows))


def _allowed_metric_names(ctx: ToolContext) -> list[str]:
    role = ctx.guard.policies.role(ctx.principal.role)
    if "*" in role.metrics:
        return list(ctx.catalog.metrics)
    return [ctx.catalog.metric(m).name for m in role.metrics]


def run_describe(ctx: ToolContext, a: DescribeArgs) -> Observation:
    m = ctx.catalog.metric(a.metric)
    if m.name not in _allowed_metric_names(ctx):
        raise AccessDenied(f"role '{ctx.principal.role}' may not use the metric '{m.name}'")
    d = ctx.catalog.describe_metric(m.name)
    data = {"name": m.name, "description": m.description, "kind": m.kind, "unit": m.unit, "owner": m.owner,
            "certified": m.certified, "caveats": m.caveats, "synonyms": m.synonyms,
            "formula": m.expression if m.kind == "derived" else None,
            "built_from": d["base_metrics"] if m.kind == "derived" else [], "entities": d["entities"],
            "dimensions": d["dimensions"]}
    return Observation(id="", step="", tool="describe_metric", kind="definition", ok=True,
                       summary=f"definition of {m.name}", data=data,
                       uncertified=[] if m.certified else [m.name], notes=[m.caveats] if m.caveats else [])


def run_list_metrics(ctx: ToolContext, a: NoArgs) -> Observation:
    items = [{"name": n, "unit": ctx.catalog.metrics[n].unit, "certified": ctx.catalog.metrics[n].certified,
              "owner": ctx.catalog.metrics[n].owner, "description": ctx.catalog.metrics[n].description}
             for n in _allowed_metric_names(ctx)]
    return Observation(id="", step="", tool="list_metrics", kind="definition", ok=True,
                       summary=f"{len(items)} metric(s) available", data={"metrics": items})


def run_forecast(ctx: ToolContext, a: ForecastArgs) -> Observation:
    fc = ctx.forecaster
    if fc is None:
        raise ToolError("forecasting is not enabled in this deployment")
    name = ctx.catalog.metric(a.metric).name
    if not fc.supports(name):
        raise InvalidQuery(f"the forecaster does not support '{name}'", suggestions=fc.metrics())
    res = fc.forecast(ctx.principal, ForecastSpec(metric=name, dimensions=a.dimensions, filters=a.filters,
                                                  horizon_days=a.horizon_days))
    rows = [[d.isoformat(), p, lo, hi] for d, p, lo, hi in zip(res.dates, res.point, res.lower, res.upper)]
    data = {"columns": ["date", "forecast", "lower", "upper"],
            "units": {"date": "date", "forecast": res.unit, "lower": res.unit, "upper": res.unit},
            "rows": rows, "row_count": len(rows), "metric": res.metric, "model": res.model,
            "backtest": res.backtest, "history_end": res.history_end.isoformat(), "horizon_days": a.horizon_days,
            "as_of": ctx.as_of.isoformat()}
    return Observation(id="", step="", tool="forecast", kind="forecast", ok=True,
                       summary=f"forecast of {res.metric} for {len(rows)} day(s) after {res.history_end}",
                       data=data, numbers=_numbers(rows) + [float(v) for v in res.backtest.values()] + [float(len(rows))],
                       notes=list(res.notes))


# ---------------------------------------------------------------------------------------------- registry
@dataclass
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: Callable[[ToolContext, Any], Observation]
    needs_sql: bool = False


TOOLS: dict[str, Tool] = {t.name: t for t in [
    Tool("metric_query", "Query certified metrics, optionally by dimensions, over a time range, with filters.",
         MetricQuery, run_metric_query),
    Tool("metric_compare", "Compare metrics between a period and a baseline period (previous period, previous year, "
         "or an explicit period); computes changes and percentages.", MetricCompareArgs, run_metric_compare),
    Tool("doc_search", "Search company documents (policies, postmortems, memos); returns cited passages.",
         DocSearchArgs, run_doc_search),
    Tool("describe_metric", "Explain how a metric is defined, who owns it, and its caveats.", DescribeArgs, run_describe),
    Tool("list_metrics", "List the metrics the current role may use.", NoArgs, run_list_metrics),
    Tool("forecast", "Forecast a metric for the next days with an uncertainty band.", ForecastArgs, run_forecast),
    Tool("sql", "Run a read-only SELECT on the governed tables (checked by the access policy).", SqlArgs, run_sql,
         needs_sql=True),
]}


def run_tool(ctx: ToolContext, call: ToolCall, tools: dict[str, Tool] | None = None) -> Observation:
    registry = tools if tools is not None else TOOLS
    tool = registry.get(call.tool)
    if tool is None:
        obs = error_observation(call, {"code": "unknown_tool", "message": f"there is no tool named '{call.tool}'",
                                       "suggestions": sorted(registry), "detail": {}})
        return obs
    try:
        args = tool.args_model(**call.args)
    except (ValidationError, TypeError) as e:
        errors = e.errors() if isinstance(e, ValidationError) else [{"msg": str(e)}]
        msg = "; ".join(f"{'.'.join(str(x) for x in err.get('loc', ()))}: {err['msg']}".lstrip(": ") for err in errors)
        return error_observation(call, {"code": "invalid_arguments", "message": f"bad arguments for {call.tool}: {msg}",
                                        "suggestions": [], "detail": {"errors": msg}})
    try:
        obs = tool.fn(ctx, args)
    except MetricMindError as e:
        return error_observation(call, e.to_dict())
    except Exception as e:  # noqa: BLE001 - a broken tool must not take the whole request down
        log.exception("tool %s crashed", call.tool)
        return error_observation(call, {"code": "internal_error", "message": f"{call.tool} crashed: {type(e).__name__}",
                                        "suggestions": [], "detail": {}})
    obs.step = call.id
    return obs
