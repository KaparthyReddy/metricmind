"""MetricQuery -> DuckDB SQL.

One CTE per fact table involved (aggregating that fact's base metrics by the requested
dimensions), FULL OUTER JOINed on the shared dimensions; derived metrics are computed in the
final SELECT with safe division. All values are bound parameters, never interpolated; all
identifiers come from the catalog, never from the user."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any

from sqlglot import exp, parse_one

from ..errors import InvalidQuery
from .core import Catalog, parse_fragment
from .models import GRAINS, EntityDef
from .query import Filter, MetricQuery, resolve_time_range


def _q(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def _dedupe(items: list[str]) -> list[str]:
    out: list[str] = []
    for i in items:
        if i not in out:
            out.append(i)
    return out


@dataclass(frozen=True)
class CompiledQuery:
    sql: str
    params: list[Any]
    columns: list[str]
    metrics: list[str]
    dimensions: list[str]
    grain: str | None
    time_range: tuple[date, date] | None
    entities: list[str]
    tables: list[str]
    base_metrics: list[str]
    limit: int = 0
    notes: list[str] = field(default_factory=list)


def _safe_div(node: exp.Expression) -> exp.Expression:
    if isinstance(node, exp.Div) and not isinstance(node.expression, exp.Nullif):
        return exp.Div(this=node.this,
                       expression=exp.Nullif(this=node.expression, expression=exp.Literal.number(0)))
    return node


def _metric_sql(catalog: Catalog, name: str) -> str:
    """SQL (over the CTE columns) that computes a metric in the final SELECT."""
    m = catalog.metrics[name]
    if m.kind == "simple":
        return _q(f"m__{name}")

    def sub(node: exp.Expression) -> exp.Expression:
        if isinstance(node, exp.Column) and not node.table and node.name in catalog.metrics:
            return exp.Paren(this=parse_one(_metric_sql(catalog, node.name), read="duckdb"))
        return node

    tree = parse_fragment(m.expression).transform(sub).transform(_safe_div)
    return tree.sql(dialect="duckdb")


def _aliases_in(fragments: list[str]) -> set[str]:
    out: set[str] = set()
    for frag in fragments:
        for col in parse_fragment(frag).find_all(exp.Column):
            if col.table:
                out.add(col.table)
    return out


def _filter_sql(expr: str, f: Filter, value: Any, params: list[Any]) -> str:
    op = f.op
    if op in ("in", "not_in"):
        params.extend(value)
        marks = ", ".join("?" for _ in value)
        return f"{expr} {'NOT IN' if op == 'not_in' else 'IN'} ({marks})"
    if op == "between":
        params.extend(value)
        return f"{expr} BETWEEN ? AND ?"
    if op == "contains":
        params.append(f"%{value}%")
        return f"{expr} ILIKE ?"
    params.append(value)
    return f"{expr} {'<>' if op == '!=' else op} ?"


def _build_group(catalog: Catalog, ent: EntityDef, base_names: list[str], dims: list[str],
                 grain: str | None, filters: list[tuple[Filter, Any]],
                 tr: tuple[date, date] | None, params: list[Any], idx: int) -> str:
    select: list[str] = [f"{ent.dimensions[d]} AS {_q(d)}" for d in dims]
    if grain:
        select.append(f"CAST(DATE_TRUNC('{grain}', f.{ent.time_column}) AS DATE) AS {_q(grain)}")
    n_group = len(select)
    metric_exprs = [catalog.metrics[b].expression for b in base_names]
    select += [f"{e} AS {_q('m__' + b)}" for e, b in zip(metric_exprs, base_names)]

    fragments = [ent.dimensions[d] for d in dims] + metric_exprs + [ent.dimensions[f.dimension] for f, _ in filters]
    needed = _aliases_in(fragments)
    joins = " ".join(f"LEFT JOIN {j.table} AS {j.alias} ON {j.on}" for j in ent.joins if j.alias in needed)

    where: list[str] = []
    if tr:
        where.append(f"f.{ent.time_column} >= ?")
        params.append(tr[0])
        where.append(f"f.{ent.time_column} <= ?")
        params.append(tr[1])
    for f, value in filters:
        where.append(_filter_sql(ent.dimensions[f.dimension], f, value, params))

    sql = f"g{idx} AS (\n  SELECT {', '.join(select)}\n  FROM {ent.table} AS f {joins}"
    if where:
        sql += "\n  WHERE " + " AND ".join(where)
    if n_group:
        sql += "\n  GROUP BY " + ", ".join(str(i + 1) for i in range(n_group))
    return sql + "\n)"


def compile_query(catalog: Catalog, query: MetricQuery, *, as_of: date, max_rows: int = 1000) -> CompiledQuery:
    # ---- resolve names (synonyms are accepted) ----
    metrics = _dedupe([catalog.metric(m).name for m in query.metrics])
    dims = _dedupe([catalog.dimension(d).name for d in query.dimensions])
    grain = query.grain

    filters: list[tuple[Filter, Any]] = []
    for f in query.filters:
        dname = catalog.dimension(f.dimension).name
        value: Any = f.value
        if f.op in ("=", "!="):
            value = catalog.canonical_value(dname, f.value)
        elif f.op in ("in", "not_in"):
            value = [catalog.canonical_value(dname, v) for v in f.value]  # type: ignore[union-attr]
        filters.append((Filter(dimension=dname, op=f.op, value=value), value))

    # ---- group base metrics by fact table ----
    base_names = _dedupe([b for m in metrics for b in catalog.base_metrics(m)])
    groups: dict[str, list[str]] = {}
    for b in base_names:
        groups.setdefault(catalog.metrics[b].entity or "", []).append(b)

    needed_dims = _dedupe(dims + [f.dimension for f, _ in filters])
    for ent_name, bases in groups.items():
        ent = catalog.entities[ent_name]
        missing = [d for d in needed_dims if d not in ent.dimensions]
        if missing:
            common = catalog.available_dimensions(metrics)
            raise InvalidQuery(
                f"dimension(s) {missing} cannot be used with {metrics}: the metric(s) {bases} come from "
                f"'{ent.table}', which has no such column",
                suggestions=common, detail={"available_dimensions": common})

    tr = resolve_time_range(query.time, as_of)

    # ---- one CTE per fact table ----
    params: list[Any] = []
    ctes = [
        _build_group(catalog, catalog.entities[e], bases, dims, grain, filters, tr, params, i)
        for i, (e, bases) in enumerate(groups.items())
    ]

    # ---- final SELECT ----
    dim_cols = dims + ([grain] if grain else [])
    from_sql = "g0"
    for i in range(1, len(groups)):
        from_sql += (f" FULL OUTER JOIN g{i} USING ({', '.join(_q(c) for c in dim_cols)})"
                     if dim_cols else f" CROSS JOIN g{i}")
    select = [_q(c) for c in dim_cols] + [f"{_metric_sql(catalog, m)} AS {_q(m)}" for m in metrics]
    columns = dim_cols + metrics

    if query.order_by:
        parts = []
        for o in query.order_by:
            name = catalog.find_metric(o.field).name if catalog.find_metric(o.field) else (
                catalog.find_dimension(o.field).name if catalog.find_dimension(o.field) else o.field)
            if name not in columns:
                raise InvalidQuery(f"cannot order by '{o.field}': it is not in the result", suggestions=columns)
            parts.append(f"{_q(name)} {'DESC' if o.desc else 'ASC'} NULLS LAST")
        order = ", ".join(parts)
    elif grain:
        order = ", ".join(_q(c) for c in [grain, *dims])
    else:
        order = f"{_q(metrics[0])} DESC NULLS LAST"

    limit = min(query.limit or max_rows, max_rows)
    sql = ("WITH " + ",\n".join(ctes) + f"\nSELECT {', '.join(select)}\nFROM {from_sql}"
           f"\nORDER BY {order}\nLIMIT {limit}")

    tables: list[str] = []
    for e in groups:
        ent = catalog.entities[e]
        for t in [ent.table] + [j.table for j in ent.joins]:
            if t not in tables:
                tables.append(t)

    notes = [f"{m}: {catalog.metrics[m].caveats}" for m in metrics if catalog.metrics[m].caveats]
    return CompiledQuery(sql=sql, params=params, columns=columns, metrics=metrics, dimensions=dims,
                         grain=grain, time_range=tr, entities=list(groups), tables=tables,
                         base_metrics=base_names, limit=limit, notes=notes)
