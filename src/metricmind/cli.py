"""metricmind command line interface."""
from __future__ import annotations

import os
import re
from .cli_docs import docs_app
from datetime import date, datetime
from pathlib import Path
from typing import Any, List, Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .catalog import Catalog, Filter, MetricQuery, OrderBy, TimeRange, format_value, load_catalog
from .catalog.check import check_against_warehouse
from .config import get_settings
from .data.generate import create_warehouse
from .errors import MetricMindError
from .governance import (AuditLog, Principal, SqlPolicyEngine, build_guard, check_policies_against_warehouse,
                         load_policies)
from .warehouse import QueryResult, Warehouse
from .cli_agent import agent_app
from .cli_ask import ask, chat

from .cli_forecast import forecast_app

console = Console()
app = typer.Typer(help="metricmind: governed analytics copilot.", no_args_is_help=True, add_completion=False)
data_app = typer.Typer(help="Synthetic warehouse.", no_args_is_help=True)
catalog_app = typer.Typer(help="Semantic layer catalog.", no_args_is_help=True)
metrics_app = typer.Typer(help="Query certified metrics.", no_args_is_help=True)
policy_app = typer.Typer(help="Access policies and roles.", no_args_is_help=True)
audit_app = typer.Typer(help="Audit log.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(catalog_app, name="catalog")
app.add_typer(metrics_app, name="metrics")
app.add_typer(policy_app, name="policy")
app.add_typer(audit_app, name="audit")
app.add_typer(docs_app, name="docs")
app.add_typer(agent_app, name="agent")
app.add_typer(forecast_app, name="forecast")
app.command("ask")(ask)
app.command("chat")(chat)

ROLE_OPT = typer.Option("analyst", "--role", "-r", help="role to act as (see: metricmind policy roles)")


def _fail(e: Exception) -> None:
    if isinstance(e, MetricMindError):
        console.print(Text(f"{e.code}: {e.message}", style="red"))
        for v in e.detail.get("violations", []):
            console.print(Text(f"  - {v}"))
        if e.suggestions:
            console.print(Text("did you mean: " + ", ".join(e.suggestions), style="yellow"))
    else:
        console.print(Text(f"error: {e}", style="red"))
    raise typer.Exit(1)


def _load_catalog() -> Catalog:
    try:
        return load_catalog(get_settings().catalog_path)
    except MetricMindError as e:
        _fail(e)
        raise


def _warehouse() -> Warehouse:
    s = get_settings()
    try:
        return Warehouse(s.warehouse_path, max_rows=s.max_rows, timeout_s=s.query_timeout_s)
    except MetricMindError as e:
        _fail(e)
        raise


def _guard():
    try:
        return build_guard()
    except MetricMindError as e:
        _fail(e)
        raise


def _principal(role: str) -> Principal:
    return Principal(user=os.environ.get("USER", "cli"), role=role)


def _audit_path() -> Path:
    return get_settings().var_dir / "audit" / "audit.jsonl"


def _cell(cat: Catalog | None, col: str, v: Any) -> Text:
    if cat is not None and col in cat.metrics:
        return Text(format_value(v, cat.metrics[col].unit))
    if isinstance(v, (date, datetime)):
        return Text(v.isoformat()[:10])
    if isinstance(v, float):
        return Text(f"{v:,.2f}")
    return Text("" if v is None else str(v))


def _print_result(res: QueryResult, cat: Catalog | None, title: str) -> None:
    table = Table(title=title)
    for c in res.columns:
        table.add_column(c, justify="right" if (cat is not None and c in cat.metrics) else "left")
    for row in res.rows[:200]:
        table.add_row(*[_cell(cat, c, v) for c, v in zip(res.columns, row)])
    console.print(table)
    if len(res.rows) > 200:
        console.print(Text(f"... {len(res.rows) - 200} more rows not shown", style="yellow"))
    if res.truncated:
        console.print(Text("result truncated to the row limit", style="yellow"))


# ------------------------------------------------------------------------------------ data
@data_app.command("generate")
def data_generate(
    scale: float = typer.Option(1.0, help="business volume: 1.0 is about 440k order lines, 0.25 is quick"),
    seed: int = typer.Option(42, help="same seed and scale give identical data"),
    out: Optional[Path] = typer.Option(None, "--out", help="default: var/warehouse.duckdb"),
) -> None:
    """Create the synthetic retail warehouse."""
    path = out or get_settings().warehouse_path
    with console.status("generating ..."):
        counts = create_warehouse(path, scale=scale, seed=seed)
    table = Table(title=f"warehouse written to {path}")
    table.add_column("table")
    table.add_column("rows", justify="right")
    for k, v in counts.items():
        table.add_row(k, f"{v:,}")
    console.print(table)


# --------------------------------------------------------------------------------- catalog
@catalog_app.command("check")
def catalog_check(warehouse: bool = typer.Option(True, "--warehouse/--no-warehouse",
                                                 help="also compare with the real warehouse")) -> None:
    """Validate the catalog file and (by default) check it against the warehouse."""
    cat = _load_catalog()
    console.print(f"[green]ok[/green] catalog file: {len(cat.metrics)} metrics, {len(cat.dimensions)} dimensions, "
                  f"{len(cat.entities)} entities")
    if warehouse:
        problems = check_against_warehouse(cat, _warehouse())
        if problems:
            console.print(f"[red]{len(problems)} problem(s) against the warehouse:[/red]")
            for p in problems:
                console.print(Text(f" - {p}"))
            raise typer.Exit(1)
        console.print("[green]ok[/green] the catalog matches the warehouse")


@metrics_app.command("list")
def metrics_list() -> None:
    """List every metric."""
    cat = _load_catalog()
    table = Table(title="metrics")
    for c in ("name", "unit", "certified", "owner"):
        table.add_column(c)
    for m in cat.metrics.values():
        table.add_row(m.name, m.unit, "yes" if m.certified else "[yellow]draft[/yellow]", m.owner)
    console.print(table)


@metrics_app.command("describe")
def metrics_describe(name: str = typer.Argument(..., help="metric name or synonym")) -> None:
    """Show the definition, lineage and usable dimensions of a metric."""
    cat = _load_catalog()
    try:
        d = cat.describe_metric(cat.metric(name).name)
    except MetricMindError as e:
        _fail(e)
        return
    text = "\n".join([
        f"{d['name']}  ({d['unit']}, {'certified' if d['certified'] else 'DRAFT'}, owner: {d['owner']})",
        d["description"],
        f"definition: {d['expression']}",
        f"built from: {', '.join(d['base_metrics'])}   source entities: {', '.join(d['entities'])}",
        f"dimensions: {', '.join(d['dimensions'])}",
        f"synonyms: {', '.join(d['synonyms']) or '-'}",
        f"caveats: {d['caveats'] or '-'}",
    ])
    console.print(Panel(Text(text)))


_WHERE = re.compile(r"^\s*([A-Za-z_ ]+?)\s*(!=|>=|<=|=|>|<| not in | in | contains )\s*(.+?)\s*$", re.I)


def _parse_where(text: str) -> Filter:
    m = _WHERE.match(text)
    if not m:
        raise typer.BadParameter(f"cannot read the filter '{text}' (try: region=EMEA or channel in online,marketplace)")
    dim, op, val = m.group(1).strip(), m.group(2).strip().lower().replace(" ", "_"), m.group(3)
    if op in ("in", "not_in"):
        return Filter(dimension=dim, op=op, value=[v.strip() for v in val.split(",")])  # type: ignore[arg-type]
    return Filter(dimension=dim, op=op, value=val)  # type: ignore[arg-type]


@metrics_app.command("query")
def metrics_query(
    metrics: List[str] = typer.Argument(..., help="metric names or synonyms"),
    by: Optional[List[str]] = typer.Option(None, "--by", "-b", help="dimension (repeatable)"),
    grain: Optional[str] = typer.Option(None, "--grain", "-g", help="day|week|month|quarter|year"),
    last: Optional[str] = typer.Option(None, "--last", help="trailing window ending at the last data day: 90d, 12w, 6m, 1y"),
    period: Optional[str] = typer.Option(None, "--period", help="2025, 2025-Q3, 2025-08 or 2025-08-14"),
    where: Optional[List[str]] = typer.Option(None, "--where", "-w", help="filter, e.g. region=EMEA (repeatable)"),
    order: Optional[str] = typer.Option(None, "--order", help="column to sort by (descending)"),
    limit: int = typer.Option(20, "--limit"),
    show_sql: bool = typer.Option(False, "--sql", help="print the SQL that ran"),
    role: str = ROLE_OPT,
) -> None:
    """Run a governed metric query as a role."""
    guard = _guard()
    try:
        q = MetricQuery(metrics=metrics, dimensions=by or [], grain=grain,  # type: ignore[arg-type]
                        filters=[_parse_where(w) for w in (where or [])],
                        time=TimeRange(last=last, period=period),
                        order_by=[OrderBy(field=order)] if order else [], limit=limit)
        gr = guard.metric_query(_principal(role), q)
    except ValidationError as e:
        _fail(ValueError("; ".join(err["msg"] for err in e.errors())))
        return
    except MetricMindError as e:
        _fail(e)
        return

    if show_sql:
        console.print(Panel(Text(gr.sql), title="sql that ran"))
        console.print("params:", gr.params)
    when = f"{gr.time_range[0]} .. {gr.time_range[1]}" if gr.time_range else "all time"
    _print_result(gr.result, guard.catalog,
                  f"{', '.join(gr.metrics)}  |  {when}  |  as of {gr.as_of}  |  role {role}")
    if gr.rls_tables:
        console.print(Text(f"row-level security applied to: {', '.join(gr.rls_tables)}", style="cyan"))
    for note in gr.notes:
        console.print(Text(f"note: {note}", style="yellow"))
    if gr.uncertified:
        console.print(Text(f"draft metric(s), not certified: {', '.join(gr.uncertified)}", style="yellow"))


# ---------------------------------------------------------------------------------- sql
@app.command("sql")
def run_sql(
    sql: str = typer.Argument(..., help="a SELECT statement"),
    role: str = ROLE_OPT,
    show_sql: bool = typer.Option(False, "--show", help="print the rewritten SQL"),
) -> None:
    """Run free-form SQL through the policy engine."""
    guard = _guard()
    try:
        gr = guard.sql(_principal(role), sql)
    except MetricMindError as e:
        _fail(e)
        return
    if show_sql:
        console.print(Panel(Text(gr.sql), title="sql that ran"))
    _print_result(gr.result, None, f"role {role}  |  {len(gr.result.rows)} row(s)  |  {gr.elapsed_ms:.0f} ms")
    if gr.rls_tables:
        console.print(Text(f"row-level security applied to: {', '.join(gr.rls_tables)}", style="cyan"))


# -------------------------------------------------------------------------------- policy
@policy_app.command("check")
def policy_check() -> None:
    """Validate semantic/policies.yaml against the catalog and the warehouse."""
    s = get_settings()
    try:
        cat = load_catalog(s.catalog_path)
        pol = load_policies(s.policies_path)
    except MetricMindError as e:
        _fail(e)
        return
    problems = pol.validate(cat)
    if not problems:
        problems = check_policies_against_warehouse(pol, _warehouse())
    if problems:
        console.print(f"[red]{len(problems)} problem(s):[/red]")
        for p in problems:
            console.print(Text(f" - {p}"))
        raise typer.Exit(1)
    console.print(f"[green]ok[/green] {len(pol.roles)} roles, policies match the catalog and the warehouse")


@policy_app.command("roles")
def policy_roles() -> None:
    """Summarise every role."""
    try:
        pol = load_policies(get_settings().policies_path)
    except MetricMindError as e:
        _fail(e)
        return
    table = Table(title="roles")
    for c in ("role", "tables", "pii", "certified only", "sql", "max rows", "row filters"):
        table.add_column(c)
    for name, r in pol.roles.items():
        table.add_row(name, "all" if "*" in r.tables else str(len(r.tables)), "yes" if r.pii else "no",
                      "yes" if r.certified_only else "no", "yes" if r.allow_sql else "no",
                      str(r.max_rows or pol.defaults.max_rows), ", ".join(r.row_filters) or "-")
    console.print(table)


@policy_app.command("test")
def policy_test(sql: str = typer.Argument(...), role: str = ROLE_OPT,
                trusted: bool = typer.Option(False, help="treat as compiler-generated SQL")) -> None:
    """Show what the policy engine does with a statement (nothing is executed)."""
    s = get_settings()
    try:
        cat = load_catalog(s.catalog_path)
        engine = SqlPolicyEngine(cat, load_policies(s.policies_path))
        d = engine.check(sql, role, trusted=trusted)
    except MetricMindError as e:
        _fail(e)
        return
    if d.allowed:
        console.print(f"[green]ALLOWED[/green] for role {role}")
        console.print(Panel(Text(d.sql), title="sql that would run"))
        console.print(Text(f"tables: {', '.join(d.tables)}   row filters: {', '.join(d.rls_tables) or '-'}   row cap: {d.row_limit}"))
    else:
        console.print(f"[red]DENIED[/red] for role {role}")
        for v in d.violations:
            console.print(Text(f"  - {v}"))
        raise typer.Exit(1)


# --------------------------------------------------------------------------------- audit
@audit_app.command("tail")
def audit_tail(n: int = typer.Option(10, "-n")) -> None:
    """Show the latest audit records."""
    recs = AuditLog(_audit_path()).tail(n)
    table = Table(title=f"audit log: last {len(recs)} record(s)")
    for c in ("seq", "time", "user", "role", "action", "ok", "detail"):
        table.add_column(c)
    for r in recs:
        if r.get("action") == "ask":
            ok = "yes" if r.get("status") in ("ok", "partial", "no_data", "clarify") else "NO"
            detail = f"{r.get('status')} · {r.get('intent')} · {r.get('elapsed_ms', 0):.0f} ms"
        else:
            ok = "yes" if r.get("allowed") else "NO"
            detail = r.get("message") or f"{r.get('rows', '')} rows, tables: {', '.join(r.get('tables', []))}"
        table.add_row(str(r["seq"]), r["ts"][11:19], str(r.get("user")), str(r.get("role")),
                      str(r.get("action")), ok, Text(str(detail)[:70]))
    console.print(table)


@audit_app.command("verify")
def audit_verify() -> None:
    """Check the hash chain of the audit log."""
    ok, n, problem = AuditLog(_audit_path()).verify()
    if ok:
        console.print(f"[green]ok[/green] {n} record(s), the chain is intact")
    else:
        console.print(Text(f"AUDIT LOG TAMPERED after {n} valid record(s): {problem}", style="red"))
        raise typer.Exit(1)


if __name__ == "__main__":
    app()
