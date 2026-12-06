"""metricmind command line interface."""
from __future__ import annotations

import re
from datetime import date, datetime
from pathlib import Path
from typing import Any, List, Optional

import typer
from pydantic import ValidationError
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from .catalog import Catalog, Filter, MetricQuery, OrderBy, TimeRange, compile_query, format_value, load_catalog
from .catalog.check import check_against_warehouse
from .config import get_settings
from .data.generate import create_warehouse
from .errors import MetricMindError
from .warehouse import Warehouse

console = Console()
app = typer.Typer(help="metricmind: governed analytics copilot.", no_args_is_help=True, add_completion=False)
data_app = typer.Typer(help="Synthetic warehouse.", no_args_is_help=True)
catalog_app = typer.Typer(help="Semantic layer catalog.", no_args_is_help=True)
metrics_app = typer.Typer(help="Query certified metrics.", no_args_is_help=True)
app.add_typer(data_app, name="data")
app.add_typer(catalog_app, name="catalog")
app.add_typer(metrics_app, name="metrics")


def _fail(e: Exception) -> None:
    if isinstance(e, MetricMindError):
        console.print(f"[red]{e.code}:[/red] {e.message}")
        if e.suggestions:
            console.print("[yellow]did you mean:[/yellow] " + ", ".join(e.suggestions))
    else:
        console.print(f"[red]error:[/red] {e}")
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
                console.print(f" - {p}")
            raise typer.Exit(1)
        console.print("[green]ok[/green] the catalog matches the warehouse")


@metrics_app.command("list")
def metrics_list() -> None:
    """List every metric."""
    cat = _load_catalog()
    table = Table(title="metrics")
    for c in ("name", "unit", "certified", "owner", "description"):
        table.add_column(c)
    for m in cat.metrics.values():
        table.add_row(m.name, m.unit, "yes" if m.certified else "[yellow]draft[/yellow]", m.owner, m.description)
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
        f"[bold]{d['name']}[/bold]  ({d['unit']}, {'certified' if d['certified'] else 'DRAFT'}, owner: {d['owner']})",
        d["description"],
        f"definition: {d['expression']}",
        f"built from: {', '.join(d['base_metrics'])}   source entities: {', '.join(d['entities'])}",
        f"dimensions: {', '.join(d['dimensions'])}",
        f"synonyms: {', '.join(d['synonyms']) or '-'}",
        f"caveats: {d['caveats'] or '-'}",
    ])
    console.print(Panel(text))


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
    show_sql: bool = typer.Option(False, "--sql", help="print the generated SQL"),
) -> None:
    """Run a governed metric query."""
    cat = _load_catalog()
    wh = _warehouse()
    try:
        q = MetricQuery(metrics=metrics, dimensions=by or [], grain=grain,  # type: ignore[arg-type]
                        filters=[_parse_where(w) for w in (where or [])],
                        time=TimeRange(last=last, period=period),
                        order_by=[OrderBy(field=order)] if order else [], limit=limit)
        cq = compile_query(cat, q, as_of=wh.as_of(), max_rows=get_settings().max_rows)
        res = wh.execute(cq.sql, cq.params)
    except ValidationError as e:
        _fail(ValueError("; ".join(err["msg"] for err in e.errors())))
        return
    except MetricMindError as e:
        _fail(e)
        return

    if show_sql:
        console.print(Panel(cq.sql, title="sql"))
        console.print(f"params: {cq.params}")
    when = f"{cq.time_range[0]} .. {cq.time_range[1]}" if cq.time_range else "all time"
    table = Table(title=f"{', '.join(cq.metrics)}  |  {when}  |  as of {wh.as_of()}")
    for c in res.columns:
        table.add_column(c, justify="right" if c in cat.metrics else "left")
    for row in res.rows:
        cells: list[Any] = []
        for c, v in zip(res.columns, row):
            if c in cat.metrics:
                cells.append(format_value(v, cat.metrics[c].unit))
            elif isinstance(v, (date, datetime)):
                cells.append(v.isoformat()[:10])
            else:
                cells.append("" if v is None else str(v))
        table.add_row(*cells)
    console.print(table)
    for note in cq.notes:
        console.print(f"[yellow]note:[/yellow] {note}")
    unc = [m for m in cq.metrics if not cat.metrics[m].certified]
    if unc:
        console.print(f"[yellow]draft metric(s), not certified:[/yellow] {', '.join(unc)}")
    if res.truncated:
        console.print("[yellow]result truncated to the row limit[/yellow]")


if __name__ == "__main__":
    app()
