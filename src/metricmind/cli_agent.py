"""metricmind agent ...: see how a question is understood, and run a single tool through the governance layer."""
from __future__ import annotations

import json
import os
from datetime import date
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table
from rich.text import Text

from .agents import ToolCall, ToolContext, parse_question, run_tool
from .catalog import load_catalog
from .config import get_settings
from .errors import MetricMindError
from .governance import Principal, build_guard
from .governance.docs_guard import DocsGuard
from .retrieval import open_index_if_exists
from .warehouse import Warehouse

console = Console()
agent_app = typer.Typer(help="Agent building blocks.", no_args_is_help=True)


def _fail(e: Exception) -> None:
    if isinstance(e, MetricMindError):
        console.print(Text(f"{e.code}: {e.message}", style="red"))
        if e.suggestions:
            console.print(Text("did you mean: " + ", ".join(e.suggestions), style="yellow"))
    else:
        console.print(Text(f"error: {e}", style="red"))
    raise typer.Exit(1)


@agent_app.command("parse")
def agent_parse(question: str = typer.Argument(...),
                as_of: Optional[str] = typer.Option(None, "--as-of", help="default: the warehouse's last data day")) -> None:
    """Show how the heuristic parser understands a question."""
    s = get_settings()
    try:
        cat = load_catalog(s.catalog_path)
        day = date.fromisoformat(as_of) if as_of else Warehouse(s.warehouse_path).as_of()
    except (MetricMindError, ValueError) as e:
        _fail(e)
        return
    p = parse_question(question, cat, day)
    table = Table(title=f"as of {day}")
    table.add_column("field")
    table.add_column("value")
    rows = [("intent", p.intent), ("metrics", ", ".join(p.metrics) or "-"), ("dimensions", ", ".join(p.dimensions) or "-"),
            ("filters", "; ".join(f"{f.dimension} {f.op} {f.value}" for f in p.filters) or "-"),
            ("time", json.dumps(p.time.model_dump(mode="json", exclude_none=True)) if p.time else "-"),
            ("baseline", (json.dumps(p.baseline.model_dump(mode="json", exclude_none=True))
                          if hasattr(p.baseline, "model_dump") else str(p.baseline or "-"))),
            ("grain", p.grain or "-"), ("limit", str(p.limit or "-")), ("descending", str(p.descending)),
            ("forecast horizon (days)", str(p.horizon_days or "-"))]
    for k, v in rows:
        table.add_row(k, Text(v))
    console.print(table)
    for a in p.assumptions:
        console.print(Text(f"assumption: {a}", style="yellow"))


@agent_app.command("tool")
def agent_tool(name: str = typer.Argument(..., help="metric_query | metric_compare | doc_search | describe_metric | list_metrics | forecast | sql"),
               args: str = typer.Argument("{}", help="arguments as JSON"),
               role: str = typer.Option("analyst", "--role", "-r")) -> None:
    """Run one tool as a role (every access rule applies) and show the observation."""
    s = get_settings()
    try:
        payload = json.loads(args)
        guard = build_guard()
        index = open_index_if_exists(s)
        docs = DocsGuard(index=index, policies=guard.policies, audit=guard.audit) if index else None
        ctx = ToolContext(principal=Principal(os.environ.get("USER", "cli"), role), guard=guard, catalog=guard.catalog,
                          as_of=guard.wh.as_of(), docs=docs, request_id="cli", question=None,
                          doc_min_dense=s.doc_min_dense, doc_min_bm25=s.doc_min_bm25)
    except (MetricMindError, json.JSONDecodeError) as e:
        _fail(e)
        return
    obs = run_tool(ctx, ToolCall(id="s1", tool=name, args=payload))
    console.print(Text(f"{'ok' if obs.ok else 'FAILED'}  {obs.kind}  {obs.summary}", style="green" if obs.ok else "red"))
    if obs.error and obs.error.get("suggestions"):
        console.print(Text("did you mean: " + ", ".join(obs.error["suggestions"]), style="yellow"))
    if obs.uncertified:
        console.print(Text(f"draft metric(s): {', '.join(obs.uncertified)}", style="yellow"))
    if obs.rls_tables:
        console.print(Text(f"row-level security applied to: {', '.join(obs.rls_tables)}", style="cyan"))
    console.print(Text(json.dumps(obs.data, indent=2, default=str)[:3500]))
