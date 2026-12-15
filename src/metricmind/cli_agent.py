"""metricmind agent ...: building blocks of the assistant, for inspection and debugging."""
from __future__ import annotations

import json
import os
from datetime import date
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table
from rich.text import Text

from .agents import (Composer, Executor, PlanContext, ToolCall, ToolContext, build_plan, parse_question, run_tool,
                     verify)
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


def _context(role: str, question: str | None):
    s = get_settings()
    guard = build_guard()
    index = open_index_if_exists(s)
    docs = DocsGuard(index=index, policies=guard.policies, audit=guard.audit) if index else None
    as_of = guard.wh.as_of()
    ctx = ToolContext(principal=Principal(os.environ.get("USER", "cli"), role), guard=guard, catalog=guard.catalog,
                      as_of=as_of, docs=docs, request_id="cli", question=question,
                      doc_min_dense=s.doc_min_dense, doc_min_bm25=s.doc_min_bm25)
    return s, guard, docs, as_of, ctx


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


@agent_app.command("plan")
def agent_plan(question: str = typer.Argument(...)) -> None:
    """Show the plan (the ordered tool calls) for a question, without running it."""
    try:
        s, guard, docs, as_of, _ = _context("analyst", question)
    except MetricMindError as e:
        _fail(e)
        return
    plan = build_plan(parse_question(question, guard.catalog, as_of), guard.catalog,
                      PlanContext(as_of=as_of, has_docs=docs is not None))
    console.print(Text(f"intent: {plan.intent}", style="bold"))
    for st in plan.steps:
        console.print(Text(f"{st.id}  {st.tool}  {json.dumps(st.args, default=str)}"))
        console.print(Text(f"    {st.purpose}", style="dim"))
    if plan.message:
        console.print(Text(plan.message, style="yellow"))
    for a in plan.assumptions:
        console.print(Text(f"assumption: {a}", style="yellow"))


@agent_app.command("run")
def agent_run(question: str = typer.Argument(...), role: str = typer.Option("analyst", "--role", "-r"),
              show_plan: bool = typer.Option(False, "--plan", help="print the plan first"),
              show_sql: bool = typer.Option(False, "--sql", help="print every query that ran, with its parameters")) -> None:
    """Plan, execute, compose and verify one question (no memory, no model)."""
    try:
        s, guard, docs, as_of, ctx = _context(role, question)
        parsed = parse_question(question, guard.catalog, as_of)
        plan = build_plan(parsed, guard.catalog, PlanContext(as_of=as_of, has_docs=docs is not None))
        result = Executor(max_steps=s.agent_max_steps, max_repairs=s.agent_max_repairs,
                          max_seconds=s.agent_timeout_s).run(ctx, plan)
        composed = Composer(guard.catalog).compose(question=question, parsed=parsed, plan=plan,
                                                   observations=result.observations, role=role, as_of=as_of)
        report = verify(composed.text, result.observations, derived=composed.derived, question=question,
                        trusted_text=composed.trusted_text)
    except MetricMindError as e:
        _fail(e)
        return
    if show_plan:
        for st in plan.steps:
            console.print(Text(f"{st.id}  {st.tool}  {json.dumps(st.args, default=str)}", style="dim"))
    console.print(Markdown(composed.text))
    style = "green" if report.ok else "red"
    console.print(Text(f"\nstatus: {composed.status}   verification: {'passed' if report.ok else 'FAILED'} "
                       f"({report.checked} numbers checked)", style=style))
    if show_sql:
        for o in result.observations:
            for q in o.queries:
                console.print(Text(f"[{o.id}] {q.get('period', '')}", style="bold"))
                console.print(Text(q["sql"]))
                console.print(Text(f"params: {q.get('params')}", style="cyan"))
    for u in report.unsupported:
        console.print(Text(f"  unsupported number: {u['text']}", style="red"))


@agent_app.command("tool")
def agent_tool(name: str = typer.Argument(..., help="metric_query | metric_compare | doc_search | describe_metric | list_metrics | forecast | sql"),
               args: str = typer.Argument("{}", help="arguments as JSON"),
               role: str = typer.Option("analyst", "--role", "-r")) -> None:
    """Run one tool as a role (every access rule applies) and show the observation."""
    try:
        payload = json.loads(args)
        _, _, _, _, ctx = _context(role, None)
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
