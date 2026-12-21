"""metricmind ask / chat: the assistant on the command line."""
from __future__ import annotations

import json
import os
from typing import Optional

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.text import Text

from .agents import Agent, Answer, build_agent
from .config import get_settings
from .errors import MetricMindError
from .governance import Principal

console = Console()


def _agent(no_llm: bool) -> Agent:
    s = get_settings()
    if no_llm:
        s = s.model_copy(update={"llm_backend": "heuristic"})
    try:
        return build_agent(s)
    except MetricMindError as e:
        console.print(Text(f"{e.code}: {e.message}", style="red"))
        for hint in e.suggestions:
            console.print(Text(f"try: {hint}", style="yellow"))
        raise typer.Exit(1)


def _step(o) -> None:
    mark = "✓" if o.ok else "✗"
    what = getattr(o, "purpose", "") or o.summary
    console.print(Text(f"  {mark} {o.id}  {o.tool}: {what}", style="dim" if o.ok else "red"))


def _render(a: Answer, trace: bool) -> None:
    console.print(Markdown(a.text))
    style = "green" if a.verified and a.status in ("ok", "no_data", "clarify") else "yellow" if a.verified else "red"
    checked = a.verification.get("checked", 0)
    console.print(Text(f"\nstatus: {a.status}   verified: {'yes' if a.verified else 'NO'} ({checked} numbers checked)   "
                       f"understood by: {a.understood_by}   {a.elapsed_ms:.0f} ms   request {a.request_id}", style=style))
    if a.follow_ups:
        console.print(Text("you could ask: " + " | ".join(a.follow_ups), style="cyan"))
    if trace:
        for e in a.evidence:
            for q in e.get("queries", []):
                console.print(Text(f"[{e['id']}] {q.get('period') or ''}", style="bold"))
                console.print(Text(str(q.get("sql"))))
                console.print(Text(f"params: {q.get('params')}", style="cyan"))


def ask(question: str = typer.Argument(..., help="a question about the business, or a SELECT statement"),
        role: str = typer.Option("analyst", "--role", "-r", help="role to act as"),
        session: Optional[str] = typer.Option(None, "--session", "-s", help="remember this conversation (follow-ups)"),
        as_json: bool = typer.Option(False, "--json", help="print the whole answer as JSON"),
        trace: bool = typer.Option(False, "--trace", help="show every query that ran"),
        no_llm: bool = typer.Option(False, "--no-llm", help="never use a language model")) -> None:
    """Ask one question."""
    agent = _agent(no_llm)
    principal = Principal(os.environ.get("USER", "cli"), role)
    answer = agent.ask(question, principal, session=session, on_step=None if as_json else _step)
    if as_json:
        print(json.dumps(answer.to_dict(), default=str))
    else:
        _render(answer, trace)
    if answer.status == "error":
        raise typer.Exit(1)


def chat(role: str = typer.Option("analyst", "--role", "-r"),
         session: str = typer.Option("chat", "--session", "-s"),
         no_llm: bool = typer.Option(False, "--no-llm")) -> None:
    """Interactive conversation with follow-up questions."""
    agent = _agent(no_llm)
    user = os.environ.get("USER", "cli")
    principal = Principal(user, role)
    console.print(Text(f"metricmind chat as {role}. Commands: /help  /clear  /exit", style="bold"))
    while True:
        try:
            line = console.input("[bold cyan]you> [/bold cyan]").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        if line in ("/exit", "/quit"):
            break
        if line == "/help":
            console.print(Text("Ask in plain language, e.g. 'revenue by region last quarter', then follow up with "
                               "'and for APAC?'. /clear forgets the conversation, /exit leaves."))
            continue
        if line == "/clear":
            agent.memory.clear(user, session)
            console.print(Text("conversation forgotten", style="yellow"))
            continue
        _render(agent.ask(line, principal, session=session, on_step=_step), False)
