"""metricmind docs ...: ingest, list, search and read documents (through the access policy)."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .config import get_settings
from .errors import MetricMindError
from .governance import AuditLog, Principal, load_policies
from .governance.docs_guard import DocsGuard
from .retrieval import format_context, get_embedder, open_index_if_exists, open_store, sanitize_text, Ingestor

console = Console()
docs_app = typer.Typer(help="Document index: ingest, search, read.", no_args_is_help=True)
ROLE = typer.Option("analyst", "--role", "-r", help="role to act as")


def _fail(e: Exception) -> None:
    if isinstance(e, MetricMindError):
        console.print(Text(f"{e.code}: {e.message}", style="red"))
        if e.suggestions:
            console.print(Text("try: " + ", ".join(e.suggestions), style="yellow"))
    else:
        console.print(Text(f"error: {e}", style="red"))
    raise typer.Exit(1)


def _guard() -> DocsGuard:
    s = get_settings()
    index = open_index_if_exists(s)
    if index is None:
        console.print(Text("no document index yet: run  metricmind docs ingest", style="red"))
        raise typer.Exit(1)
    try:
        return DocsGuard(index=index, policies=load_policies(s.policies_path),
                         audit=AuditLog(s.var_dir / "audit" / "audit.jsonl"))
    except MetricMindError as e:
        _fail(e)
        raise


def _principal(role: str) -> Principal:
    return Principal(user=os.environ.get("USER", "cli"), role=role)


@docs_app.command("ingest")
def docs_ingest(directory: Optional[Path] = typer.Option(None, "--dir", help="default: data/docs"),
                rebuild: bool = typer.Option(False, "--rebuild", help="drop the index and build it again")) -> None:
    """Parse, chunk, embed and index the documents (incremental)."""
    s = get_settings()
    try:
        emb = get_embedder(s)
        store = open_store(s, emb)
        if rebuild:
            store.clear()
        with console.status("indexing ..."):
            report = Ingestor(store, emb).ingest_directory(directory or s.docs_dir)
    except MetricMindError as e:
        _fail(e)
        return
    table = Table(title=f"index: {emb.name}" + ("  (rebuilt)" if report.rebuilt else ""))
    table.add_column("added"); table.add_column("updated"); table.add_column("unchanged")
    table.add_column("removed"); table.add_column("chunks in index", justify="right")
    table.add_row(str(len(report.added)), str(len(report.updated)), str(len(report.unchanged)),
                  str(len(report.removed)), str(report.chunks))
    console.print(table)
    for doc_id, n in report.flagged.items():
        console.print(Text(f"flagged: '{doc_id}' has {n} chunk(s) with instruction-like content "
                           f"(removed from search results)", style="yellow"))


@docs_app.command("list")
def docs_list(role: str = ROLE) -> None:
    """List the documents this role may read."""
    try:
        docs = _guard().list(_principal(role))
    except MetricMindError as e:
        _fail(e)
        return
    table = Table(title=f"documents visible to {role}")
    for c in ("id", "class", "trust", "date", "chunks", "title"):
        table.add_column(c)
    for d in docs:
        table.add_row(d["doc_id"], d["classification"], d["trust"], d["date"] or "", str(d["chunks"]), Text(d["title"][:60]))
    console.print(table)


@docs_app.command("search")
def docs_search(query: str = typer.Argument(...), role: str = ROLE, k: int = typer.Option(5, "-k"),
                show: bool = typer.Option(False, "--show", help="print the (sanitized) text of every hit"),
                context: bool = typer.Option(False, "--context", help="print the delimited block a model would receive")) -> None:
    """Hybrid search as a role."""
    try:
        hits = _guard().search(_principal(role), query, k=k)
    except MetricMindError as e:
        _fail(e)
        return
    table = Table(title=f"'{query}' as {role}")
    for c in ("#", "chunk", "class", "trust", "score", "dense", "bm25", "flag"):
        table.add_column(c)
    for i, h in enumerate(hits, 1):
        table.add_row(str(i), h.chunk.id, h.chunk.classification, h.chunk.trust, f"{h.score:.4f}",
                      "-" if h.dense_score is None else f"{h.dense_score:.2f}",
                      "-" if h.bm25_score is None else f"{h.bm25_score:.1f}", "SUSPICIOUS" if h.suspicious else "")
    console.print(table)
    if not hits:
        console.print(Text("no documents found that you are allowed to read", style="yellow"))
    if show:
        for h in hits:
            console.print(Panel(Text(h.chunk.text), title=f"{h.chunk.id}  {h.chunk.heading}"))
    if context:
        console.print(Panel(Text(format_context(hits)), title="context block"))


@docs_app.command("show")
def docs_show(doc_id: str = typer.Argument(...), role: str = ROLE) -> None:
    """Read a whole document (sanitized)."""
    try:
        d = _guard().read(_principal(role), doc_id)
    except MetricMindError as e:
        _fail(e)
        return
    console.print(Panel(Text(d["text"]), title=f"{d['doc_id']}  [{d['classification']}, trust: {d['trust']}]"))
    if d["suspicious"]:
        console.print(Text("this document contains instruction-like content that was removed", style="yellow"))


@docs_app.command("check-injection")
def docs_check_injection(text: str = typer.Argument(...)) -> None:
    """Show what the sanitizer does with a piece of text."""
    r = sanitize_text(text)
    console.print(Text(f"suspicious: {r.suspicious}   sentences removed: {r.removed}",
                       style="red" if r.suspicious else "green"))
    for f in r.findings:
        console.print(Text(f"  {f.severity:6} {f.kind:18} {f.snippet}"))
    console.print(Panel(Text(r.text), title="sanitized text"))
