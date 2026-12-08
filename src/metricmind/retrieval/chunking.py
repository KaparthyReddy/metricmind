"""Document parsing (front matter) and heading-aware chunking."""
from __future__ import annotations

import re
from datetime import date, datetime

import yaml

from ..errors import CatalogError
from .models import DOC_CLASSES, TRUST_LEVELS, Chunk, Document

_FRONT = re.compile(r"\A---[ \t]*\r?\n(.*?)\r?\n---[ \t]*(?:\r?\n|\Z)", re.S)
_ID = re.compile(r"^[a-z0-9][a-z0-9-]{1,63}$")
_HEADING = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_SENT = re.compile(r"(?<=[.!?])\s+")


def parse_document(text: str, source: str = "") -> Document:
    where = source or "document"
    t = text.lstrip("\ufeff")
    m = _FRONT.match(t)
    if not m:
        raise CatalogError(f"{where}: missing front matter (a YAML block between '---' lines at the top)")
    try:
        meta = yaml.safe_load(m.group(1)) or {}
    except yaml.YAMLError as e:
        raise CatalogError(f"{where}: invalid front matter: {e}") from e
    if not isinstance(meta, dict):
        raise CatalogError(f"{where}: the front matter must be a mapping")

    doc_id = str(meta.get("id", "")).strip()
    if not _ID.match(doc_id):
        raise CatalogError(f"{where}: 'id' must be lower-case letters, digits and dashes (got '{doc_id}')")
    title = str(meta.get("title", "")).strip()
    if not title:
        raise CatalogError(f"{where}: 'title' is required")
    classification = str(meta.get("classification", "internal")).strip().lower()
    if classification not in DOC_CLASSES:
        raise CatalogError(f"{where}: classification '{classification}' must be one of {', '.join(DOC_CLASSES)}")
    trust = str(meta.get("trust", "internal")).strip().lower()
    if trust not in TRUST_LEVELS:
        raise CatalogError(f"{where}: trust '{trust}' must be one of {', '.join(TRUST_LEVELS)}")

    raw_date = meta.get("date")
    doc_date = raw_date.isoformat()[:10] if isinstance(raw_date, (date, datetime)) else (str(raw_date) if raw_date else None)
    tags = meta.get("tags") or []
    if not isinstance(tags, list):
        raise CatalogError(f"{where}: 'tags' must be a list")

    body = t[m.end():].strip()
    if not body:
        raise CatalogError(f"{where}: the document has no body")
    return Document(id=doc_id, title=title, body=body, classification=classification, trust=trust,
                    owner=str(meta.get("owner", "")), date=doc_date, tags=tuple(str(x) for x in tags), source=source)


def _sections(body: str) -> list[tuple[str, str]]:
    """Split a markdown body into (heading path, text) sections."""
    out: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    cur: list[str] = []
    in_fence = False

    def flush() -> None:
        text = "\n".join(cur).strip()
        if text:
            out.append((" > ".join(t for _, t in stack), text))
        cur.clear()

    for line in body.splitlines():
        if line.strip().startswith("```"):
            in_fence = not in_fence
        m = None if in_fence else _HEADING.match(line)
        if m:
            flush()
            level, title = len(m.group(1)), m.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, title))
        else:
            cur.append(line)
    flush()
    return out


def _hard_split(s: str, max_chars: int) -> list[str]:
    if len(s) <= max_chars:
        return [s] if s else []
    pieces: list[str] = []
    cur = ""
    for word in s.split():
        while len(word) > max_chars:                         # a single enormous token
            if cur:
                pieces.append(cur)
                cur = ""
            pieces.append(word[:max_chars])
            word = word[max_chars:]
        if cur and len(cur) + 1 + len(word) > max_chars:
            pieces.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    if cur:
        pieces.append(cur)
    return pieces


def _units(text: str, max_chars: int) -> list[str]:
    units: list[str] = []
    for block in re.split(r"\n\s*\n", text.strip()):
        block = block.strip()
        if not block:
            continue
        if len(block) <= max_chars:
            units.append(block)
            continue
        for line in block.split("\n"):
            line = line.strip()
            if not line:
                continue
            if len(line) <= max_chars:
                units.append(line)
            else:
                for sentence in _SENT.split(line):
                    units.extend(_hard_split(sentence.strip(), max_chars))
    return units


def _pack(units: list[str], max_chars: int, overlap: int) -> list[str]:
    chunks: list[str] = []
    cur: list[str] = []
    for u in units:
        if cur and len("\n\n".join([*cur, u])) > max_chars:
            chunks.append("\n\n".join(cur))
            carry: list[str] = []                           # repeat the tail of the last chunk for context
            for prev in reversed(cur):
                if len("\n\n".join([prev, *carry])) <= overlap:
                    carry.insert(0, prev)
                else:
                    break
            cur = carry if len("\n\n".join([*carry, u])) <= max_chars else []
        cur.append(u)
    if cur:
        chunks.append("\n\n".join(cur))
    return chunks


def chunk_document(doc: Document, *, max_chars: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    for heading, text in _sections(doc.body):
        for piece in _pack(_units(text, max_chars), max_chars, overlap):
            idx = len(chunks)
            chunks.append(Chunk(id=f"{doc.id}#{idx:03d}", doc_id=doc.id, idx=idx, title=doc.title, heading=heading,
                                text=piece, classification=doc.classification, trust=doc.trust,
                                tags=list(doc.tags), date=doc.date, source=doc.source))
    return chunks
