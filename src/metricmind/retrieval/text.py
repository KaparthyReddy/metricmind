"""Tokenisation shared by the BM25 index and the hash embedder."""
from __future__ import annotations

import re

STOPWORDS = frozenset("""
a an and are as at be been but by can did do does for from had has have how i if in into is it its of on or
our that the their them then there these they this to was we were what when where which who whom why will
with you your
""".split())

_TOKEN = re.compile(r"[a-z0-9]+")
_STRIP = ("ization", "isation", "ations", "ation", "ments", "ment", "ingly", "edly", "ness", "ing", "ied", "ed", "ly")


def stem(w: str) -> str:
    """A tiny suffix stripper: good enough to match returns/returned/returning, sales/sale, policies/policy."""
    if len(w) < 4 or w.isdigit():
        return w
    if w.endswith("ies") and len(w) > 4:
        w = w[:-3] + "y"
    elif w.endswith(("sses", "xes", "zes", "ches", "shes")):
        w = w[:-2]
    elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
        w = w[:-1]
    for suf in _STRIP:
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            base = w[: -len(suf)]
            return base + "y" if suf == "ied" else base
    return w


def tokenize(text: str) -> list[str]:
    return [stem(t) for t in _TOKEN.findall(text.lower()) if t not in STOPWORDS]
