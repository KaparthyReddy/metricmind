"""Pull a JSON object out of model output: bare JSON, fenced blocks, prose around it, trailing commas."""
from __future__ import annotations

import json
import re
from typing import Any

from ..errors import LLMError

_FENCE = re.compile(r"```(?:json|JSON)?\s*(.*?)```", re.S)
_TRAILING_COMMA = re.compile(r",\s*([}\]])")


def extract_json(text: str) -> Any:
    """Return the first JSON object or array found in `text`; raise LLMError when there is none."""
    candidates = [text.strip()]
    candidates += [m.group(1).strip() for m in _FENCE.finditer(text)]

    for cand in candidates:                                   # 1) the whole candidate is JSON
        for variant in (cand, _TRAILING_COMMA.sub(r"\1", cand)):
            try:
                obj = json.loads(variant)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, (dict, list)):
                return obj

    decoder = json.JSONDecoder()                              # 2) JSON embedded in prose
    for cand in candidates:
        cleaned = _TRAILING_COMMA.sub(r"\1", cand)
        for m in re.finditer(r"[{\[]", cleaned):
            try:
                obj, _ = decoder.raw_decode(cleaned[m.start():])
            except json.JSONDecodeError:
                continue
            if isinstance(obj, (dict, list)):
                return obj

    raise LLMError("the model did not return valid JSON", detail={"text": text[:300]})
