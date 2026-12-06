"""Number formatting by metric unit (shared by the CLI, API and the answer composer)."""
from __future__ import annotations

from typing import Any


def format_value(value: Any, unit: str) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return str(value)
    v = float(value)
    if unit == "currency":
        return f"-${abs(v):,.2f}" if v < 0 else f"${v:,.2f}"
    if unit == "ratio":
        return f"{v * 100:.2f}%"
    if unit == "multiple":
        return f"{v:.2f}x"
    if unit in ("count", "units"):
        return f"{v:,.0f}" if v == int(v) else f"{v:,.2f}"
    return f"{v:,.2f}"
