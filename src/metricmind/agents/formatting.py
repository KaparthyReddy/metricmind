"""Number formatting for answers (shared by the composer and the verifier, so what is written is what is checked)."""
from __future__ import annotations

from typing import Any

from ..catalog.format import format_value


def fmt(value: Any, unit: str) -> str:
    if unit in ("date", "text"):
        return "" if value is None else str(value)
    return format_value(value, unit)


def fmt_signed(value: Any, unit: str) -> str:
    """A change in a metric: always with a sign; for ratios the unit is percentage points."""
    if value is None:
        return "n/a"
    v = float(value)
    if unit == "currency":
        return f"{'+' if v >= 0 else '-'}${abs(v):,.2f}"
    if unit == "ratio":
        return f"{v * 100:+.2f} pp"
    if unit == "multiple":
        return f"{v:+.2f}x"
    if unit in ("count", "units"):
        return f"{v:+,.0f}" if v == int(v) else f"{v:+,.2f}"
    return f"{v:+,.2f}"


def fmt_pct_change(value: Any) -> str:
    """A relative change (0.125 -> +12.50%)."""
    return "n/a" if value is None else f"{float(value) * 100:+.2f}%"

def fmt_change_abs(value: Any, unit: str) -> str:
    """The size of a change without its sign (the sentence already says 'up' or 'down')."""
    if value is None:
        return "n/a"
    v = abs(float(value))
    if unit == "currency":
        return f"${v:,.2f}"
    if unit == "ratio":
        return f"{v * 100:.2f} pp"
    if unit == "multiple":
        return f"{v:.2f}x"
    if unit in ("count", "units"):
        return f"{v:,.0f}" if v == int(v) else f"{v:,.2f}"
    return f"{v:,.2f}"
