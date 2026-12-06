"""Exception hierarchy. Every error carries a machine-readable code, a human message and optional
suggestions, so the API, CLI and agents can all report it the same way."""
from __future__ import annotations

from typing import Any


class MetricMindError(Exception):
    code = "error"

    def __init__(self, message: str, *, suggestions: list[str] | None = None,
                 detail: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.suggestions = suggestions or []
        self.detail = detail or {}

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message,
                "suggestions": self.suggestions, "detail": self.detail}


class CatalogError(MetricMindError):
    code = "catalog_error"


class UnknownMetric(MetricMindError):
    code = "unknown_metric"


class UnknownDimension(MetricMindError):
    code = "unknown_dimension"


class InvalidQuery(MetricMindError):
    code = "invalid_query"


class QueryTimeout(MetricMindError):
    code = "query_timeout"


class QueryFailed(MetricMindError):
    code = "query_failed"


class PolicyViolation(MetricMindError):
    code = "policy_violation"


class AccessDenied(MetricMindError):
    code = "access_denied"


class LLMError(MetricMindError):
    code = "llm_error"


class ToolError(MetricMindError):
    code = "tool_error"


class VerificationFailed(MetricMindError):
    code = "verification_failed"
