"""Pydantic models of the catalog file."""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Unit = Literal["currency", "count", "units", "ratio", "multiple"]
GRAINS = ("day", "week", "month", "quarter", "year")


class TableDef(BaseModel):
    name: str
    description: str = ""
    pii_columns: list[str] = Field(default_factory=list)


class DimensionDef(BaseModel):
    name: str
    description: str = ""
    type: Literal["string", "number", "date"] = "string"
    synonyms: list[str] = Field(default_factory=list)
    values: list[str] = Field(default_factory=list)       # the governed vocabulary (may be empty)


class JoinDef(BaseModel):
    alias: str
    table: str
    on: str


class EntityDef(BaseModel):
    name: str
    table: str
    description: str = ""
    time_column: str
    joins: list[JoinDef] = Field(default_factory=list)
    dimensions: dict[str, str] = Field(default_factory=dict)   # dimension name -> SQL expression


class MetricDef(BaseModel):
    name: str
    description: str
    kind: Literal["simple", "derived"] = "simple"
    entity: str | None = None            # simple metrics only
    expression: str                       # simple: one aggregate over f/alias columns; derived: arithmetic over metrics
    unit: Unit = "count"
    synonyms: list[str] = Field(default_factory=list)
    owner: str = "unassigned"
    certified: bool = False
    tags: list[str] = Field(default_factory=list)
    caveats: str = ""
