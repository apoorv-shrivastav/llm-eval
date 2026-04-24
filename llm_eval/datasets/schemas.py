from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field


class EvalCase(BaseModel):
    id: str
    input: str
    expected: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    tags: list[str] = Field(default_factory=list)


class EvalSuite(BaseModel):
    name: str
    description: str = ""
    cases: list[EvalCase]
