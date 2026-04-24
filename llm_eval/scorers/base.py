from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from pydantic import BaseModel, Field


class ScorerResult(BaseModel):
    score: float = Field(ge=0.0, le=1.0)
    reasoning: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)


class Scorer(ABC):
    name: str = "scorer"

    @abstractmethod
    async def score(
        self,
        input: str,
        output: str,
        expected: str | None,
    ) -> ScorerResult:
        ...
