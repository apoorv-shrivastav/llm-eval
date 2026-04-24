from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass


# USD per 1K tokens. Rough defaults — override in config for accuracy.
PRICE_TABLE: dict[str, tuple[float, float]] = {
    "gpt-4o": (0.005, 0.015),
    "gpt-4o-mini": (0.00015, 0.0006),
    "gpt-4.1": (0.002, 0.008),
    "claude-opus-4-7": (0.015, 0.075),
    "claude-sonnet-4-6": (0.003, 0.015),
    "claude-haiku-4-5": (0.00025, 0.00125),
}


@dataclass
class Completion:
    text: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    def cost_usd(self) -> float:
        price = PRICE_TABLE.get(self.model)
        if not price:
            return 0.0
        p_in, p_out = price
        return (self.prompt_tokens / 1000) * p_in + (self.completion_tokens / 1000) * p_out


class Provider(ABC):
    def __init__(self, model: str, **kwargs):
        self.model = model
        self.kwargs = kwargs

    @abstractmethod
    async def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> Completion:
        ...

    @property
    def label(self) -> str:
        return f"{self.__class__.__name__.replace('Provider', '').lower()}:{self.model}"
