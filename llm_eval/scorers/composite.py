from __future__ import annotations

import asyncio

from llm_eval.scorers.base import Scorer, ScorerResult


class CompositeScorer(Scorer):
    """Weighted combination of multiple scorers.

    Sub-scorers run concurrently. Final score is the weight-normalised sum.
    Missing weights default to 1.0 so a weightless composite is a simple mean.
    """

    name = "composite"

    def __init__(
        self,
        scorers: list[tuple[str, Scorer]],
        weights: dict[str, float] | None = None,
    ):
        self.scorers = scorers
        self.weights = weights or {}

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        results = await asyncio.gather(
            *[s.score(input, output, expected) for _, s in self.scorers]
        )
        total_w = 0.0
        weighted = 0.0
        per: dict[str, dict] = {}
        for (name, _), res in zip(self.scorers, results):
            w = float(self.weights.get(name, 1.0))
            total_w += w
            weighted += w * res.score
            per[name] = {
                "score": res.score,
                "weight": w,
                "reasoning": res.reasoning,
                "metadata": res.metadata,
            }
        final = weighted / total_w if total_w > 0 else 0.0
        return ScorerResult(
            score=final,
            reasoning="; ".join(f"{n}={p['score']:.2f}" for n, p in per.items()),
            metadata={"components": per},
        )
