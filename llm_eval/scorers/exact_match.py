from __future__ import annotations

from llm_eval.scorers.base import Scorer, ScorerResult


class ExactMatchScorer(Scorer):
    name = "exact_match"

    def __init__(self, case_sensitive: bool = False, strip: bool = True):
        self.case_sensitive = case_sensitive
        self.strip = strip

    def _norm(self, s: str) -> str:
        if self.strip:
            s = s.strip()
        if not self.case_sensitive:
            s = s.lower()
        return s

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        if expected is None:
            return ScorerResult(score=0.0, reasoning="no expected value provided")
        match = self._norm(output) == self._norm(expected)
        return ScorerResult(
            score=1.0 if match else 0.0,
            reasoning="exact match" if match else "mismatch",
            metadata={"case_sensitive": self.case_sensitive},
        )
