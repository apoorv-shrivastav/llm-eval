from __future__ import annotations

import re

from llm_eval.scorers.base import Scorer, ScorerResult


class RegexScorer(Scorer):
    name = "regex"

    def __init__(self, pattern: str, flags: int = 0, must_match: bool = True):
        self.pattern = pattern
        self.regex = re.compile(pattern, flags)
        self.must_match = must_match

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        matched = self.regex.search(output) is not None
        ok = matched if self.must_match else not matched
        verb = "matched" if matched else "did not match"
        expectation = "required" if self.must_match else "forbidden"
        return ScorerResult(
            score=1.0 if ok else 0.0,
            reasoning=f"{expectation} pattern {self.pattern!r} {verb}",
            metadata={"pattern": self.pattern, "matched": matched, "must_match": self.must_match},
        )
