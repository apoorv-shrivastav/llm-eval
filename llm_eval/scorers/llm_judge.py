from __future__ import annotations

import asyncio
import json
import re
import statistics
from typing import Any

from llm_eval.providers.base import Provider
from llm_eval.scorers.base import Scorer, ScorerResult


# The single-score default rubric. Kept terse on purpose — judges do better
# with specific criteria than with prose essays.
DEFAULT_RUBRIC = (
    "You are grading an LLM output against a reference answer. "
    "Score 0.0 (completely wrong) to 1.0 (perfect) on correctness and faithfulness. "
    "Hallucinations, contradictions, and invented facts should pull the score sharply down."
)


def _cot_block() -> str:
    return (
        "Think step-by-step before you answer. Identify the claims in the candidate, "
        "check each against the reference and input, then decide the score. "
        "Put your reasoning in the 'reasoning' field, concisely."
    )


def _single_score_schema() -> str:
    return 'Respond with JSON only: {"score": <float 0-1>, "reasoning": "<one to two sentences>"}.'


def _multi_dim_schema(dimensions: list[str]) -> str:
    keys = ", ".join(f'"{d}": <0-1>' for d in dimensions)
    return (
        f'For each dimension ({", ".join(dimensions)}), score 0.0 to 1.0 on that axis only. '
        f'Respond with JSON only: {{"dimensions": {{{keys}}}, "reasoning": "<one to two sentences>"}}.'
    )


class LLMJudgeScorer(Scorer):
    """LLM-as-judge scorer with bias-mitigation features.

    Features beyond a naive judge:

    * **Self-consistency sampling**: when ``samples > 1`` the judge is queried
      multiple times at a non-zero temperature and scores are averaged. The
      sample variance is surfaced in ``metadata["score_stdev"]`` so callers
      can flag low-confidence gradings.
    * **Chain-of-thought**: ``cot=True`` (default) asks the judge to reason
      before committing to a score. Well-documented to improve judge calibration.
    * **Multi-dimensional rubrics**: pass ``dimensions=["faithfulness", "relevance"]``
      to force per-axis scoring; the final score is their mean and each axis
      score is kept in ``metadata["dimension_scores"]`` for drill-down.
    """

    name = "llm_judge"

    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-6",
        rubric: str = DEFAULT_RUBRIC,
        max_tokens: int = 500,
        samples: int = 1,
        temperature: float = 0.0,
        cot: bool = True,
        dimensions: list[str] | None = None,
    ):
        if samples < 1:
            raise ValueError("samples must be >= 1")
        if samples > 1 and temperature == 0.0:
            # Sampling with temperature=0 produces identical samples — a
            # common silent footgun.
            temperature = 0.7
        self.provider_name = provider
        self.model = model
        self.rubric = rubric
        self.max_tokens = max_tokens
        self.samples = samples
        self.temperature = temperature
        self.cot = cot
        self.dimensions = dimensions
        self._provider: Provider | None = None

    def _get_provider(self) -> Provider:
        if self._provider is None:
            from llm_eval.providers import get_provider

            self._provider = get_provider(self.provider_name, self.model)
        return self._provider

    def _build_prompt(self, input: str, output: str, expected: str | None) -> str:
        schema = _multi_dim_schema(self.dimensions) if self.dimensions else _single_score_schema()
        parts = [self.rubric]
        if self.cot:
            parts.append(_cot_block())
        parts.append(schema)
        exp = expected if expected is not None else "(no reference — judge on the rubric alone)"
        parts.append(f"### Input\n{input}")
        parts.append(f"### Candidate output\n{output}")
        parts.append(f"### Reference\n{exp}")
        return "\n\n".join(parts)

    def _parse(self, text: str) -> tuple[float, str, dict[str, float]]:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return 0.0, f"could not parse judge response: {text[:120]!r}", {}
        try:
            data = json.loads(m.group(0))
        except Exception as e:
            return 0.0, f"parse error: {e}", {}
        reasoning = str(data.get("reasoning", ""))
        if self.dimensions:
            dims = data.get("dimensions") or {}
            if not isinstance(dims, dict):
                return 0.0, f"expected 'dimensions' dict, got {type(dims).__name__}", {}
            scores = {
                d: max(0.0, min(1.0, float(dims.get(d, 0.0))))
                for d in self.dimensions
            }
            avg = statistics.fmean(scores.values()) if scores else 0.0
            return avg, reasoning, scores
        try:
            score = max(0.0, min(1.0, float(data.get("score", 0.0))))
        except (TypeError, ValueError):
            return 0.0, f"non-numeric score: {data.get('score')!r}", {}
        return score, reasoning, {}

    async def _one_sample(self, prompt: str) -> tuple[float, str, dict[str, float], int]:
        provider = self._get_provider()
        completion = await provider.complete(
            prompt, max_tokens=self.max_tokens, temperature=self.temperature
        )
        score, reasoning, dims = self._parse(completion.text)
        return score, reasoning, dims, completion.total_tokens

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        prompt = self._build_prompt(input, output, expected)
        results = await asyncio.gather(*[self._one_sample(prompt) for _ in range(self.samples)])
        scores = [r[0] for r in results]
        mean_score = statistics.fmean(scores)
        stdev = statistics.pstdev(scores) if len(scores) > 1 else 0.0

        dim_scores: dict[str, float] = {}
        if self.dimensions:
            for d in self.dimensions:
                per_sample = [r[2].get(d, 0.0) for r in results]
                dim_scores[d] = statistics.fmean(per_sample) if per_sample else 0.0

        reasoning = "; ".join(r[1] for r in results if r[1])[:500]
        total_tokens = sum(r[3] for r in results)

        metadata: dict[str, Any] = {
            "judge_model": self.model,
            "judge_provider": self.provider_name,
            "tokens": total_tokens,
            "samples": self.samples,
            "score_stdev": stdev,
            "score_samples": scores,
        }
        if dim_scores:
            metadata["dimension_scores"] = dim_scores
        return ScorerResult(score=mean_score, reasoning=reasoning, metadata=metadata)
