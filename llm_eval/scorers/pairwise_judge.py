from __future__ import annotations

import asyncio
import json
import re
import statistics
from typing import Any

from llm_eval.providers.base import Provider
from llm_eval.scorers.base import Scorer, ScorerResult


DEFAULT_PAIRWISE_RUBRIC = (
    "You are comparing two candidate responses to the same input. "
    "Decide which response is better on correctness, faithfulness, and helpfulness — "
    "or whether they are roughly equivalent. Prefer factually accurate responses that "
    "directly answer the input and avoid hallucinations."
)


_WIN_SCORE = {"A": 1.0, "B": 0.0, "tie": 0.5}


def _flip(verdict: str) -> str:
    return {"A": "B", "B": "A", "tie": "tie"}.get(verdict, "tie")


class PairwiseJudgeScorer(Scorer):
    """Pairwise LLM-as-judge with position-bias mitigation.

    Compares the candidate output against a reference (passed via ``expected``)
    and returns a 0–1 score: 1.0 means the candidate reliably wins, 0.5 means
    tie, 0.0 means it reliably loses.

    Position bias — judges systematically prefer whichever response is shown
    first — is the single biggest known failure mode of pairwise judging
    (`Zheng et al. 2023 <https://arxiv.org/abs/2306.05685>`_). This scorer
    runs the judge on *both* orderings (candidate-first and reference-first)
    and averages the results. When ``samples > 1`` each ordering is also run
    multiple times at non-zero temperature for self-consistency.

    Metadata surfaced per case:

    * ``verdicts``: list of raw A/B/tie decisions (debuggable)
    * ``position_bias_delta``: how much the judge's verdict shifted purely
      from re-ordering — large values (>0.2) mean the judge is unreliable
      on this case regardless of the final averaged score
    * ``dimension_scores``: per-axis win rates if ``dimensions`` were supplied
    """

    name = "pairwise_judge"

    def __init__(
        self,
        provider: str = "anthropic",
        model: str = "claude-sonnet-4-6",
        rubric: str = DEFAULT_PAIRWISE_RUBRIC,
        max_tokens: int = 500,
        samples: int = 1,
        temperature: float = 0.0,
        cot: bool = True,
        mitigate_position_bias: bool = True,
        dimensions: list[str] | None = None,
    ):
        if samples < 1:
            raise ValueError("samples must be >= 1")
        if samples > 1 and temperature == 0.0:
            temperature = 0.7
        self.provider_name = provider
        self.model = model
        self.rubric = rubric
        self.max_tokens = max_tokens
        self.samples = samples
        self.temperature = temperature
        self.cot = cot
        self.mitigate_position_bias = mitigate_position_bias
        self.dimensions = dimensions
        self._provider: Provider | None = None

    def _get_provider(self) -> Provider:
        if self._provider is None:
            from llm_eval.providers import get_provider

            self._provider = get_provider(self.provider_name, self.model)
        return self._provider

    def _schema(self) -> str:
        if self.dimensions:
            per_dim = ", ".join(f'"{d}": "A"|"B"|"tie"' for d in self.dimensions)
            return (
                'Respond with JSON only: '
                f'{{"winner": "A"|"B"|"tie", "dimensions": {{{per_dim}}}, '
                '"reasoning": "<one to two sentences>"}}.'
            )
        return (
            'Respond with JSON only: '
            '{"winner": "A"|"B"|"tie", "reasoning": "<one to two sentences>"}.'
        )

    def _build_prompt(self, input: str, a: str, b: str) -> str:
        parts = [self.rubric]
        if self.cot:
            parts.append(
                "Think step-by-step: check each response's claims against the input, "
                "note factual errors, and only then decide. Put the reasoning in the "
                "'reasoning' field, concisely."
            )
        parts.append(self._schema())
        parts.append(f"### Input\n{input}")
        parts.append(f"### Response A\n{a}")
        parts.append(f"### Response B\n{b}")
        return "\n\n".join(parts)

    def _parse(self, text: str) -> tuple[str, dict[str, str], str]:
        m = re.search(r"\{.*\}", text, re.DOTALL)
        if not m:
            return "tie", {}, f"could not parse: {text[:120]!r}"
        try:
            data = json.loads(m.group(0))
        except Exception as e:
            return "tie", {}, f"parse error: {e}"
        winner = str(data.get("winner", "tie")).strip()
        if winner not in ("A", "B", "tie"):
            winner = "tie"
        reasoning = str(data.get("reasoning", ""))
        dims: dict[str, str] = {}
        if self.dimensions:
            raw = data.get("dimensions") or {}
            if isinstance(raw, dict):
                for d in self.dimensions:
                    v = str(raw.get(d, "tie")).strip()
                    dims[d] = v if v in ("A", "B", "tie") else "tie"
        return winner, dims, reasoning

    async def _one_trial(
        self, input: str, a: str, b: str
    ) -> tuple[str, dict[str, str], str, int]:
        provider = self._get_provider()
        prompt = self._build_prompt(input, a, b)
        completion = await provider.complete(
            prompt, max_tokens=self.max_tokens, temperature=self.temperature
        )
        verdict, dims, reasoning = self._parse(completion.text)
        return verdict, dims, reasoning, completion.total_tokens

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        if expected is None:
            return ScorerResult(
                score=0.0,
                reasoning="pairwise_judge requires 'expected' as the reference output",
            )

        # Orderings: (candidate=A, reference=B), then swap. After swapping we
        # remap the verdict back into candidate-space so scores are comparable.
        forward_trials = [self._one_trial(input, output, expected) for _ in range(self.samples)]
        reverse_trials = (
            [self._one_trial(input, expected, output) for _ in range(self.samples)]
            if self.mitigate_position_bias
            else []
        )
        results = await asyncio.gather(*forward_trials, *reverse_trials)
        forward = results[: self.samples]
        reverse = results[self.samples:]

        forward_verdicts = [r[0] for r in forward]
        reverse_verdicts_candidate_space = [_flip(r[0]) for r in reverse]
        all_candidate_verdicts = forward_verdicts + reverse_verdicts_candidate_space

        candidate_score = statistics.fmean(_WIN_SCORE[v] for v in all_candidate_verdicts)

        forward_mean = statistics.fmean(_WIN_SCORE[v] for v in forward_verdicts) if forward_verdicts else 0.5
        reverse_mean = (
            statistics.fmean(_WIN_SCORE[v] for v in reverse_verdicts_candidate_space)
            if reverse_verdicts_candidate_space
            else forward_mean
        )
        position_bias_delta = abs(forward_mean - reverse_mean)

        dim_scores: dict[str, float] = {}
        if self.dimensions:
            for d in self.dimensions:
                fwd = [_WIN_SCORE[r[1].get(d, "tie")] for r in forward]
                rev = [_WIN_SCORE[_flip(r[1].get(d, "tie"))] for r in reverse]
                all_d = fwd + rev
                dim_scores[d] = statistics.fmean(all_d) if all_d else 0.5

        tokens = sum(r[3] for r in results)
        reasoning = "; ".join(r[2] for r in results if r[2])[:500]

        metadata: dict[str, Any] = {
            "judge_model": self.model,
            "judge_provider": self.provider_name,
            "tokens": tokens,
            "samples": self.samples,
            "verdicts": all_candidate_verdicts,
            "forward_mean": forward_mean,
            "reverse_mean": reverse_mean,
            "position_bias_delta": position_bias_delta,
            "mitigated": self.mitigate_position_bias,
        }
        if dim_scores:
            metadata["dimension_scores"] = dim_scores

        return ScorerResult(score=candidate_score, reasoning=reasoning, metadata=metadata)
