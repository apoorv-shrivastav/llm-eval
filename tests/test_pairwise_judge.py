"""Tests that demonstrate the bias-mitigation claims of PairwiseJudgeScorer.

These tests use deterministic fake judges whose behavior encodes a specific
bias pattern. The scorer's job is to correct for that bias; the tests check
it does.
"""

import json

import pytest

from llm_eval.providers.base import Provider, Completion
from llm_eval.scorers.pairwise_judge import PairwiseJudgeScorer


class ScriptedJudge(Provider):
    """Judge that responds based on a caller-supplied function."""

    def __init__(self, decide, model: str = "claude-sonnet-4-6"):
        super().__init__(model=model)
        self.decide = decide
        self.calls: list[str] = []

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        self.calls.append(prompt)
        verdict = self.decide(prompt)
        reply = json.dumps({"winner": verdict, "reasoning": "scripted"})
        return Completion(text=reply, prompt_tokens=10, completion_tokens=5, model=self.model)


def _attach(scorer: PairwiseJudgeScorer, provider: Provider) -> PairwiseJudgeScorer:
    scorer._provider = provider
    return scorer


# ----------------- position bias tests -----------------


def _always_prefers_A(_prompt: str) -> str:
    return "A"


@pytest.mark.asyncio
async def test_pure_position_bias_is_neutralised():
    """A judge that always picks whichever response is shown first should, after
    order-swap mitigation, produce a 0.5 (tie) score — not a win for either side."""
    scorer = _attach(PairwiseJudgeScorer(mitigate_position_bias=True), ScriptedJudge(_always_prefers_A))
    r = await scorer.score("q", "candidate", "reference")
    assert r.score == 0.5
    assert r.metadata["position_bias_delta"] == 1.0
    # Surfaces the bias so operators can see it
    assert r.metadata["forward_mean"] == 1.0
    assert r.metadata["reverse_mean"] == 0.0


@pytest.mark.asyncio
async def test_without_mitigation_position_bias_is_visible():
    scorer = _attach(
        PairwiseJudgeScorer(mitigate_position_bias=False),
        ScriptedJudge(_always_prefers_A),
    )
    r = await scorer.score("q", "candidate", "reference")
    assert r.score == 1.0
    assert r.metadata["mitigated"] is False


# ----------------- genuine preference is preserved -----------------


def _content_based_prefers_candidate(prompt: str) -> str:
    """Decide based on content, not position. Candidate is genuinely better."""
    a_block = prompt.split("### Response A\n", 1)[1].split("\n\n### Response B", 1)[0]
    return "A" if "candidate" in a_block else "B"


@pytest.mark.asyncio
async def test_genuine_win_is_preserved_after_mitigation():
    scorer = _attach(
        PairwiseJudgeScorer(mitigate_position_bias=True),
        ScriptedJudge(_content_based_prefers_candidate),
    )
    r = await scorer.score("q", "candidate", "reference")
    assert r.score == 1.0
    assert r.metadata["position_bias_delta"] == 0.0


def _content_based_prefers_reference(prompt: str) -> str:
    a_block = prompt.split("### Response A\n", 1)[1].split("\n\n### Response B", 1)[0]
    return "A" if "reference" in a_block else "B"


@pytest.mark.asyncio
async def test_genuine_loss_is_preserved_after_mitigation():
    scorer = _attach(
        PairwiseJudgeScorer(mitigate_position_bias=True),
        ScriptedJudge(_content_based_prefers_reference),
    )
    r = await scorer.score("q", "candidate", "reference")
    assert r.score == 0.0


# ----------------- mixed / partial bias -----------------


class SometimesBiasedJudge(Provider):
    """Alternates between content-based and position-biased decisions."""

    def __init__(self):
        super().__init__(model="claude-sonnet-4-6")
        self.i = 0

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        a_block = prompt.split("### Response A\n", 1)[1].split("\n\n### Response B", 1)[0]
        if self.i % 2 == 0:
            verdict = "A" if "candidate" in a_block else "B"  # content-based
        else:
            verdict = "A"  # position-biased
        self.i += 1
        return Completion(
            text=json.dumps({"winner": verdict, "reasoning": "s"}),
            prompt_tokens=10,
            completion_tokens=5,
            model=self.model,
        )


@pytest.mark.asyncio
async def test_partial_bias_delta_is_reported():
    scorer = _attach(
        PairwiseJudgeScorer(samples=2, mitigate_position_bias=True),
        SometimesBiasedJudge(),
    )
    r = await scorer.score("q", "candidate", "reference")
    # Some bias present so forward and reverse disagree on some calls.
    assert 0.0 < r.metadata["position_bias_delta"] <= 1.0


# ----------------- required expected -----------------


@pytest.mark.asyncio
async def test_requires_expected():
    scorer = _attach(PairwiseJudgeScorer(), ScriptedJudge(_always_prefers_A))
    r = await scorer.score("q", "cand", None)
    assert r.score == 0.0
    assert "requires" in r.reasoning.lower()


# ----------------- self-consistency sampling -----------------


class FlipFlopJudge(Provider):
    """Alternates A / B on successive calls."""

    def __init__(self):
        super().__init__(model="claude-sonnet-4-6")
        self.i = 0

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        verdict = "A" if self.i % 2 == 0 else "B"
        self.i += 1
        return Completion(
            text=json.dumps({"winner": verdict, "reasoning": "flip"}),
            prompt_tokens=10,
            completion_tokens=5,
            model=self.model,
        )


@pytest.mark.asyncio
async def test_self_consistency_averages_flipflop_judge():
    scorer = _attach(
        PairwiseJudgeScorer(samples=4, mitigate_position_bias=True),
        FlipFlopJudge(),
    )
    r = await scorer.score("q", "candidate", "reference")
    # 4 forward + 4 reverse = 8 calls alternating A/B in candidate-space (with flip).
    # Flaky judge averages towards 0.5.
    assert 0.25 <= r.score <= 0.75
    assert r.metadata["samples"] == 4


# ----------------- dimensions -----------------


def _dim_judge(prompt: str) -> str:
    # Return a structured multi-dim verdict; overall winner A but not on every axis.
    return json.dumps({
        "winner": "A",
        "dimensions": {"accuracy": "A", "conciseness": "tie"},
        "reasoning": "ok",
    })


class DimJudge(Provider):
    def __init__(self):
        super().__init__(model="claude-sonnet-4-6")

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        return Completion(
            text=_dim_judge(prompt), prompt_tokens=10, completion_tokens=5, model=self.model
        )


@pytest.mark.asyncio
async def test_dimensions_tracked_per_axis():
    scorer = _attach(
        PairwiseJudgeScorer(
            dimensions=["accuracy", "conciseness"],
            mitigate_position_bias=True,
        ),
        DimJudge(),
    )
    r = await scorer.score("q", "candidate", "reference")
    dims = r.metadata["dimension_scores"]
    # Judge always says A on accuracy regardless of position → with mitigation
    # (A→B on swap), accuracy should average to 0.5.
    assert dims["accuracy"] == 0.5
    # Judge always says tie on conciseness → should stay 0.5.
    assert dims["conciseness"] == 0.5
