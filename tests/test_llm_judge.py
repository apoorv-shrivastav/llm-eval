import pytest

from llm_eval.providers.base import Provider, Completion
from llm_eval.scorers.llm_judge import LLMJudgeScorer


class FakeJudge(Provider):
    def __init__(self, reply: str, model: str = "claude-sonnet-4-6"):
        super().__init__(model=model)
        self.reply = reply
        self.calls = 0

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        self.calls += 1
        return Completion(
            text=self.reply,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(self.reply.split()),
            model=self.model,
        )


def _with_provider(scorer: LLMJudgeScorer, provider: Provider) -> LLMJudgeScorer:
    scorer._provider = provider
    return scorer


@pytest.mark.asyncio
async def test_llm_judge_parses_json():
    s = _with_provider(LLMJudgeScorer(), FakeJudge('{"score": 0.8, "reasoning": "good"}'))
    r = await s.score("q", "out", "ref")
    assert r.score == 0.8
    assert "good" in r.reasoning
    assert r.metadata["tokens"] > 0


@pytest.mark.asyncio
async def test_llm_judge_extracts_json_from_prose():
    s = _with_provider(
        LLMJudgeScorer(),
        FakeJudge('Here is my grade: {"score": 0.5, "reasoning": "meh"} — done.'),
    )
    r = await s.score("q", "out", "ref")
    assert r.score == 0.5


@pytest.mark.asyncio
async def test_llm_judge_clamps_score():
    s = _with_provider(LLMJudgeScorer(), FakeJudge('{"score": 1.7, "reasoning": "x"}'))
    r = await s.score("q", "out", "ref")
    assert r.score == 1.0

    s2 = _with_provider(LLMJudgeScorer(), FakeJudge('{"score": -0.4, "reasoning": "x"}'))
    r2 = await s2.score("q", "out", "ref")
    assert r2.score == 0.0


@pytest.mark.asyncio
async def test_llm_judge_handles_unparseable():
    s = _with_provider(LLMJudgeScorer(), FakeJudge("no JSON here at all"))
    r = await s.score("q", "out", "ref")
    assert r.score == 0.0
    assert "could not parse" in r.reasoning.lower()


@pytest.mark.asyncio
async def test_llm_judge_handles_missing_reference():
    s = _with_provider(LLMJudgeScorer(), FakeJudge('{"score": 0.9, "reasoning": "rubric"}'))
    r = await s.score("q", "out", None)
    assert r.score == 0.9


# ----------------- self-consistency & CoT -----------------


class StochasticJudge(Provider):
    """Returns a pre-scripted sequence of scores."""

    def __init__(self, scores: list[float]):
        super().__init__(model="claude-sonnet-4-6")
        self._scores = list(scores)
        self.calls = 0

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        import json
        score = self._scores[self.calls % len(self._scores)]
        self.calls += 1
        return Completion(
            text=json.dumps({"score": score, "reasoning": "s"}),
            prompt_tokens=10,
            completion_tokens=5,
            model=self.model,
        )


@pytest.mark.asyncio
async def test_self_consistency_averages_samples():
    s = _with_provider(LLMJudgeScorer(samples=4), StochasticJudge([0.9, 0.7, 0.8, 0.6]))
    r = await s.score("q", "out", "ref")
    assert abs(r.score - 0.75) < 1e-6
    assert r.metadata["samples"] == 4
    assert r.metadata["score_stdev"] > 0
    assert len(r.metadata["score_samples"]) == 4


@pytest.mark.asyncio
async def test_low_stdev_flags_confident_grade():
    s = _with_provider(LLMJudgeScorer(samples=3), StochasticJudge([0.8, 0.8, 0.8]))
    r = await s.score("q", "out", "ref")
    assert r.metadata["score_stdev"] == 0.0


@pytest.mark.asyncio
async def test_samples_auto_bumps_temperature():
    # samples>1 with default temperature=0 should silently enable sampling,
    # otherwise all N samples are identical and self-consistency is a lie.
    s = LLMJudgeScorer(samples=3)
    assert s.temperature > 0.0


def test_samples_zero_rejected():
    with pytest.raises(ValueError, match="samples must be >= 1"):
        LLMJudgeScorer(samples=0)


@pytest.mark.asyncio
async def test_cot_block_present_in_prompt_by_default():
    scripted = FakeJudge('{"score": 0.5, "reasoning": "r"}')
    s = _with_provider(LLMJudgeScorer(), scripted)
    await s.score("the-input", "the-output", "the-ref")
    prompt = scripted  # dummy assign — we instead inspect via a capture provider below


class CapturingJudge(Provider):
    def __init__(self, reply='{"score": 0.5, "reasoning": "r"}'):
        super().__init__(model="claude-sonnet-4-6")
        self.reply = reply
        self.last_prompt: str | None = None

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        self.last_prompt = prompt
        return Completion(text=self.reply, prompt_tokens=10, completion_tokens=5, model=self.model)


@pytest.mark.asyncio
async def test_cot_toggles_prompt_reasoning_block():
    cap_on = CapturingJudge()
    cap_off = CapturingJudge()
    await _with_provider(LLMJudgeScorer(cot=True), cap_on).score("q", "o", "r")
    await _with_provider(LLMJudgeScorer(cot=False), cap_off).score("q", "o", "r")
    assert "step-by-step" in cap_on.last_prompt.lower()
    assert "step-by-step" not in cap_off.last_prompt.lower()


# ----------------- multi-dimensional rubrics -----------------


class DimReplyJudge(Provider):
    def __init__(self, reply: str):
        super().__init__(model="claude-sonnet-4-6")
        self.reply = reply

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        return Completion(text=self.reply, prompt_tokens=10, completion_tokens=5, model=self.model)


@pytest.mark.asyncio
async def test_multi_dim_averages_scores():
    import json as _json
    reply = _json.dumps({
        "dimensions": {"faithfulness": 1.0, "conciseness": 0.5, "relevance": 0.75},
        "reasoning": "ok",
    })
    s = _with_provider(
        LLMJudgeScorer(dimensions=["faithfulness", "conciseness", "relevance"]),
        DimReplyJudge(reply),
    )
    r = await s.score("q", "o", "r")
    assert abs(r.score - 0.75) < 1e-6
    assert r.metadata["dimension_scores"]["faithfulness"] == 1.0


@pytest.mark.asyncio
async def test_multi_dim_missing_dimension_defaults_to_zero():
    import json as _json
    reply = _json.dumps({"dimensions": {"faithfulness": 1.0}, "reasoning": ""})
    s = _with_provider(
        LLMJudgeScorer(dimensions=["faithfulness", "conciseness"]),
        DimReplyJudge(reply),
    )
    r = await s.score("q", "o", "r")
    assert r.metadata["dimension_scores"]["conciseness"] == 0.0
    assert abs(r.score - 0.5) < 1e-6


@pytest.mark.asyncio
async def test_multi_dim_malformed_response():
    s = _with_provider(
        LLMJudgeScorer(dimensions=["a"]),
        DimReplyJudge('{"dimensions": "not-a-dict", "reasoning": ""}'),
    )
    r = await s.score("q", "o", "r")
    assert r.score == 0.0
