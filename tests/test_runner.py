import pytest

from llm_eval.config import SuiteConfig
from llm_eval.datasets.schemas import EvalCase
from llm_eval.providers import LocalProvider
from llm_eval.runner import Runner


@pytest.mark.asyncio
async def test_runner_basic():
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[
            EvalCase(id="a", input="hello", expected="hello", tags=["easy"]),
            EvalCase(id="b", input="hello", expected="world"),
        ],
        concurrency=2,
    )
    runner = Runner(suite, providers=[LocalProvider(model="echo")])
    result = await runner.run()
    assert len(result.cases) == 2
    scores = {c.case_id: c.score for c in result.cases}
    assert scores["a"] == 1.0
    assert scores["b"] == 0.0
    assert len(result.summaries) == 1
    assert result.summaries[0].mean_score == 0.5
    assert result.summaries[0].tag_scores.get("easy") == 1.0


@pytest.mark.asyncio
async def test_runner_multi_model():
    suite = SuiteConfig(
        name="multi",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[EvalCase(id="a", input="x", expected="x")],
    )
    provider_a = LocalProvider(model="good", responder=lambda p: "x")
    provider_b = LocalProvider(model="bad", responder=lambda p: "y")
    result = await Runner(suite, providers=[provider_a, provider_b]).run()
    labels = {c.model_label for c in result.cases}
    assert len(labels) == 2


@pytest.mark.asyncio
async def test_runner_prompt_template_uses_metadata():
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        prompt_template="ctx={context}; q={input}",
        cases=[
            EvalCase(
                id="a",
                input="who",
                expected="ctx=foo; q=who",
                metadata={"context": "foo"},
            )
        ],
    )
    result = await Runner(suite, providers=[LocalProvider(model="echo")]).run()
    assert result.cases[0].score == 1.0


@pytest.mark.asyncio
async def test_runner_prompt_template_missing_key_surfaces_error():
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        prompt_template="{missing_key}",
        cases=[EvalCase(id="a", input="x", expected="x")],
    )
    result = await Runner(suite, providers=[LocalProvider(model="echo")]).run()
    assert result.cases[0].error is not None
    assert "missing_key" in result.cases[0].error


@pytest.mark.asyncio
async def test_runner_summary_has_latency_and_error_count():
    def mixed(p):
        if "bad" in p:
            raise RuntimeError("boom")
        return p

    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[
            EvalCase(id="a", input="good", expected="good"),
            EvalCase(id="b", input="bad", expected="bad"),
        ],
    )
    result = await Runner(suite, providers=[LocalProvider(model="m", responder=mixed)]).run()
    s = result.summaries[0]
    assert s.n_errors == 1
    assert s.n_cases == 2
    assert s.p50_latency_ms >= 0
    assert s.p95_latency_ms >= s.p50_latency_ms


@pytest.mark.asyncio
async def test_runner_progress_callback():
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[
            EvalCase(id=f"c{i}", input="x", expected="x") for i in range(5)
        ],
    )
    seen: list[tuple[int, int]] = []

    def cb(done: int, total: int) -> None:
        seen.append((done, total))

    await Runner(
        suite,
        providers=[LocalProvider(model="echo")],
        progress_callback=cb,
    ).run()
    assert seen[-1] == (5, 5)


@pytest.mark.asyncio
async def test_runner_results_ordered_by_submission_not_completion():
    """Under concurrency, slow cases must not reorder results.

    The runner uses asyncio.as_completed for live progress but should emit
    results in submission order (cases × models) so JSON diffs are stable.
    """
    import asyncio

    order = ["first", "second", "third", "fourth"]
    delays = {"first": 0.04, "second": 0.01, "third": 0.03, "fourth": 0.0}

    class DelayedProvider(LocalProvider):
        async def complete(self, prompt, *, max_tokens=1024, temperature=0.0):
            for marker, d in delays.items():
                if marker in prompt:
                    await asyncio.sleep(d)
                    break
            return await super().complete(prompt, max_tokens=max_tokens, temperature=temperature)

    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        concurrency=4,
        cases=[EvalCase(id=name, input=name, expected=name) for name in order],
    )
    result = await Runner(suite, providers=[DelayedProvider(model="m")]).run()
    assert [c.case_id for c in result.cases] == order


@pytest.mark.asyncio
async def test_runner_multi_model_results_ordered():
    """Results should be ordered case × model, preserving suite-declared model order."""
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[
            EvalCase(id="a", input="x", expected="x"),
            EvalCase(id="b", input="x", expected="x"),
        ],
    )
    p1 = LocalProvider(model="alpha", responder=lambda p: "x")
    p2 = LocalProvider(model="beta", responder=lambda p: "x")
    result = await Runner(suite, providers=[p1, p2]).run()
    assert [(c.case_id, c.model_label) for c in result.cases] == [
        ("a", "local:alpha"),
        ("a", "local:beta"),
        ("b", "local:alpha"),
        ("b", "local:beta"),
    ]
    assert [s.model_label for s in result.summaries] == ["local:alpha", "local:beta"]


@pytest.mark.asyncio
async def test_runner_no_providers_raises():
    """A suite with no models and no injected providers must fail loudly, not silently."""
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[EvalCase(id="a", input="x", expected="x")],
    )
    with pytest.raises(ValueError, match="no providers"):
        await Runner(suite).run()


@pytest.mark.asyncio
async def test_runner_passes_rendered_prompt_to_scorer():
    """Judge scorers need the same context the model saw. For RAG-style suites,
    that context lives in metadata and is only merged in during prompt rendering."""
    captured: list[str] = []

    class CapturingScorer:
        name = "cap"

        async def score(self, input, output, expected):
            from llm_eval.scorers.base import ScorerResult
            captured.append(input)
            return ScorerResult(score=1.0, reasoning="")

    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[],
        prompt_template="Q: {input} | CTX: {context}",
        cases=[EvalCase(id="a", input="who", metadata={"context": "acme founded 2014"})],
    )
    await Runner(
        suite,
        providers=[LocalProvider(model="m", responder=lambda p: "done")],
        scorer=CapturingScorer(),
    ).run()
    assert captured == ["Q: who | CTX: acme founded 2014"]


@pytest.mark.asyncio
async def test_runner_nested_judge_tokens_counted():
    """Judge tokens inside a nested composite must roll up into total_tokens
    and cost_usd, not get silently dropped one level below top-level."""
    from llm_eval.scorers.base import Scorer, ScorerResult

    class FakeJudge(Scorer):
        name = "llm_judge"

        async def score(self, input, output, expected):
            return ScorerResult(
                score=0.5,
                reasoning="",
                metadata={
                    "judge_model": "claude-sonnet-4-6",
                    "tokens": 1000,
                },
            )

    from llm_eval.scorers.composite import CompositeScorer
    inner = CompositeScorer(scorers=[("judge", FakeJudge())])
    outer = CompositeScorer(scorers=[("inner", inner)])

    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[],
        cases=[EvalCase(id="a", input="x", expected="x")],
    )
    result = await Runner(
        suite,
        providers=[LocalProvider(model="m")],
        scorer=outer,
    ).run()
    case = result.cases[0]
    assert case.judge_tokens == 1000
    assert case.cost_usd > 0
    assert result.summaries[0].total_tokens >= 1000


def test_run_result_has_schema_version():
    """New JSON files carry a schema_version for future migration safety."""
    from llm_eval.runner import RunResult, SCHEMA_VERSION
    r = RunResult(
        suite_name="x", started_at="a", finished_at="b", cases=[], summaries=[],
    )
    assert r.schema_version == SCHEMA_VERSION


@pytest.mark.asyncio
async def test_runner_without_scorer_raises():
    suite = SuiteConfig(name="t", models=[], scorers=[], cases=[EvalCase(id="a", input="x")])
    with pytest.raises(ValueError, match="no scorers"):
        await Runner(suite, providers=[LocalProvider(model="echo")]).run()


@pytest.mark.asyncio
async def test_runner_handles_errors():
    def boom(_p):
        raise RuntimeError("nope")

    suite = SuiteConfig(
        name="err",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=[EvalCase(id="a", input="x", expected="x")],
    )
    result = await Runner(suite, providers=[LocalProvider(model="bad", responder=boom)]).run()
    assert result.cases[0].error is not None
    assert result.cases[0].score == 0.0
