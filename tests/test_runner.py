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
