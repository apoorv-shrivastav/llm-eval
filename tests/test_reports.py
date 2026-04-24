import pytest

from llm_eval.config import SuiteConfig
from llm_eval.datasets.schemas import EvalCase
from llm_eval.providers import LocalProvider
from llm_eval.runner import Runner
from llm_eval.reports import compare_runs, write_json, load_run


async def _run_with(responder, cases):
    suite = SuiteConfig(
        name="t",
        models=[],
        scorers=[{"type": "exact_match"}],
        cases=cases,
    )
    provider = LocalProvider(model="m", responder=responder)
    return await Runner(suite, providers=[provider]).run()


@pytest.mark.asyncio
async def test_compare_detects_regression():
    cases = [
        EvalCase(id="a", input="a", expected="a"),
        EvalCase(id="b", input="b", expected="b"),
    ]
    good = await _run_with(lambda p: p, cases)

    def bad(p):
        return "a" if "a" in p else "WRONG"

    worse = await _run_with(bad, cases)
    report = compare_runs(good, worse, threshold=0.05)
    assert report.has_regressions
    regressed_ids = {c.case_id for c in report.regressions}
    assert "b" in regressed_ids
    assert any(md.delta < 0 for md in report.model_deltas)


@pytest.mark.asyncio
async def test_compare_no_regression_when_equal():
    cases = [EvalCase(id="a", input="a", expected="a")]
    r1 = await _run_with(lambda p: p, cases)
    r2 = await _run_with(lambda p: p, cases)
    report = compare_runs(r1, r2)
    assert not report.has_regressions


@pytest.mark.asyncio
async def test_json_roundtrip(tmp_path):
    cases = [EvalCase(id="a", input="a", expected="a")]
    run = await _run_with(lambda p: p, cases)
    path = tmp_path / "run.json"
    write_json(run, path)
    loaded = load_run(path)
    assert loaded.suite_name == run.suite_name
    assert loaded.cases[0].score == run.cases[0].score


@pytest.mark.asyncio
async def test_new_failure_flag():
    cases = [EvalCase(id="a", input="a", expected="a")]
    good = await _run_with(lambda p: "a", cases)
    bad = await _run_with(lambda p: "z", cases)
    report = compare_runs(good, bad, threshold=0.05)
    assert len(report.new_failures) == 1
    assert report.new_failures[0].case_id == "a"
