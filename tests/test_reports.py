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
async def test_dropped_candidate_cases_flagged_as_regression():
    """A case present in baseline but missing from candidate must count as a regression.

    Previously compare_runs only iterated over candidate keys, which let a
    partial/empty candidate compare 'clean' against a fuller baseline.
    """
    full = [EvalCase(id="a", input="a", expected="a"), EvalCase(id="b", input="b", expected="b")]
    baseline = await _run_with(lambda p: p, full)
    partial = await _run_with(lambda p: p, [full[0]])
    report = compare_runs(baseline, partial)
    assert report.has_regressions
    dropped_ids = {d.case_id for d in report.dropped_cases}
    assert dropped_ids == {"b"}
    assert report.dropped_cases[0].baseline_score == 1.0


@pytest.mark.asyncio
async def test_empty_candidate_vs_full_baseline_is_regression():
    """The degenerate case: the candidate produced no results at all."""
    baseline = await _run_with(lambda p: p, [EvalCase(id="a", input="a", expected="a")])
    empty = baseline.model_copy(update={"cases": [], "summaries": []})
    report = compare_runs(baseline, empty)
    assert report.has_regressions
    assert len(report.dropped_cases) == 1


@pytest.mark.asyncio
async def test_added_candidate_cases_are_not_regressions():
    baseline = await _run_with(lambda p: p, [EvalCase(id="a", input="a", expected="a")])
    expanded = await _run_with(
        lambda p: p,
        [
            EvalCase(id="a", input="a", expected="a"),
            EvalCase(id="new", input="new", expected="new"),
        ],
    )
    report = compare_runs(baseline, expanded)
    assert not report.has_regressions
    assert any(entry.startswith("new@") for entry in report.added_cases)


@pytest.mark.asyncio
async def test_new_failure_flag():
    cases = [EvalCase(id="a", input="a", expected="a")]
    good = await _run_with(lambda p: "a", cases)
    bad = await _run_with(lambda p: "z", cases)
    report = compare_runs(good, bad, threshold=0.05)
    assert len(report.new_failures) == 1
    assert report.new_failures[0].case_id == "a"
