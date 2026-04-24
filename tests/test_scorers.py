import pytest

from llm_eval.scorers import (
    ExactMatchScorer,
    RegexScorer,
    SemanticScorer,
    CompositeScorer,
    build_scorer,
)


@pytest.mark.asyncio
async def test_exact_match_case_insensitive():
    s = ExactMatchScorer()
    r = await s.score("q", "Paris", "paris")
    assert r.score == 1.0


@pytest.mark.asyncio
async def test_exact_match_mismatch():
    s = ExactMatchScorer()
    r = await s.score("q", "London", "Paris")
    assert r.score == 0.0


@pytest.mark.asyncio
async def test_regex_match():
    s = RegexScorer(pattern=r"\d{4}-\d{2}-\d{2}")
    assert (await s.score("q", "on 2024-01-02 something happened", None)).score == 1.0
    assert (await s.score("q", "no date here", None)).score == 0.0


@pytest.mark.asyncio
async def test_regex_must_not_match():
    s = RegexScorer(pattern=r"ERROR", must_match=False)
    assert (await s.score("q", "all good", None)).score == 1.0
    assert (await s.score("q", "ERROR: boom", None)).score == 0.0


@pytest.mark.asyncio
async def test_semantic_fallback():
    s = SemanticScorer()
    r = await s.score("q", "the quick brown fox", "the quick brown fox")
    assert r.score > 0.9

    r2 = await s.score("q", "unrelated text alpha", "completely different beta")
    assert r2.score < 0.5


class _HalfScorer:
    name = "half"

    async def score(self, *_args, **_kw):
        from llm_eval.scorers.base import ScorerResult
        return ScorerResult(score=0.5, reasoning="fixed")


@pytest.mark.asyncio
async def test_composite_weighted():
    comp = CompositeScorer(
        scorers=[("exact", ExactMatchScorer()), ("half", _HalfScorer())],
        weights={"exact": 1.0, "half": 1.0},
    )
    r = await comp.score("q", "same", "same")
    assert abs(r.score - 0.75) < 1e-6
    assert "components" in r.metadata


@pytest.mark.asyncio
async def test_composite_no_weights_is_mean():
    comp = CompositeScorer(
        scorers=[("exact", ExactMatchScorer()), ("half", _HalfScorer())],
    )
    r = await comp.score("q", "same", "same")
    assert abs(r.score - 0.75) < 1e-6


@pytest.mark.asyncio
async def test_composite_components_include_metadata():
    comp = CompositeScorer(scorers=[("half", _HalfScorer())])
    r = await comp.score("q", "o", "e")
    assert "components" in r.metadata
    assert "metadata" in r.metadata["components"]["half"]


@pytest.mark.asyncio
async def test_regex_reasoning_wording():
    must = RegexScorer(pattern=r"ok")
    r_ok = await must.score("q", "all ok", None)
    assert "required" in r_ok.reasoning and "matched" in r_ok.reasoning
    r_miss = await must.score("q", "nope", None)
    assert "did not match" in r_miss.reasoning

    forbidden = RegexScorer(pattern=r"ERROR", must_match=False)
    r_ok2 = await forbidden.score("q", "clean", None)
    assert "forbidden" in r_ok2.reasoning


@pytest.mark.asyncio
async def test_exact_match_no_expected():
    r = await ExactMatchScorer().score("q", "out", None)
    assert r.score == 0.0


def test_build_scorer_dispatch():
    s = build_scorer({"type": "exact_match"})
    assert s.name == "exact_match"
    s2 = build_scorer({"type": "regex", "pattern": "foo"})
    assert s2.name == "regex"


def test_build_scorer_unknown_type():
    with pytest.raises(ValueError, match="unknown scorer type"):
        build_scorer({"type": "nope"})


def test_build_scorer_rejects_non_dict():
    with pytest.raises(ValueError, match="must be a dict"):
        build_scorer("exact_match")  # type: ignore[arg-type]


def test_build_composite():
    s = build_scorer({
        "type": "composite",
        "weights": {"a": 2, "b": 1},
        "scorers": [
            {"name": "a", "type": "exact_match"},
            {"name": "b", "type": "regex", "pattern": "x"},
        ],
    })
    assert s.name == "composite"
