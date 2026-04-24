from llm_eval.scorers.base import Scorer, ScorerResult
from llm_eval.scorers.exact_match import ExactMatchScorer
from llm_eval.scorers.regex import RegexScorer
from llm_eval.scorers.semantic import SemanticScorer
from llm_eval.scorers.llm_judge import LLMJudgeScorer
from llm_eval.scorers.pairwise_judge import PairwiseJudgeScorer
from llm_eval.scorers.composite import CompositeScorer

__all__ = [
    "Scorer",
    "ScorerResult",
    "ExactMatchScorer",
    "RegexScorer",
    "SemanticScorer",
    "LLMJudgeScorer",
    "PairwiseJudgeScorer",
    "CompositeScorer",
    "build_scorer",
    "REGISTRY",
]


REGISTRY: dict[str, type[Scorer]] = {
    "exact_match": ExactMatchScorer,
    "regex": RegexScorer,
    "semantic": SemanticScorer,
    "llm_judge": LLMJudgeScorer,
    "pairwise_judge": PairwiseJudgeScorer,
}


def build_scorer(spec: dict) -> Scorer:
    """Instantiate a scorer from a dict spec (as parsed from YAML)."""
    if not isinstance(spec, dict) or "type" not in spec:
        raise ValueError(f"scorer spec must be a dict with a 'type' field, got: {spec!r}")
    spec = dict(spec)
    type_ = spec.pop("type")
    spec.pop("name", None)
    if type_ == "composite":
        sub_specs = spec.pop("scorers", [])
        weights = spec.pop("weights", {})
        subs = [(s.get("name", s.get("type", "unnamed")), build_scorer(s)) for s in sub_specs]
        return CompositeScorer(scorers=subs, weights=weights, **spec)
    cls = REGISTRY.get(type_)
    if cls is None:
        known = sorted(REGISTRY.keys()) + ["composite"]
        raise ValueError(f"unknown scorer type {type_!r}; known types: {known}")
    return cls(**spec)
