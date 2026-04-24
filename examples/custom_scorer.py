"""Example: write a custom scorer and plug it into a Runner."""

import asyncio

from llm_eval.scorers.base import Scorer, ScorerResult
from llm_eval.config import SuiteConfig
from llm_eval.datasets.schemas import EvalCase
from llm_eval.providers import LocalProvider
from llm_eval.runner import Runner
from llm_eval.reports import render_console


class JSONShapeScorer(Scorer):
    """Score 1.0 if output is valid JSON with all required keys, else 0."""

    name = "json_shape"

    def __init__(self, required_keys: list[str]):
        self.required_keys = required_keys

    async def score(self, input: str, output: str, expected) -> ScorerResult:
        import json

        try:
            data = json.loads(output)
        except Exception as e:
            return ScorerResult(score=0.0, reasoning=f"invalid JSON: {e}")
        missing = [k for k in self.required_keys if k not in data]
        if missing:
            return ScorerResult(score=0.0, reasoning=f"missing keys: {missing}")
        return ScorerResult(score=1.0, reasoning="all required keys present")


def main() -> None:
    provider = LocalProvider(
        model="shape-mock",
        responder=lambda _: '{"name": "ada", "age": 36}',
    )
    suite = SuiteConfig(
        name="custom-scorer-demo",
        models=[],
        scorers=[],
        cases=[EvalCase(id="shape-001", input="emit a user object", expected=None)],
    )
    runner = Runner(
        suite,
        providers=[provider],
        scorer=JSONShapeScorer(required_keys=["name", "age"]),
    )
    result = asyncio.run(runner.run())
    render_console(result)


if __name__ == "__main__":
    main()
