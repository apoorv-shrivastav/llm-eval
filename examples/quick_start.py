"""Minimal programmatic run against the mock local provider — no API keys needed."""

import asyncio

from llm_eval.config import SuiteConfig
from llm_eval.datasets.schemas import EvalCase
from llm_eval.providers import LocalProvider
from llm_eval.runner import Runner
from llm_eval.reports import render_console


def main() -> None:
    responses = {
        "cap-france": "The capital of France is Paris.",
        "cap-japan": "Tokyo.",
    }

    def responder(prompt: str) -> str:
        for key, answer in responses.items():
            if key in prompt:
                return answer
        return "I don't know."

    suite = SuiteConfig(
        name="demo",
        models=[],
        scorers=[{"type": "semantic", "threshold": 0.0}],
        cases=[
            EvalCase(id="cap-france", input="cap-france: What is the capital of France?", expected="Paris"),
            EvalCase(id="cap-japan", input="cap-japan: What is the capital of Japan?", expected="Tokyo"),
        ],
        concurrency=2,
    )
    runner = Runner(suite, providers=[LocalProvider(model="local-demo", responder=responder)])
    result = asyncio.run(runner.run())
    render_console(result)


if __name__ == "__main__":
    main()
