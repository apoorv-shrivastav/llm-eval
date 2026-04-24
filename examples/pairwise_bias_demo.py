"""Demonstrate that PairwiseJudgeScorer corrects for position bias.

We construct a deliberately position-biased fake judge (always picks whichever
response appears first), then run it both WITHOUT and WITH order-swap
mitigation. Without: the "candidate" wins 100% purely by virtue of being
shown first. With: the score collapses to 0.5 (tie), and the residual
position_bias_delta (1.0) exposes that the judge is unreliable on this case.

This is the bias-correction claim you can point a reviewer at.
"""

import asyncio
import json

from rich.console import Console
from rich.table import Table

from llm_eval.providers.base import Provider, Completion
from llm_eval.scorers.pairwise_judge import PairwiseJudgeScorer


class AlwaysPrefersFirstJudge(Provider):
    """Textbook position-biased judge — always picks whichever response is shown first."""

    def __init__(self):
        super().__init__(model="fake-biased-judge")

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        return Completion(
            text=json.dumps({"winner": "A", "reasoning": "first one looks fine"}),
            prompt_tokens=10,
            completion_tokens=5,
            model=self.model,
        )


async def main() -> None:
    console = Console()
    judge = AlwaysPrefersFirstJudge()

    unmitigated = PairwiseJudgeScorer(mitigate_position_bias=False)
    unmitigated._provider = judge
    r_bad = await unmitigated.score(
        "Summarise the article",
        "Candidate summary: the article is about X.",
        "Reference summary: the article is about X.",
    )

    mitigated = PairwiseJudgeScorer(mitigate_position_bias=True)
    mitigated._provider = judge
    r_good = await mitigated.score(
        "Summarise the article",
        "Candidate summary: the article is about X.",
        "Reference summary: the article is about X.",
    )

    table = Table(title="Position-bias demonstration")
    table.add_column("Setting")
    table.add_column("Candidate score", justify="right")
    table.add_column("Forward mean", justify="right")
    table.add_column("Reverse mean", justify="right")
    table.add_column("Bias Δ", justify="right")

    for label, r in [("unmitigated", r_bad), ("mitigated (swap + average)", r_good)]:
        m = r.metadata
        table.add_row(
            label,
            f"{r.score:.2f}",
            f"{m['forward_mean']:.2f}",
            f"{m['reverse_mean']:.2f}",
            f"{m['position_bias_delta']:.2f}",
        )
    console.print(table)

    console.print(
        "\n[bold]Reading:[/] the unmitigated judge declares the candidate a 100% winner "
        "purely from being in position A. Mitigation collapses the score to a tie (0.5) "
        "and the bias delta of 1.0 makes the judge's unreliability visible — so the "
        "operator knows to down-weight this case rather than trust a false signal."
    )


if __name__ == "__main__":
    asyncio.run(main())
