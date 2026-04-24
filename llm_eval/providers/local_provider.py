from __future__ import annotations

from typing import Callable

from llm_eval.providers.base import Provider, Completion


class LocalProvider(Provider):
    """Deterministic local/mock provider, useful for tests and offline dev.

    By default echoes the prompt. Pass a callable via `responder` to customise.
    """

    def __init__(
        self,
        model: str = "local-echo",
        responder: Callable[[str], str] | None = None,
        **kwargs,
    ):
        super().__init__(model, **kwargs)
        self.responder = responder or (lambda p: p)

    async def complete(self, prompt: str, *, max_tokens: int = 1024, temperature: float = 0.0) -> Completion:
        text = self.responder(prompt)
        return Completion(
            text=text,
            prompt_tokens=len(prompt.split()),
            completion_tokens=len(text.split()),
            model=self.model,
        )
