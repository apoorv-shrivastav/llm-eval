from __future__ import annotations

import math
import os
import re

from llm_eval.scorers.base import Scorer, ScorerResult


_WORD = re.compile(r"[a-z0-9]+")


def _tokens(s: str) -> list[str]:
    return _WORD.findall(s.lower())


def _bow_cosine(a: str, b: str) -> float:
    ta, tb = _tokens(a), _tokens(b)
    if not ta or not tb:
        return 0.0
    ca: dict[str, int] = {}
    cb: dict[str, int] = {}
    for t in ta:
        ca[t] = ca.get(t, 0) + 1
    for t in tb:
        cb[t] = cb.get(t, 0) + 1
    shared = set(ca) & set(cb)
    dot = sum(ca[t] * cb[t] for t in shared)
    na = math.sqrt(sum(v * v for v in ca.values()))
    nb = math.sqrt(sum(v * v for v in cb.values()))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


def _vec_cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        return 0.0
    return dot / (na * nb)


class SemanticScorer(Scorer):
    """Embedding-based cosine similarity with tiered backends.

    Backends, in priority order:
    1. ``backend="openai"`` — uses OpenAI's embedding API (requires OPENAI_API_KEY).
    2. ``backend="sentence-transformers"`` — local model, requires the optional extra.
    3. ``backend="bow"`` — pure-Python bag-of-words cosine, no dependencies.

    ``backend="auto"`` (default) picks the strongest available at construction time,
    preferring sentence-transformers when installed, then BOW. OpenAI is never
    auto-selected since it makes network calls.
    """

    name = "semantic"

    def __init__(
        self,
        model: str = "all-MiniLM-L6-v2",
        threshold: float = 0.0,
        backend: str = "auto",
    ):
        self.model_name = model
        self.threshold = threshold
        self.backend = backend
        self._st_model = None
        self._openai_client = None

        if backend in ("auto", "sentence-transformers"):
            try:
                from sentence_transformers import SentenceTransformer  # noqa

                self._st_model = SentenceTransformer(model)
                self._resolved_backend = "sentence-transformers"
                return
            except Exception:
                if backend == "sentence-transformers":
                    raise
        if backend == "openai":
            self._resolved_backend = "openai"
            return
        self._resolved_backend = "bow"

    async def _similarity(self, a: str, b: str) -> float:
        if self._resolved_backend == "sentence-transformers":
            from sentence_transformers import util

            emb = self._st_model.encode([a, b], convert_to_tensor=True)
            return float(util.cos_sim(emb[0], emb[1]).item())
        if self._resolved_backend == "openai":
            return await self._openai_similarity(a, b)
        return _bow_cosine(a, b)

    async def _openai_similarity(self, a: str, b: str) -> float:
        if self._openai_client is None:
            from openai import AsyncOpenAI

            self._openai_client = AsyncOpenAI(api_key=os.environ.get("OPENAI_API_KEY"))
        model = self.model_name if self.model_name.startswith("text-embedding") else "text-embedding-3-small"
        resp = await self._openai_client.embeddings.create(model=model, input=[a, b])
        return _vec_cosine(resp.data[0].embedding, resp.data[1].embedding)

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        if expected is None:
            return ScorerResult(score=0.0, reasoning="no expected value provided")
        sim = await self._similarity(output, expected)
        sim = max(0.0, min(1.0, sim))
        score = sim if sim >= self.threshold else 0.0
        return ScorerResult(
            score=score,
            reasoning=f"cosine similarity {sim:.3f} (threshold {self.threshold}, backend {self._resolved_backend})",
            metadata={"similarity": sim, "backend": self._resolved_backend},
        )
