from __future__ import annotations

import asyncio
import statistics
import time
from datetime import datetime, timezone
from typing import Any, Awaitable, Callable

from pydantic import BaseModel, Field

from llm_eval.config import SuiteConfig, ModelConfig
from llm_eval.datasets.schemas import EvalCase
from llm_eval.providers import get_provider
from llm_eval.providers.base import Provider, Completion, PRICE_TABLE
from llm_eval.scorers import build_scorer
from llm_eval.scorers.base import Scorer, ScorerResult


SCHEMA_VERSION = "1"


class CaseResult(BaseModel):
    case_id: str
    model_label: str
    input: str
    output: str
    expected: str | None
    score: float
    scorer_results: dict[str, dict[str, Any]]
    prompt_tokens: int
    completion_tokens: int
    judge_tokens: int = 0
    cost_usd: float
    latency_ms: float
    tags: list[str] = Field(default_factory=list)
    error: str | None = None


class ModelSummary(BaseModel):
    model_label: str
    n_cases: int
    n_errors: int
    mean_score: float
    p50_latency_ms: float
    p95_latency_ms: float
    max_latency_ms: float
    total_tokens: int
    total_cost_usd: float
    tag_scores: dict[str, float] = Field(default_factory=dict)


class RunResult(BaseModel):
    schema_version: str = SCHEMA_VERSION
    suite_name: str
    started_at: str
    finished_at: str
    cases: list[CaseResult]
    summaries: list[ModelSummary]

    def to_json(self, indent: int | None = 2) -> str:
        return self.model_dump_json(indent=indent)


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        raise KeyError(key)


class Runner:
    """Orchestrates an eval run across one or more models."""

    def __init__(
        self,
        suite: SuiteConfig,
        providers: list[Provider] | None = None,
        scorer: Scorer | None = None,
        progress_callback: Callable[[int, int], Awaitable[None] | None] | None = None,
    ):
        self.suite = suite
        self._providers = providers
        self._scorer = scorer
        self._progress_callback = progress_callback

    def _build_providers(self) -> list[tuple[ModelConfig, Provider]]:
        if self._providers is not None:
            return [
                (ModelConfig(provider="custom", model=p.model, label=p.label), p)
                for p in self._providers
            ]
        return [(mc, get_provider(mc.provider, mc.model)) for mc in self.suite.models]

    def _build_scorer(self) -> Scorer:
        if self._scorer is not None:
            return self._scorer
        specs = self.suite.scorers
        if not specs:
            raise ValueError("suite has no scorers configured and no scorer was supplied")
        if len(specs) == 1:
            return build_scorer(specs[0])
        return build_scorer({"type": "composite", "scorers": specs, "weights": {}})

    def _format_prompt(self, case: EvalCase) -> str:
        tmpl = self.suite.prompt_template
        if not tmpl:
            return case.input
        try:
            return tmpl.format_map(_SafeFormatDict(input=case.input, **case.metadata))
        except KeyError as e:
            raise KeyError(
                f"prompt_template references {{{e.args[0]}}} but case {case.id!r} "
                f"has no such key (input or metadata)."
            ) from None

    @staticmethod
    def _walk_components(components: dict[str, Any]):
        """Yield every component entry, recursing into nested composites.

        Composite scorers store nested components under
        ``entry['metadata']['components']``; the top-level walk misses them.
        """
        for entry in components.values():
            if not isinstance(entry, dict):
                continue
            yield entry
            meta = entry.get("metadata")
            if isinstance(meta, dict):
                nested = meta.get("components")
                if isinstance(nested, dict):
                    yield from Runner._walk_components(nested)

    @staticmethod
    def _judge_tokens_from_components(components: dict[str, Any]) -> int:
        total = 0
        for entry in Runner._walk_components(components):
            meta = entry.get("metadata")
            if isinstance(meta, dict) and isinstance(meta.get("tokens"), int):
                # Only count entries that actually came from a judge call.
                # Judge metadata carries a 'judge_model' key; semantic/regex
                # scorers do not set 'tokens'.
                if "judge_model" in meta:
                    total += meta["tokens"]
        return total

    @staticmethod
    def _judge_cost_from_components(components: dict[str, Any]) -> float:
        total = 0.0
        for entry in Runner._walk_components(components):
            meta = entry.get("metadata")
            if not isinstance(meta, dict):
                continue
            tokens = meta.get("tokens")
            model = meta.get("judge_model")
            if isinstance(tokens, int) and isinstance(model, str) and model in PRICE_TABLE:
                _, out_rate = PRICE_TABLE[model]
                total += (tokens / 1000) * out_rate
        return total

    async def _run_one(
        self,
        case: EvalCase,
        mc: ModelConfig,
        provider: Provider,
        scorer: Scorer,
        sem: asyncio.Semaphore,
    ) -> CaseResult:
        label = mc.label or provider.label
        async with sem:
            start = time.perf_counter()
            try:
                prompt = self._format_prompt(case)
                comp: Completion = await provider.complete(
                    prompt,
                    max_tokens=mc.max_tokens,
                    temperature=mc.temperature,
                )
                latency_ms = (time.perf_counter() - start) * 1000
                # Pass the rendered prompt (not case.input) so judge scorers
                # see the same context the model saw — critical for RAG-style
                # suites where metadata carries the context.
                scorer_res: ScorerResult = await scorer.score(prompt, comp.text, case.expected)
                components = scorer_res.metadata.get("components") or {
                    scorer.name: {
                        "score": scorer_res.score,
                        "reasoning": scorer_res.reasoning,
                        "metadata": scorer_res.metadata,
                    }
                }
                judge_tokens = self._judge_tokens_from_components(components)
                judge_cost = self._judge_cost_from_components(components)
                return CaseResult(
                    case_id=case.id,
                    model_label=label,
                    input=case.input,
                    output=comp.text,
                    expected=case.expected,
                    score=scorer_res.score,
                    scorer_results=components,
                    prompt_tokens=comp.prompt_tokens,
                    completion_tokens=comp.completion_tokens,
                    judge_tokens=judge_tokens,
                    cost_usd=comp.cost_usd() + judge_cost,
                    latency_ms=latency_ms,
                    tags=case.tags,
                )
            except Exception as e:
                latency_ms = (time.perf_counter() - start) * 1000
                return CaseResult(
                    case_id=case.id,
                    model_label=label,
                    input=case.input,
                    output="",
                    expected=case.expected,
                    score=0.0,
                    scorer_results={},
                    prompt_tokens=0,
                    completion_tokens=0,
                    judge_tokens=0,
                    cost_usd=0.0,
                    latency_ms=latency_ms,
                    tags=case.tags,
                    error=f"{type(e).__name__}: {e}",
                )

    async def run(self) -> RunResult:
        started_at = datetime.now(timezone.utc).isoformat()
        cases = self.suite.resolved_cases()
        providers = self._build_providers()
        if not providers:
            raise ValueError(
                "no providers to run against — suite has no models and no "
                "providers were supplied to Runner()"
            )
        scorer = self._build_scorer()
        sem = asyncio.Semaphore(max(1, self.suite.concurrency))

        # Build an explicit submission order so results can be sorted back
        # into (case, model) order after concurrent execution. Progress is
        # still tracked live via as_completed.
        ordered: list[tuple[int, EvalCase, ModelConfig, Provider]] = []
        for case_idx, case in enumerate(cases):
            for model_idx, (mc, prov) in enumerate(providers):
                ordered.append((case_idx * len(providers) + model_idx, case, mc, prov))
        model_label_order = [mc.label or prov.label for mc, prov in providers]

        async def _indexed(idx: int, case: EvalCase, mc: ModelConfig, prov: Provider) -> tuple[int, CaseResult]:
            return idx, await self._run_one(case, mc, prov, scorer, sem)

        tasks = [asyncio.create_task(_indexed(idx, c, mc, p)) for idx, c, mc, p in ordered]
        total = len(tasks)
        collected: list[tuple[int, CaseResult]] = []
        for i, coro in enumerate(asyncio.as_completed(tasks), start=1):
            collected.append(await coro)
            if self._progress_callback is not None:
                res = self._progress_callback(i, total)
                if asyncio.iscoroutine(res):
                    await res

        collected.sort(key=lambda t: t[0])
        results = [r for _, r in collected]

        summaries = _summarise(results, model_label_order)
        return RunResult(
            suite_name=self.suite.name,
            started_at=started_at,
            finished_at=datetime.now(timezone.utc).isoformat(),
            cases=results,
            summaries=summaries,
        )


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    k = (len(xs) - 1) * pct
    lo, hi = int(k), min(int(k) + 1, len(xs) - 1)
    return xs[lo] + (xs[hi] - xs[lo]) * (k - lo)


def _summarise(results: list[CaseResult], model_order: list[str] | None = None) -> list[ModelSummary]:
    by_model: dict[str, list[CaseResult]] = {}
    for r in results:
        by_model.setdefault(r.model_label, []).append(r)

    # Preserve suite-declared model order when provided; fall back to
    # insertion order for any labels that slipped through (custom providers, etc.).
    if model_order:
        ordered_labels = [m for m in model_order if m in by_model]
        for label in by_model:
            if label not in ordered_labels:
                ordered_labels.append(label)
    else:
        ordered_labels = list(by_model)

    out: list[ModelSummary] = []
    for label in ordered_labels:
        rs = by_model[label]
        scores = [r.score for r in rs]
        latencies = [r.latency_ms for r in rs]
        tag_scores: dict[str, list[float]] = {}
        for r in rs:
            for t in r.tags:
                tag_scores.setdefault(t, []).append(r.score)
        out.append(ModelSummary(
            model_label=label,
            n_cases=len(rs),
            n_errors=sum(1 for r in rs if r.error),
            mean_score=statistics.fmean(scores) if scores else 0.0,
            p50_latency_ms=_percentile(latencies, 0.5),
            p95_latency_ms=_percentile(latencies, 0.95),
            max_latency_ms=max(latencies) if latencies else 0.0,
            total_tokens=sum(r.prompt_tokens + r.completion_tokens + r.judge_tokens for r in rs),
            total_cost_usd=sum(r.cost_usd for r in rs),
            tag_scores={t: statistics.fmean(v) for t, v in tag_scores.items()},
        ))
    return out
