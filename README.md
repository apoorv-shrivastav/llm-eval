# llm-eval

**Most teams ship LLMs without systematic evaluation.** They prompt-engineer until the happy path looks good, push to production, and discover regressions the way their users do — through broken outputs, silent quality drift, and angry support tickets.

`llm-eval` is a practical tool for data scientists and ML engineers who need to evaluate LLM outputs in production. It makes it easy to **define test suites, score outputs, compare models side-by-side, and catch regressions before they hit users.**

This is not a research framework. There are no exotic metrics, no academic benchmarks, no leaderboards. It's a CLI and a small Python library that answers three questions:

1. Does the model still do what I expect on my cases?
2. Is model A better than model B for my task?
3. Did my latest prompt change make things worse somewhere I wasn't looking?

---

## Why evaluation matters

LLM behavior is non-deterministic, model providers push silent updates, and prompt changes have non-local effects. "It worked when I tested it" is not a quality bar. A thin, living test suite — run on every prompt change, every model bump, every release — is the cheapest insurance against regressions you can buy.

The bar is low. Even 20 well-chosen test cases with mixed scorers (exact match on extracted fields, semantic similarity on summaries, LLM-as-judge on open-ended generations) will catch the vast majority of real regressions. `llm-eval` is designed to make that first 20 cheap to write and the 500th cheap to maintain.

---

## What makes this different

The eval space is crowded. What `llm-eval` optimises for — and what most frameworks skip — is **trustworthy LLM-as-judge scoring**. A judge that looks at your output and returns "0.87" is worthless if:

- It gave a different score last week (**inconsistency**)
- It would have scored your competitor's output higher purely because they went first (**position bias**)
- You have no way to know whether "0.87" meant "faithful and concise" or "faithful but wordy" (**no dimensionality**)

`llm-eval`'s judge scorers address all three:

**`llm_judge`** — single-output grading with:
- `samples=N` self-consistency sampling (auto-enables temperature so samples actually differ; surfaces `score_stdev` so you can flag unreliable gradings)
- `cot=True` chain-of-thought reasoning (default on)
- `dimensions=[...]` multi-axis rubrics with per-axis scores in metadata

**`pairwise_judge`** — A/B preference grading between a candidate and reference output, with:
- `mitigate_position_bias=True` (default) — runs both orderings and averages, neutralising the single biggest known failure mode of pairwise judging ([Zheng et al. 2023](https://arxiv.org/abs/2306.05685))
- `position_bias_delta` in metadata — *exposes* how unreliable the judge was on each case even after mitigation, so you can triage them
- Same `samples` + `dimensions` support as above

Run `python examples/pairwise_bias_demo.py` for a one-screen demonstration — a deliberately biased judge scores the candidate 1.00 unmitigated, 0.50 mitigated, and the bias-delta makes the unreliability visible.

---

## Installation

```bash
pip install llm-eval

# with semantic scorer (local embeddings)
pip install "llm-eval[semantic]"

# dev
pip install "llm-eval[dev]"
```

Python 3.10+ required. Set `OPENAI_API_KEY` and/or `ANTHROPIC_API_KEY` in your environment for the respective providers.

---

## Quickstart

Define a suite in YAML:

```yaml
# eval_suites/summarization.yaml
name: news-summarization
description: Short-form news summarization quality

models:
  - provider: openai
    model: gpt-4o-mini
  - provider: anthropic
    model: claude-haiku-4-5

concurrency: 8

scorers:
  - type: composite
    weights:
      semantic: 0.7
      llm_judge: 0.3
    scorers:
      - name: semantic
        type: semantic
        threshold: 0.75
      - name: llm_judge
        type: llm_judge
        provider: anthropic
        model: claude-sonnet-4-6
        rubric: |
          Score 0-1 on faithfulness and conciseness.
          Penalize hallucinations heavily.

cases:
  - id: reuters-001
    input: "Summarize in one sentence: [...article text...]"
    expected: "The Fed raised rates by 25bps citing persistent inflation."
    tags: [finance, short]
```

Run it:

```bash
llm-eval run eval_suites/summarization.yaml --output runs/2026-04-23.json
```

Compare against yesterday's baseline:

```bash
llm-eval compare runs/2026-04-22.json runs/2026-04-23.json --threshold 0.05
```

Render a report:

```bash
llm-eval report runs/2026-04-23.json
```

Dry-check a suite (schema, scorer specs, prompt-template variable coverage):

```bash
llm-eval validate eval_suites/summarization.yaml
```

Iterate on a subset while developing:

```bash
llm-eval run eval_suites/summarization.yaml --tag finance --model gpt-4o-mini
```

---

## Example console output (described)

The `report` command renders a Rich table: one row per case, columns for each model, cells colored green (≥0.8), yellow (0.5–0.8), red (<0.5). Failed cases show `ERR` instead of a score. A summary panel below shows per-model aggregate score, error count, p50/p95 latency, total tokens, and estimated cost — followed by per-tag score breakdowns. `compare` adds a model-delta table with `▲`/`▼` arrows and a regressions table that lists each dropped case with flags (`regression`, `new-failure`) and exits non-zero when regressions are detected so it slots straight into CI.

---

## Scorers

| Scorer        | Use when                                                                   |
|---------------|----------------------------------------------------------------------------|
| `exact_match` | Extractive tasks, classification, deterministic outputs.                   |
| `regex`       | Format checks ("must contain JSON with fields x, y"), structural checks.  |
| `semantic`    | Summarization, paraphrase, open-ended but expected-answer-shaped tasks. Tiered backends: `sentence-transformers` (local), OpenAI embeddings (`backend: openai`), or a zero-dependency bag-of-words fallback. |
| `llm_judge`   | Open-ended generation where you can write a rubric but not a gold answer. Supports self-consistency sampling, CoT, multi-dimensional rubrics. |
| `pairwise_judge` | A/B preference between candidate and a reference output. Position-bias-mitigated by default. |
| `composite`   | Weighted combination — the default for anything non-trivial.              |

---

## Writing a custom scorer

All scorers inherit from `llm_eval.scorers.base.Scorer` and return a `ScorerResult`:

```python
from llm_eval.scorers.base import Scorer, ScorerResult

class StartsWithScorer(Scorer):
    name = "starts_with"

    def __init__(self, prefix: str):
        self.prefix = prefix

    async def score(self, input: str, output: str, expected: str | None) -> ScorerResult:
        ok = output.strip().startswith(self.prefix)
        return ScorerResult(
            score=1.0 if ok else 0.0,
            reasoning=f"Output {'starts' if ok else 'does not start'} with {self.prefix!r}",
            metadata={"prefix": self.prefix},
        )
```

Register it in your suite via a Python entry point or by passing it to `Runner` directly. See `examples/custom_scorer.py`.

---

## Regression detection

`llm-eval compare baseline.json candidate.json` produces a diff:

- **Aggregate delta** per model — overall score drop/gain.
- **Per-case regressions** — cases that dropped by more than `--threshold` (default 0.05).
- **New failures** — cases scoring below 0.5 in candidate that were ≥0.5 in baseline.
- **Exit code non-zero** on regression → wire it into CI.

```bash
llm-eval compare baseline.json candidate.json --threshold 0.1 || exit 1
```

---

## Cost tracking

Every run records tokens (prompt + completion) and estimated cost using a built-in price table per model. Totals appear in the report; per-case tokens are in the JSON output.

---

## Project layout

See `llm_eval/` for the library, `eval_suites/` for worked examples (summarization, classification, RAG retrieval quality), and `examples/quick_start.py` for a minimal programmatic run.
