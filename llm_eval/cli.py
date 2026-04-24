from __future__ import annotations

import asyncio
import sys
from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.progress import (
    BarColumn,
    MofNCompleteColumn,
    Progress,
    TextColumn,
    TimeElapsedColumn,
)

from llm_eval import __version__
from llm_eval.config import SuiteConfig, ModelConfig
from llm_eval.datasets.schemas import EvalCase
from llm_eval.runner import Runner
from llm_eval.reports import render_console, write_json, load_run, compare_runs
from llm_eval.reports.comparison import render_comparison
from llm_eval.scorers import build_scorer


app = typer.Typer(
    help="llm-eval — systematic LLM output evaluation.",
    no_args_is_help=True,
)
console = Console()


def _version_callback(value: bool) -> None:
    if value:
        console.print(f"llm-eval {__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: Optional[bool] = typer.Option(
        None, "--version", callback=_version_callback, is_eager=True, help="Show version and exit."
    ),
) -> None: ...


def _filter_suite(
    suite: SuiteConfig,
    tags: list[str] | None,
    case_ids: list[str] | None,
    models: list[str] | None,
) -> SuiteConfig:
    cases = suite.resolved_cases()
    if tags:
        tagset = set(tags)
        cases = [c for c in cases if tagset & set(c.tags)]
    if case_ids:
        idset = set(case_ids)
        cases = [c for c in cases if c.id in idset]
    filtered_models = suite.models
    if models:
        mset = set(models)
        filtered_models = [
            m for m in suite.models
            if (m.label or f"{m.provider}:{m.model}") in mset or m.model in mset
        ]
    new = suite.model_copy(update={"cases": cases, "cases_path": None, "models": filtered_models})
    new.source_path = suite.source_path
    return new


@app.command()
def run(
    suite: Path = typer.Argument(..., exists=True, readable=True, help="YAML suite config."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Write run JSON to path."),
    quiet: bool = typer.Option(False, "--quiet", "-q", help="Suppress console report."),
    compact: bool = typer.Option(False, "--compact", help="Write compact (non-indented) JSON."),
    tag: list[str] = typer.Option([], "--tag", help="Only run cases carrying any of these tags."),
    case_id: list[str] = typer.Option([], "--case-id", help="Only run these case IDs."),
    model: list[str] = typer.Option([], "--model", help="Only run these model labels/names."),
    no_progress: bool = typer.Option(False, "--no-progress", help="Disable progress bar."),
):
    """Run an eval suite."""
    cfg = SuiteConfig.from_yaml(suite)
    cfg = _filter_suite(cfg, tag, case_id, model)
    cases = cfg.resolved_cases()
    n_cases = len(cases)
    n_models = len(cfg.models)

    if n_models == 0:
        console.print("[yellow]No models configured (or all filtered out); nothing to run.[/]")
        raise typer.Exit(code=2)
    if n_cases == 0:
        console.print("[yellow]No cases matched the filters; nothing to run.[/]")
        raise typer.Exit(code=2)

    total = n_cases * n_models

    if no_progress:
        result = asyncio.run(Runner(cfg).run())
    else:
        with Progress(
            TextColumn("[bold blue]{task.description}"),
            BarColumn(),
            MofNCompleteColumn(),
            TimeElapsedColumn(),
            console=console,
            transient=True,
        ) as progress:
            task_id = progress.add_task(f"Running {cfg.name}", total=total)

            def cb(done: int, _total: int) -> None:
                progress.update(task_id, completed=done)

            result = asyncio.run(Runner(cfg, progress_callback=cb).run())

    if output:
        write_json(result, output, indent=None if compact else 2)
        console.print(f"[dim]Wrote run to {output}[/]")
    if not quiet:
        render_console(result)


@app.command()
def compare(
    baseline: Path = typer.Argument(..., exists=True, readable=True),
    candidate: Path = typer.Argument(..., exists=True, readable=True),
    threshold: float = typer.Option(0.05, "--threshold", "-t", help="Regression threshold."),
    fail_on_regression: bool = typer.Option(
        True, "--fail-on-regression/--no-fail-on-regression",
        help="Exit non-zero if regressions detected.",
    ),
):
    """Compare two eval runs and flag regressions."""
    base = load_run(baseline)
    cand = load_run(candidate)
    report = compare_runs(base, cand, threshold=threshold)
    render_comparison(report)
    if fail_on_regression and report.has_regressions:
        sys.exit(1)


@app.command()
def report(
    run_path: Path = typer.Argument(..., exists=True, readable=True),
    json_out: Optional[Path] = typer.Option(None, "--json", help="Re-emit JSON to path."),
    compact: bool = typer.Option(False, "--compact", help="Write compact JSON (with --json)."),
):
    """Render a console report from a saved run."""
    r = load_run(run_path)
    render_console(r)
    if json_out:
        write_json(r, json_out, indent=None if compact else 2)


@app.command()
def validate(
    suite: Path = typer.Argument(..., exists=True, readable=True, help="YAML suite config."),
) -> None:
    """Statically validate a suite file: schema, scorers, cases, prompt template."""
    errors: list[str] = []
    try:
        cfg = SuiteConfig.from_yaml(suite)
    except Exception as e:
        console.print(f"[red]Failed to parse suite: {type(e).__name__}: {e}[/]")
        raise typer.Exit(code=1)

    try:
        cases = cfg.resolved_cases()
    except Exception as e:
        errors.append(f"cases_path resolution failed: {e}")
        cases = []

    if not cases:
        errors.append("suite has no cases (neither inline nor via cases_path)")

    if not cfg.scorers:
        errors.append("suite has no scorers configured")
    else:
        for i, spec in enumerate(cfg.scorers):
            try:
                build_scorer(spec)
            except Exception as e:
                errors.append(f"scorer[{i}] invalid: {e}")

    if cfg.prompt_template and cases:
        import string
        template_keys = {
            name for _, name, _, _ in string.Formatter().parse(cfg.prompt_template) if name
        }
        for case in cases:
            available = {"input"} | set(case.metadata.keys())
            missing = template_keys - available
            if missing:
                errors.append(f"case {case.id!r} missing template keys: {sorted(missing)}")

    if errors:
        console.print("[red]Validation failed:[/]")
        for err in errors:
            console.print(f"  • {err}")
        raise typer.Exit(code=1)

    console.print(
        f"[green]OK[/] {cfg.name}: {len(cases)} cases, "
        f"{len(cfg.scorers)} scorer(s), {len(cfg.models)} model(s)."
    )


if __name__ == "__main__":
    app()
