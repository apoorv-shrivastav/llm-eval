from __future__ import annotations

from rich.console import Console
from rich.table import Table
from rich.panel import Panel

from llm_eval.runner import RunResult


def _color(score: float) -> str:
    if score >= 0.8:
        return "green"
    if score >= 0.5:
        return "yellow"
    return "red"


def render_console(run: RunResult, console: Console | None = None) -> None:
    console = console or Console()

    model_labels = [s.model_label for s in run.summaries]
    case_ids: list[str] = []
    seen: set[str] = set()
    for c in run.cases:
        if c.case_id not in seen:
            seen.add(c.case_id)
            case_ids.append(c.case_id)

    cell_map: dict[tuple[str, str], float] = {
        (c.case_id, c.model_label): c.score for c in run.cases
    }
    err_map: dict[tuple[str, str], str | None] = {
        (c.case_id, c.model_label): c.error for c in run.cases
    }

    table = Table(title=f"Eval run: {run.suite_name}", show_lines=False)
    table.add_column("Case", style="bold")
    for label in model_labels:
        table.add_column(label, justify="right")
    for cid in case_ids:
        row = [cid]
        for label in model_labels:
            key = (cid, label)
            score = cell_map.get(key)
            if score is None:
                row.append("-")
            elif err_map.get(key):
                row.append("[red]ERR[/]")
            else:
                row.append(f"[{_color(score)}]{score:.2f}[/]")
        table.add_row(*row)
    console.print(table)

    summary = Table(title="Summary", show_header=True)
    summary.add_column("Model")
    summary.add_column("N", justify="right")
    summary.add_column("Err", justify="right")
    summary.add_column("Mean", justify="right")
    summary.add_column("p50 ms", justify="right")
    summary.add_column("p95 ms", justify="right")
    summary.add_column("Tokens", justify="right")
    summary.add_column("Cost (USD)", justify="right")
    for s in run.summaries:
        err_cell = f"[red]{s.n_errors}[/]" if s.n_errors else "0"
        summary.add_row(
            s.model_label,
            str(s.n_cases),
            err_cell,
            f"[{_color(s.mean_score)}]{s.mean_score:.3f}[/]",
            f"{s.p50_latency_ms:.0f}",
            f"{s.p95_latency_ms:.0f}",
            f"{s.total_tokens:,}",
            f"${s.total_cost_usd:.4f}",
        )
    console.print(summary)

    tag_lines = []
    for s in run.summaries:
        if s.tag_scores:
            parts = ", ".join(f"{t}={v:.2f}" for t, v in sorted(s.tag_scores.items()))
            tag_lines.append(f"[bold]{s.model_label}[/]  {parts}")
    if tag_lines:
        console.print(Panel("\n".join(tag_lines), title="Per-tag scores"))

    errors = [c for c in run.cases if c.error]
    if errors:
        err_table = Table(title="Errors", show_header=True)
        err_table.add_column("Case")
        err_table.add_column("Model")
        err_table.add_column("Error")
        for c in errors:
            err_table.add_row(c.case_id, c.model_label, c.error or "")
        console.print(err_table)
