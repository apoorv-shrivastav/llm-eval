from __future__ import annotations

from pydantic import BaseModel, Field
from rich.console import Console
from rich.table import Table

from llm_eval.runner import RunResult


class CaseDelta(BaseModel):
    case_id: str
    model_label: str
    baseline_score: float
    candidate_score: float
    delta: float
    regressed: bool
    new_failure: bool


class DroppedCase(BaseModel):
    """A (case, model) pair present in the baseline but absent from the candidate.

    Dropped pairs are treated as regressions: silently omitting a case from a
    candidate run should never let a suite compare 'clean' against a baseline
    that tested more.
    """

    case_id: str
    model_label: str
    baseline_score: float


class ModelDelta(BaseModel):
    model_label: str
    baseline_mean: float
    candidate_mean: float
    delta: float


class ComparisonReport(BaseModel):
    threshold: float
    model_deltas: list[ModelDelta]
    case_deltas: list[CaseDelta]
    regressions: list[CaseDelta] = Field(default_factory=list)
    new_failures: list[CaseDelta] = Field(default_factory=list)
    dropped_cases: list[DroppedCase] = Field(default_factory=list)
    added_cases: list[str] = Field(default_factory=list)

    @property
    def has_regressions(self) -> bool:
        return bool(self.regressions) or bool(self.new_failures) or bool(self.dropped_cases)


def compare_runs(
    baseline: RunResult,
    candidate: RunResult,
    threshold: float = 0.05,
    failure_cutoff: float = 0.5,
) -> ComparisonReport:
    base_map: dict[tuple[str, str], float] = {
        (c.case_id, c.model_label): c.score for c in baseline.cases
    }
    cand_map: dict[tuple[str, str], float] = {
        (c.case_id, c.model_label): c.score for c in candidate.cases
    }

    case_deltas: list[CaseDelta] = []
    regressions: list[CaseDelta] = []
    new_failures: list[CaseDelta] = []
    dropped: list[DroppedCase] = []
    added: list[str] = []

    all_keys = sorted(set(base_map) | set(cand_map))
    for key in all_keys:
        base_score = base_map.get(key)
        cand_score = cand_map.get(key)
        if base_score is not None and cand_score is None:
            dropped.append(DroppedCase(
                case_id=key[0],
                model_label=key[1],
                baseline_score=base_score,
            ))
            continue
        if base_score is None and cand_score is not None:
            added.append(f"{key[0]}@{key[1]}")
            continue
        # both present
        delta = cand_score - base_score
        regressed = delta < -threshold
        new_failure = cand_score < failure_cutoff <= base_score
        cd = CaseDelta(
            case_id=key[0],
            model_label=key[1],
            baseline_score=base_score,
            candidate_score=cand_score,
            delta=delta,
            regressed=regressed,
            new_failure=new_failure,
        )
        case_deltas.append(cd)
        if regressed:
            regressions.append(cd)
        if new_failure:
            new_failures.append(cd)

    base_summaries = {s.model_label: s.mean_score for s in baseline.summaries}
    cand_summaries = {s.model_label: s.mean_score for s in candidate.summaries}
    model_labels = sorted(set(base_summaries) | set(cand_summaries))
    model_deltas = [
        ModelDelta(
            model_label=label,
            baseline_mean=base_summaries.get(label, 0.0),
            candidate_mean=cand_summaries.get(label, 0.0),
            delta=cand_summaries.get(label, 0.0) - base_summaries.get(label, 0.0),
        )
        for label in model_labels
    ]

    return ComparisonReport(
        threshold=threshold,
        model_deltas=model_deltas,
        case_deltas=case_deltas,
        regressions=regressions,
        new_failures=new_failures,
        dropped_cases=dropped,
        added_cases=added,
    )


def render_comparison(report: ComparisonReport, console: Console | None = None) -> None:
    console = console or Console()
    table = Table(title="Model-level deltas")
    table.add_column("Model")
    table.add_column("Baseline", justify="right")
    table.add_column("Candidate", justify="right")
    table.add_column("Δ", justify="right")
    for md in report.model_deltas:
        arrow = "▲" if md.delta > 0 else "▼" if md.delta < 0 else "="
        color = "green" if md.delta >= 0 else "red"
        table.add_row(
            md.model_label,
            f"{md.baseline_mean:.3f}",
            f"{md.candidate_mean:.3f}",
            f"[{color}]{arrow} {md.delta:+.3f}[/]",
        )
    console.print(table)

    if report.regressions or report.new_failures:
        reg = Table(title=f"Regressions (threshold={report.threshold})")
        reg.add_column("Case")
        reg.add_column("Model")
        reg.add_column("Base", justify="right")
        reg.add_column("Cand", justify="right")
        reg.add_column("Δ", justify="right")
        reg.add_column("Flags")
        seen: set[tuple[str, str]] = set()
        for cd in report.regressions + report.new_failures:
            key = (cd.case_id, cd.model_label)
            if key in seen:
                continue
            seen.add(key)
            flags = []
            if cd.regressed:
                flags.append("regression")
            if cd.new_failure:
                flags.append("new-failure")
            reg.add_row(
                cd.case_id,
                cd.model_label,
                f"{cd.baseline_score:.2f}",
                f"{cd.candidate_score:.2f}",
                f"[red]▼ {cd.delta:+.3f}[/]",
                ",".join(flags),
            )
        console.print(reg)

    if report.dropped_cases:
        dropped_tbl = Table(title="Dropped cases (present in baseline, missing in candidate)")
        dropped_tbl.add_column("Case")
        dropped_tbl.add_column("Model")
        dropped_tbl.add_column("Baseline", justify="right")
        for d in report.dropped_cases:
            dropped_tbl.add_row(
                d.case_id,
                d.model_label,
                f"[red]{d.baseline_score:.2f}[/]",
            )
        console.print(dropped_tbl)

    if report.added_cases:
        console.print(
            f"[dim]Added (not in baseline): {len(report.added_cases)} case(s) — "
            f"{', '.join(report.added_cases[:5])}"
            f"{'…' if len(report.added_cases) > 5 else ''}[/]"
        )

    if not report.has_regressions:
        console.print("[green]No regressions detected.[/]")
