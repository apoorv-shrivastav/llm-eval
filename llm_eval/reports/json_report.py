from __future__ import annotations

import json
from pathlib import Path

from llm_eval.runner import RunResult


def write_json(run: RunResult, path: str | Path, indent: int | None = 2) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(run.to_json(indent=indent))
    return p


def load_run(path: str | Path) -> RunResult:
    data = json.loads(Path(path).read_text())
    return RunResult.model_validate(data)
