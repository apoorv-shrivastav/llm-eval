from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Iterable

import yaml

from llm_eval.datasets.schemas import EvalCase


def load_cases(path: str | Path) -> list[EvalCase]:
    """Load eval cases from JSONL, CSV, or YAML."""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".jsonl":
        return list(_from_jsonl(p))
    if suffix == ".csv":
        return list(_from_csv(p))
    if suffix in (".yaml", ".yml"):
        return list(_from_yaml(p))
    raise ValueError(f"Unsupported dataset format: {suffix}")


def _from_jsonl(p: Path) -> Iterable[EvalCase]:
    with p.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            yield EvalCase.model_validate(json.loads(line))


def _from_csv(p: Path) -> Iterable[EvalCase]:
    with p.open(newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            tags = [t for t in (row.pop("tags", "") or "").split(";") if t]
            yield EvalCase(
                id=row["id"],
                input=row["input"],
                expected=row.get("expected") or None,
                tags=tags,
                metadata={k: v for k, v in row.items() if k not in ("id", "input", "expected")},
            )


def _from_yaml(p: Path) -> Iterable[EvalCase]:
    data = yaml.safe_load(p.read_text())
    cases = data["cases"] if isinstance(data, dict) and "cases" in data else data
    for c in cases:
        yield EvalCase.model_validate(c)
