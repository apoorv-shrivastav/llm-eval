from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field

from llm_eval.datasets.schemas import EvalCase


class ModelConfig(BaseModel):
    provider: str
    model: str
    temperature: float = 0.0
    max_tokens: int = 1024
    label: str | None = None


class SuiteConfig(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    name: str
    description: str = ""
    models: list[ModelConfig] = Field(default_factory=list)
    scorers: list[dict[str, Any]] = Field(default_factory=list)
    cases: list[EvalCase] = Field(default_factory=list)
    cases_path: str | None = None
    concurrency: int = 4
    prompt_template: str | None = None
    # Populated when loaded from disk so relative paths resolve predictably.
    source_path: Path | None = None

    @classmethod
    def from_yaml(cls, path: str | Path) -> "SuiteConfig":
        p = Path(path).resolve()
        data = yaml.safe_load(p.read_text()) or {}
        cfg = cls.model_validate(data)
        cfg.source_path = p
        return cfg

    @property
    def base_dir(self) -> Path | None:
        return self.source_path.parent if self.source_path else None

    def resolved_cases(self, base_dir: Path | None = None) -> list[EvalCase]:
        if self.cases:
            return self.cases
        if self.cases_path:
            from llm_eval.datasets.loader import load_cases

            p = Path(self.cases_path)
            root = base_dir or self.base_dir
            if root and not p.is_absolute():
                p = root / p
            return load_cases(p)
        return []
