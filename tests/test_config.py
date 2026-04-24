from pathlib import Path

import pytest
import yaml

from llm_eval.config import SuiteConfig


EXAMPLES_DIR = Path(__file__).parent.parent / "eval_suites"


@pytest.mark.parametrize("name", ["summarization", "classification", "rag_retrieval", "capitals"])
def test_example_suites_load(name: str):
    cfg = SuiteConfig.from_yaml(EXAMPLES_DIR / f"{name}.yaml")
    assert cfg.name
    assert cfg.scorers, "every example suite should declare at least one scorer"
    assert cfg.source_path == (EXAMPLES_DIR / f"{name}.yaml").resolve()
    assert cfg.base_dir == EXAMPLES_DIR.resolve()


def test_capitals_resolves_relative_cases_path():
    cfg = SuiteConfig.from_yaml(EXAMPLES_DIR / "capitals.yaml")
    cases = cfg.resolved_cases()
    assert len(cases) >= 3
    assert cases[0].expected


def test_absolute_cases_path(tmp_path: Path):
    data_path = tmp_path / "data.jsonl"
    data_path.write_text('{"id":"a","input":"x","expected":"y"}\n')

    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump({
            "name": "s",
            "models": [],
            "scorers": [{"type": "exact_match"}],
            "cases_path": str(data_path),
        })
    )
    cfg = SuiteConfig.from_yaml(suite_path)
    cases = cfg.resolved_cases()
    assert cases[0].id == "a"


def test_suite_without_cases_is_empty(tmp_path: Path):
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump({"name": "x", "models": [], "scorers": [{"type": "exact_match"}]})
    )
    cfg = SuiteConfig.from_yaml(suite_path)
    assert cfg.resolved_cases() == []
