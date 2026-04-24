import json
from pathlib import Path

import pytest

from llm_eval.datasets.loader import load_cases


def test_load_jsonl(tmp_path: Path):
    p = tmp_path / "cases.jsonl"
    p.write_text(
        "\n".join(
            json.dumps(d)
            for d in [
                {"id": "a", "input": "hi", "expected": "hello", "tags": ["greet"]},
                {"id": "b", "input": "bye", "expected": "goodbye"},
            ]
        )
        + "\n"
    )
    cases = load_cases(p)
    assert len(cases) == 2
    assert cases[0].id == "a"
    assert cases[0].tags == ["greet"]
    assert cases[1].expected == "goodbye"


def test_load_csv(tmp_path: Path):
    p = tmp_path / "cases.csv"
    p.write_text("id,input,expected,tags\n1,x,y,t1;t2\n2,p,q,\n")
    cases = load_cases(p)
    assert len(cases) == 2
    assert cases[0].tags == ["t1", "t2"]
    assert cases[1].tags == []


def test_load_yaml(tmp_path: Path):
    p = tmp_path / "cases.yaml"
    p.write_text(
        "cases:\n"
        "  - id: a\n"
        "    input: hi\n"
        "    expected: hello\n"
        "    tags: [greet]\n"
    )
    cases = load_cases(p)
    assert len(cases) == 1
    assert cases[0].id == "a"


def test_load_unknown_format(tmp_path: Path):
    p = tmp_path / "cases.txt"
    p.write_text("whatever")
    with pytest.raises(ValueError, match="Unsupported"):
        load_cases(p)


def test_load_jsonl_skips_blank_lines(tmp_path: Path):
    p = tmp_path / "cases.jsonl"
    p.write_text('{"id":"a","input":"x"}\n\n   \n{"id":"b","input":"y"}\n')
    cases = load_cases(p)
    assert [c.id for c in cases] == ["a", "b"]


def test_load_sample_dataset_fixture():
    repo_sample = Path(__file__).parent.parent / "eval_suites" / "datasets" / "capitals.jsonl"
    cases = load_cases(repo_sample)
    assert len(cases) >= 3
    assert all(c.expected for c in cases)
