from pathlib import Path

import yaml
from typer.testing import CliRunner

from llm_eval.cli import app

runner = CliRunner()


def _write_local_suite(tmp_path: Path, *, cases: list[dict] | None = None) -> Path:
    cases = cases or [
        {"id": "a", "input": "hello", "expected": "hello", "tags": ["easy"]},
        {"id": "b", "input": "hello", "expected": "world"},
    ]
    tmp_path.mkdir(parents=True, exist_ok=True)
    suite_path = tmp_path / "suite.yaml"
    suite_path.write_text(
        yaml.safe_dump({
            "name": "cli-test",
            "models": [{"provider": "local", "model": "echo"}],
            "scorers": [{"type": "exact_match"}],
            "cases": cases,
            "concurrency": 2,
        })
    )
    return suite_path


def test_version():
    result = runner.invoke(app, ["--version"])
    assert result.exit_code == 0
    assert "llm-eval" in result.stdout


def test_validate_ok(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    result = runner.invoke(app, ["validate", str(suite)])
    assert result.exit_code == 0
    assert "OK" in result.stdout


def test_validate_missing_template_key(tmp_path: Path):
    suite_path = tmp_path / "bad.yaml"
    suite_path.write_text(
        yaml.safe_dump({
            "name": "s",
            "models": [],
            "scorers": [{"type": "exact_match"}],
            "prompt_template": "{input} with {context}",
            "cases": [{"id": "a", "input": "hi", "expected": "x"}],
        })
    )
    result = runner.invoke(app, ["validate", str(suite_path)])
    assert result.exit_code == 1
    assert "context" in result.stdout


def test_validate_unknown_scorer(tmp_path: Path):
    suite_path = tmp_path / "bad.yaml"
    suite_path.write_text(
        yaml.safe_dump({
            "name": "s",
            "models": [],
            "scorers": [{"type": "does_not_exist"}],
            "cases": [{"id": "a", "input": "hi", "expected": "x"}],
        })
    )
    result = runner.invoke(app, ["validate", str(suite_path)])
    assert result.exit_code == 1
    assert "does_not_exist" in result.stdout


def test_run_writes_output(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    out = tmp_path / "run.json"
    result = runner.invoke(app, ["run", str(suite), "--output", str(out), "--quiet", "--no-progress"])
    assert result.exit_code == 0, result.stdout
    assert out.exists()
    data = out.read_text()
    assert "cli-test" in data


def test_run_filters_by_tag(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    out = tmp_path / "run.json"
    result = runner.invoke(
        app,
        ["run", str(suite), "--output", str(out), "--tag", "easy", "--quiet", "--no-progress"],
    )
    assert result.exit_code == 0
    import json
    data = json.loads(out.read_text())
    assert len(data["cases"]) == 1
    assert data["cases"][0]["case_id"] == "a"


def test_run_filters_by_case_id(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    out = tmp_path / "run.json"
    result = runner.invoke(
        app,
        ["run", str(suite), "--output", str(out), "--case-id", "b", "--quiet", "--no-progress"],
    )
    assert result.exit_code == 0
    import json
    data = json.loads(out.read_text())
    assert {c["case_id"] for c in data["cases"]} == {"b"}


def test_run_with_no_models_exits_nonzero(tmp_path: Path):
    suite_path = tmp_path / "no_models.yaml"
    suite_path.write_text(
        yaml.safe_dump({
            "name": "no-models",
            "models": [],
            "scorers": [{"type": "exact_match"}],
            "cases": [{"id": "a", "input": "hi", "expected": "hi"}],
        })
    )
    result = runner.invoke(app, ["run", str(suite_path), "--quiet", "--no-progress"])
    assert result.exit_code == 2
    assert "model" in result.stdout.lower()


def test_run_model_filter_emptying_suite_exits_nonzero(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    result = runner.invoke(
        app,
        ["run", str(suite), "--model", "nonexistent", "--quiet", "--no-progress"],
    )
    assert result.exit_code == 2


def test_validate_checks_every_case_not_just_first_50(tmp_path: Path):
    """Previously the validator stopped at case 50, letting broken cases slip through."""
    cases = [{"id": f"c{i}", "input": "hi", "metadata": {"context": "ok"}} for i in range(75)]
    # Case 60 has no `context` key — must be caught.
    cases[60] = {"id": "c60", "input": "hi"}
    suite_path = tmp_path / "big.yaml"
    suite_path.write_text(
        yaml.safe_dump({
            "name": "big",
            "models": [],
            "scorers": [{"type": "exact_match"}],
            "prompt_template": "{input} {context}",
            "cases": cases,
        })
    )
    result = runner.invoke(app, ["validate", str(suite_path)])
    assert result.exit_code == 1
    assert "c60" in result.stdout


def test_run_filter_no_match_exits_nonzero(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    result = runner.invoke(
        app,
        ["run", str(suite), "--tag", "nonexistent", "--quiet", "--no-progress"],
    )
    assert result.exit_code == 2


def test_compare_reports_and_exits_on_regression(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    good = tmp_path / "good.json"
    bad_suite = _write_local_suite(
        tmp_path / "bad_dir",
        cases=[{"id": "a", "input": "hello", "expected": "zzz"}],
    )
    bad = tmp_path / "bad.json"
    runner.invoke(app, ["run", str(suite), "--output", str(good), "--quiet", "--no-progress"])
    runner.invoke(app, ["run", str(bad_suite), "--output", str(bad), "--quiet", "--no-progress"])
    result = runner.invoke(app, ["compare", str(good), str(bad), "--threshold", "0.05"])
    assert result.exit_code == 1


def test_compare_no_regression_clean_exit(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    a = tmp_path / "a.json"
    b = tmp_path / "b.json"
    runner.invoke(app, ["run", str(suite), "--output", str(a), "--quiet", "--no-progress"])
    runner.invoke(app, ["run", str(suite), "--output", str(b), "--quiet", "--no-progress"])
    result = runner.invoke(app, ["compare", str(a), str(b)])
    assert result.exit_code == 0


def test_report_command(tmp_path: Path):
    suite = _write_local_suite(tmp_path)
    out = tmp_path / "run.json"
    runner.invoke(app, ["run", str(suite), "--output", str(out), "--quiet", "--no-progress"])
    result = runner.invoke(app, ["report", str(out)])
    assert result.exit_code == 0
    assert "cli-test" in result.stdout
