"""End-to-end smoke test for the CLI."""

import os
import subprocess
import sys
from pathlib import Path


def _run_cli(tmp_path, monkeypatch, *extra_args):
    """Helper: invoke CLI in a subprocess pointing at tmp_path."""
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))
    args = [sys.executable, "-m", "marl_benchpilot.cli", *extra_args]
    return subprocess.run(
        args,
        capture_output=True,
        text=True,
        cwd=os.getcwd(),
        timeout=30,
    )


# ── tests using the 'run' subcommand (primary interface) ──────────────────


def test_run_subcommand_generates_all_artifacts(tmp_path, monkeypatch):
    """`python -m marl_benchpilot.cli run --config ...` produces all artifacts."""
    result = _run_cli(tmp_path, monkeypatch, "run", "--config", "configs/smoke.yaml")
    assert result.returncode == 0, f"CLI failed: {result.stderr}\n{result.stdout}"

    outputs = tmp_path / "outputs"
    run_dirs = sorted([d for d in outputs.iterdir() if d.is_dir() and d.name.startswith("run")])
    assert len(run_dirs) >= 1, "No run directory created"
    run_dir = run_dirs[0]

    for artifact in ["plan.yaml", "state.json", "metrics.csv", "reward_curve.png",
                      "diagnosis.md", "report.md"]:
        assert (run_dir / artifact).exists(), f"{artifact} missing"


def test_run_subcommand_increment(tmp_path, monkeypatch):
    """Sequential `run` calls create run001, run002, ..."""
    for expected_id in ["run001", "run002"]:
        result = _run_cli(tmp_path, monkeypatch, "run", "--config", "configs/smoke.yaml")
        assert result.returncode == 0, f"Run {expected_id} failed: {result.stderr}"
        run_dir = tmp_path / "outputs" / expected_id
        assert run_dir.exists(), f"{expected_id} not created"


# ── backward-compatible: direct invocation (no subcommand) ───────────────


def test_direct_invocation_generates_artifacts(tmp_path, monkeypatch):
    """`python -m marl_benchpilot.cli --config ...` (backward compat) also works."""
    result = _run_cli(tmp_path, monkeypatch, "--config", "configs/smoke.yaml")
    assert result.returncode == 0, f"CLI failed: {result.stderr}"

    outputs = tmp_path / "outputs"
    run_dirs = sorted([d for d in outputs.iterdir() if d.is_dir() and d.name.startswith("run")])
    assert len(run_dirs) >= 1, "No run directory created"
    assert (run_dirs[0] / "report.md").exists()


def test_run_subcommand_with_custom_goal(tmp_path, monkeypatch):
    """`run` subcommand with --goal flag."""
    result = _run_cli(
        tmp_path, monkeypatch,
        "run", "--config", "configs/smoke.yaml", "--goal", "Custom research goal",
    )
    assert result.returncode == 0, f"CLI failed: {result.stderr}"
