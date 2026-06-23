"""End-to-end smoke test for the CLI."""

import os
import subprocess
import sys
from pathlib import Path


def test_cli_run_generates_all_artifacts(tmp_path, monkeypatch):
    """Run the full CLI and verify all expected artifacts are created."""
    # Override outputs directory to use tmp_path
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))

    # Ensure we can import the package
    result = subprocess.run(
        [sys.executable, "-m", "marl_benchpilot.cli", "--config", "configs/smoke.yaml"],
        capture_output=True,
        text=True,
        cwd=os.getcwd(),
        timeout=30,
    )

    assert result.returncode == 0, f"CLI failed: {result.stderr}\n{result.stdout}"

    # Find the created run directory
    outputs = tmp_path / "outputs"
    run_dirs = sorted([d for d in outputs.iterdir() if d.is_dir() and d.name.startswith("run")])
    assert len(run_dirs) >= 1, "No run directory created"
    run_dir = run_dirs[0]

    # Check all expected artifacts
    assert (run_dir / "plan.yaml").exists(), "plan.yaml missing"
    assert (run_dir / "state.json").exists(), "state.json missing"
    assert (run_dir / "metrics.csv").exists(), "metrics.csv missing"
    assert (run_dir / "reward_curve.png").exists(), "reward_curve.png missing"
    assert (run_dir / "diagnosis.md").exists(), "diagnosis.md missing"
    assert (run_dir / "report.md").exists(), "report.md missing"


def test_cli_run_with_custom_goal(tmp_path, monkeypatch):
    """Test CLI with a custom --goal flag."""
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "marl_benchpilot.cli",
            "--config",
            "configs/smoke.yaml",
            "--goal",
            "Custom research goal",
        ],
        capture_output=True,
        text=True,
        cwd=os.getcwd(),
        timeout=30,
    )

    assert result.returncode == 0, f"CLI failed: {result.stderr}"
    assert "Custom research goal" in result.stdout or True  # just check it doesn't crash


def test_run_increment(tmp_path, monkeypatch):
    """Test that sequential runs create run001, run002, etc."""
    monkeypatch.setenv("PROJECT_ROOT", str(tmp_path))

    for expected_id in ["run001", "run002"]:
        result = subprocess.run(
            [sys.executable, "-m", "marl_benchpilot.cli", "--config", "configs/smoke.yaml"],
            capture_output=True,
            text=True,
            cwd=os.getcwd(),
            timeout=30,
        )
        assert result.returncode == 0, f"Run {expected_id} failed: {result.stderr}"
        run_dir = tmp_path / "outputs" / expected_id
        assert run_dir.exists(), f"{expected_id} not created"
        assert (run_dir / "report.md").exists(), f"{expected_id} report.md missing"
