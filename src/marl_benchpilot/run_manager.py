"""Run manager: handles outputs/runXXX directory creation and artifact saving."""

from __future__ import annotations

import csv
import os
from pathlib import Path

from marl_benchpilot.schemas import BenchPilotState
from marl_benchpilot.utils.io import write_csv, write_json, write_markdown, write_yaml
from marl_benchpilot.utils.plotting import plot_reward_curves


def _find_next_run_id(outputs_root: Path) -> str:
    """Find the next available runXXX directory."""
    outputs_root.mkdir(parents=True, exist_ok=True)
    existing = sorted(
        [d.name for d in outputs_root.iterdir() if d.is_dir() and d.name.startswith("run")]
    )
    if not existing:
        return "run001"
    last_num = int(existing[-1][3:])
    return f"run{last_num + 1:03d}"


def prepare_run_dir() -> tuple[str, Path]:
    """Determine the next run ID and create its output directory.

    Returns:
        (run_id, run_dir) tuple.
    """
    outputs_root = Path(os.environ.get("PROJECT_ROOT", Path.cwd())) / "outputs"
    run_id = _find_next_run_id(outputs_root)
    run_dir = outputs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_id, run_dir


def save_all_artifacts(state: BenchPilotState) -> None:
    """Save all artifacts from the workflow state to the run directory."""
    run_dir = Path(state.run_dir)

    # plan.yaml
    if state.experiment_plan:
        plan_path = run_dir / "plan.yaml"
        write_yaml(plan_path, state.experiment_plan.model_dump(mode="json"))
        state.plan_yaml_path = str(plan_path)

    # state.json
    state_path = run_dir / "state.json"
    write_json(state_path, state)
    state.state_json_path = str(state_path)

    # metrics.csv
    if state.metrics:
        csv_path = run_dir / "metrics.csv"
        rows: list[dict] = []
        for sm in state.metrics.settings:
            rows.append({
                "run_id": state.run_id,
                "setting": sm.setting,
                "final_return_mean": sm.final_return_mean,
                "best_return_mean": sm.best_return_mean,
                "auc_mean": sm.auc_mean,
                "seed_std": sm.seed_std,
            })
        write_csv(csv_path, rows)
        state.metrics_csv_path = str(csv_path)

    # v1: raw per-episode metrics (pettingzoo_runner or other raw-data producer)
    raw_rows = getattr(state, "metrics_raw_rows", None)
    if raw_rows:
        raw_csv_path = run_dir / "metrics.csv"
        # If mock_runner already wrote a summary CSV under this name,
        # or the file was already created, use a different name for raw data
        if raw_csv_path.exists():
            raw_csv_path = run_dir / "raw_metrics.csv"
        write_csv(raw_csv_path, raw_rows)
        # metrics_csv_path always points to the metrics file
        if not state.metrics_csv_path:
            state.metrics_csv_path = str(raw_csv_path)
        else:
            # Keep the old path if already set by mock_runner
            pass

    # reward_curve.png
    if state.metrics:
        curve_path = run_dir / "reward_curve.png"
        plot_reward_curves(state.metrics.settings, curve_path)
        state.reward_curve_png_path = str(curve_path)

    # diagnosis.md
    if state.diagnosis:
        diag_path = run_dir / "diagnosis.md"
        diag_lines = [
            "# Diagnosis Report",
            "",
            f"**Severity**: `{state.diagnosis.severity}`",
            "",
            state.diagnosis.summary,
            "",
        ]
        write_markdown(diag_path, "\n".join(diag_lines))
        state.diagnosis_md_path = str(diag_path)

    # report.md
    report_content = getattr(state, "report_content", None)
    if report_content:
        report_path = run_dir / "report.md"
        write_markdown(report_path, str(report_content))
        state.report_md_path = str(report_path)
