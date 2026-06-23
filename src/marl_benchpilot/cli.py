"""CLI entry point for MARL-BenchPilot."""

from __future__ import annotations

from pathlib import Path
import os
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from marl_benchpilot.schemas import BenchPilotState, ResearchGoal, ExperimentPlan, ExperimentConfig
from marl_benchpilot.graph import build_workflow
from marl_benchpilot.run_manager import prepare_run_dir, save_all_artifacts

app = typer.Typer(
    name="marl-benchpilot",
    help="MARL-BenchPilot: LLM-Aided Agentic Benchmarking Platform for MARL.",
    no_args_is_help=True,
)
console = Console()


def _execute_workflow(config: str, goal: str) -> None:
    """Shared workflow execution logic used by both CLI entry points."""
    import yaml

    # Load config (resolve relative to project root if not absolute)
    config_path = Path(config)
    if not config_path.is_absolute():
        if not config_path.exists():
            project_root = Path(os.environ.get("PROJECT_ROOT", Path.cwd()))
            config_path = project_root / config
    if config_path.exists():
        with open(config_path, "r") as f:
            cfg = yaml.safe_load(f) or {}
    else:
        console.print(f"[yellow]Config not found: {config_path} — using defaults.[/yellow]")
        cfg = {}

    # Prepare run directory
    run_id, run_dir = prepare_run_dir()
    console.print(f"[bold green]Run ID:[/bold green] {run_id}")
    console.print(f"[bold green]Output dir:[/bold green] {run_dir}")

    # Build initial state
    goal_text = goal or cfg.get("research_goal", "Smoke test — verify the engineering pipeline.")
    research_goal = ResearchGoal(
        text=goal_text,
        resolved_environment=cfg.get("environment", "mock_env_v0"),
        resolved_metric=cfg.get("metric", "episode_reward_mean"),
    )

    initial_state = BenchPilotState(
        research_goal=research_goal,
        run_id=run_id,
        run_dir=str(run_dir),
        status="init",
        experiment_plan=ExperimentPlan(
            environment=cfg.get("environment", "mock_env_v0"),
            num_agents=cfg.get("num_agents", 2),
            num_episodes=cfg.get("num_episodes", 100),
            num_seeds=cfg.get("num_seeds", 3),
            settings=cfg.get("settings", ["baseline"]),
            success_criteria=cfg.get("success_criteria", ""),
        ),
        experiment_config=ExperimentConfig(
            experiment_name=cfg.get("experiment_name",
                                    f"smoke_{cfg.get('environment', 'mock_env_v0')}"),
            environment=cfg.get("environment", "mock_env_v0"),
            num_agents=cfg.get("num_agents", 2),
            num_episodes=cfg.get("num_episodes", 100),
            num_seeds=cfg.get("num_seeds", 3),
            settings=cfg.get("settings", ["baseline"]),
            success_criteria=cfg.get("success_criteria", ""),
            seed=cfg.get("seed", 42),
            smoke_test=cfg.get("smoke_test", False),
            max_cycles=cfg.get("max_cycles", 100),
        ),
    )

    # Build and run workflow
    console.print("[bold]Building workflow...[/bold]")
    workflow = build_workflow()

    console.print("[bold]Executing workflow...[/bold]")
    result = workflow.invoke(initial_state)

    # Merge result into state
    if isinstance(result, dict):
        for key, value in result.items():
            if key == "report_content":
                object.__setattr__(initial_state, "report_content", value)
            elif key == "metrics_raw_rows":
                object.__setattr__(initial_state, "metrics_raw_rows", value)
            elif hasattr(initial_state, key):
                setattr(initial_state, key, value)
    final_state = initial_state

    # Save all artifacts
    console.print("[bold]Saving artifacts...[/bold]")
    save_all_artifacts(final_state)

    # Print summary
    console.print("")
    table = Table(title="Workflow Summary")
    table.add_column("Artifact", style="cyan")
    table.add_column("Path", style="green")

    artifact_items = [
        ("Plan (YAML)", final_state.plan_yaml_path),
        ("State (JSON)", final_state.state_json_path),
        ("Metrics (CSV)", final_state.metrics_csv_path),
        ("Reward curve (PNG)", final_state.reward_curve_png_path),
        ("Diagnosis (MD)", final_state.diagnosis_md_path),
        ("Report (MD)", final_state.report_md_path),
    ]
    for name, path in artifact_items:
        if path:
            table.add_row(name, path)

    console.print(table)
    console.print("")
    console.print(f"[bold green]✓ Workflow completed successfully.[/bold green]")
    console.print(f"[bold]Next run will use:[/bold] run{int(run_id[3:]) + 1:03d}")


@app.command(name="run")
def run_command(
    config: str = typer.Option(
        "configs/smoke.yaml",
        "--config",
        "-c",
        help="Path to YAML configuration file.",
    ),
    goal: str = typer.Option(
        "",
        "--goal",
        "-g",
        help="Research goal in natural language (overrides config).",
    ),
) -> None:
    """Execute the full MARL-BenchPilot workflow."""
    _execute_workflow(config, goal)


# Backward-compatible default callback: when no subcommand is given,
# behave as if 'run' was specified.  This makes both
#   python -m marl_benchpilot.cli run --config ...
# and
#   python -m marl_benchpilot.cli --config ...
# work identically.
@app.callback(invoke_without_command=True)
def _default_callback(
    config: str = typer.Option(
        "configs/smoke.yaml",
        "--config",
        "-c",
        help="Path to YAML configuration file.",
    ),
    goal: str = typer.Option(
        "",
        "--goal",
        "-g",
        help="Research goal in natural language (overrides config).",
    ),
) -> None:
    """Default: runs 'run' command."""
    # Only execute when no subcommand was given
    import sys as _sys

    # Detect whether a subcommand was given by checking argv
    known_subcommands = set(app.registered_commands)
    args = _sys.argv[2:]  # skip 'python -m marl_benchpilot.cli'
    has_subcommand = any(a in known_subcommands for a in args)
    if not has_subcommand:
        _execute_workflow(config, goal)


if __name__ == "__main__":
    app()
