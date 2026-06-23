"""Pydantic schemas for MARL-BenchPilot."""

from __future__ import annotations

from datetime import datetime
from typing import Any, Optional

from pydantic import BaseModel, Field


class ResearchGoal(BaseModel):
    """User-provided research goal in natural language."""

    text: str = Field(..., description="Natural language description of the research goal.")
    resolved_environment: Optional[str] = Field(default=None, description="Environments to target.")
    resolved_metric: Optional[str] = Field(
        default="episode_reward_mean", description="Primary metric to optimize."
    )


class ExperimentPlan(BaseModel):
    """Experiment plan produced by the Planner node."""

    environment: str = Field(default="mock_env_v0", description="Environment name.")
    num_agents: int = Field(default=2, ge=1, description="Number of agents.")
    num_episodes: int = Field(default=100, ge=1, description="Number of episodes per run.")
    num_seeds: int = Field(default=3, ge=1, description="Number of random seeds.")
    settings: list[str] = Field(
        default_factory=lambda: ["baseline", "llm_guided"],
        description="Settings to compare, e.g. ['baseline', 'llm_guided'].",
    )
    success_criteria: str = Field(
        default="llm_guided improves over baseline", description="Criteria for declaring success."
    )


class ExperimentConfig(BaseModel):
    """Resolved Hydra-style configuration for a single experiment."""

    experiment_name: str
    environment: str
    num_agents: int
    num_episodes: int
    num_seeds: int
    settings: list[str]
    success_criteria: str
    seed: int = 42
    smoke_test: bool = True
    max_cycles: int = 100


class EpisodeCurve(BaseModel):
    """Per-seed episode reward curve."""

    seed: int = Field(..., description="Random seed used.")
    rewards: list[float] = Field(default_factory=list, description="Per-episode reward sequence.")


class SettingMetrics(BaseModel):
    """Aggregated metrics for one experimental setting."""

    setting: str = Field(..., description="Setting name (e.g. 'baseline', 'llm_guided').")
    curves: list[EpisodeCurve] = Field(default_factory=list, description="One curve per seed.")
    final_return_mean: float = 0.0
    best_return_mean: float = 0.0
    auc_mean: float = 0.0
    seed_std: float = 0.0


class ExperimentMetrics(BaseModel):
    """Aggregated metrics across all settings."""

    run_id: str
    environment: str
    settings: list[SettingMetrics] = Field(default_factory=list)
    improvement: Optional[dict[str, float]] = Field(
        default=None, description="llm_guided improvement over baseline per metric."
    )


class Diagnosis(BaseModel):
    """Diagnosis produced by the Diagnoser node."""

    reward_improving: bool = Field(default=True, description="Whether reward curves trend upward.")
    high_seed_variance: bool = Field(default=False, description="Whether seed variance is large.")
    training_unstable: bool = Field(default=False, description="Whether training exhibits instability.")
    needs_real_env: bool = Field(default=True, description="Whether real PettingZoo experiments are needed.")
    summary: str = Field(default="", description="Human-readable diagnosis summary.")
    severity: str = Field(default="ok", description="Severity: ok | warning | critical")


class BenchPilotState(BaseModel):
    """Global state passed through the LangGraph workflow."""

    # Input
    research_goal: Optional[ResearchGoal] = None

    # Derived
    run_id: str = Field(
        default_factory=lambda: datetime.now().strftime("run_%Y%m%d_%H%M%S"),
        description="Unique run identifier.",
    )
    run_dir: str = Field(default="", description="Absolute path to outputs/runXXX.")

    # Intermediate results
    experiment_plan: Optional[ExperimentPlan] = None
    experiment_config: Optional[ExperimentConfig] = None
    metrics: Optional[ExperimentMetrics] = None
    diagnosis: Optional[Diagnosis] = None

    # Control
    status: str = Field(default="init", description="Current workflow status.")
    error_message: Optional[str] = Field(default=None, description="Error message if any.")

    # Reporter output (transient — written to file during save)
    report_content: Optional[str] = Field(default=None, description="Generated report markdown text.")

    # Raw metrics rows (v1: used by pettingzoo_runner for CSV export)
    metrics_raw_rows: list[dict[str, Any]] = Field(
        default_factory=list,
        description="Raw per-episode metrics rows for CSV export.",
    )

    # Artifact paths
    plan_yaml_path: str = Field(default="", description="Path to plan.yaml.")
    state_json_path: str = Field(default="", description="Path to state.json.")
    metrics_csv_path: str = Field(default="", description="Path to metrics.csv.")
    reward_curve_png_path: str = Field(default="", description="Path to reward_curve.png.")
    diagnosis_md_path: str = Field(default="", description="Path to diagnosis.md.")
    report_md_path: str = Field(default="", description="Path to report.md.")
