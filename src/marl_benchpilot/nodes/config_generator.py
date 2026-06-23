"""Config generator node: convert ExperimentPlan to ExperimentConfig."""

from __future__ import annotations

from marl_benchpilot.schemas import BenchPilotState, ExperimentConfig


def config_generator_node(state: BenchPilotState) -> dict:
    """Convert plan to a fully-resolved ExperimentConfig.

    If the CLI already injected an experiment_config (and it differs from
    the hard-coded default), keep it so config-driven v1+ environments
    are not overwritten.
    """
    existing = state.experiment_config
    if existing is not None and existing.experiment_name != "overwrite_me":
        # Config already set by CLI – don't overwrite
        return {"status": "configured"}

    plan = state.experiment_plan

    config = ExperimentConfig(
        experiment_name=f"smoke_{plan.environment}_{plan.num_agents}agents",
        environment=plan.environment,
        num_agents=plan.num_agents,
        num_episodes=plan.num_episodes,
        num_seeds=plan.num_seeds,
        settings=plan.settings,
        success_criteria=plan.success_criteria,
        seed=42,
        smoke_test=True,
    )

    return {"experiment_config": config, "status": "configured"}
