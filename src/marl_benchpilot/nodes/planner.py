"""Planner node: parse user goal into an ExperimentPlan."""

from __future__ import annotations

from marl_benchpilot.schemas import BenchPilotState, ExperimentPlan


_DEFAULT_PLAN = ExperimentPlan(settings=["baseline", "llm_guided"])


def planner_node(state: BenchPilotState) -> dict:
    """Parse ResearchGoal into ExperimentPlan.

    In this MVP v0, the planner is rule-based (no LLM call).
    In v4, this will be replaced by an LLM call with structured output.

    If the CLI already provided an experiment_plan (and it differs from
    the hard-coded default), we keep it – this allows config-driven plans
    for v1+ real environments.
    """
    existing = state.experiment_plan
    if existing is not None and existing.model_dump() != _DEFAULT_PLAN.model_dump():
        # CLI- / config-driven plan; do not overwrite
        return {"status": "planned"}

    goal = state.research_goal

    plan = ExperimentPlan(
        environment=goal.resolved_environment or "mock_env_v0",
        num_agents=2,
        num_episodes=100,
        num_seeds=3,
        settings=["baseline", "llm_guided"],
        success_criteria=(
            "llm_guided setting achieves higher final return and lower seed variance "
            "compared to baseline."
        ),
    )

    return {"experiment_plan": plan, "status": "planned"}
