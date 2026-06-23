"""PettingZoo runner node: execute real PettingZoo environment with random actions."""

from __future__ import annotations

from marl_benchpilot.schemas import BenchPilotState, ExperimentMetrics
from marl_benchpilot.backends.pettingzoo_adapter import make_env, run_random_episodes


def pettingzoo_runner_node(state: BenchPilotState) -> dict:
    """Run random baseline episodes on a PettingZoo MPE environment.

    Reads configuration from experiment_config and state, then produces
    ExperimentMetrics with per-episode data.
    """
    config = state.experiment_config
    goal = state.research_goal
    run_id = state.run_id

    env_id = goal.resolved_environment or "simple_spread_v3"
    # Strip "pettingzoo_mpe_" prefix if present
    if env_id.startswith("pettingzoo_mpe_"):
        env_id = env_id[len("pettingzoo_mpe_"):]
    max_cycles = getattr(config, "max_cycles", 100)

    env = make_env(env_id, max_cycles=max_cycles)
    try:
        all_rows: list[dict] = []
        for seed_idx in range(config.num_seeds):
            seed = config.seed + seed_idx
            rows = run_random_episodes(
                env, num_episodes=config.num_episodes,
                seed=seed, max_cycles=max_cycles,
            )
            for r in rows:
                r["run_id"] = run_id
                r["env_id"] = env_id
                r["algorithm"] = "random_baseline"
            all_rows.extend(rows)
    finally:
        env.close()

    # Store raw rows on state for saving to CSV / analysis
    return {
        "metrics_raw_rows": all_rows,
        "status": "executed",
    }
