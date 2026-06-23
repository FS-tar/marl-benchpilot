"""Mock runner node: generate toy reward curves."""

from __future__ import annotations

import numpy as np

from marl_benchpilot.schemas import (
    BenchPilotState,
    EpisodeCurve,
    ExperimentMetrics,
    SettingMetrics,
)


def _generate_curve(num_episodes: int, seed: int, setting: str) -> list[float]:
    """Generate a toy reward curve that looks vaguely like RL training.

    - baseline: slow learning, plateaus low
    - llm_guided: faster learning, plateaus higher
    """
    rng = np.random.RandomState(seed)  # noqa: NPY002 — numpy<2.0 compatibility
    t = np.arange(num_episodes, dtype=np.float64)

    if setting == "baseline":
        # Slow sigmoid, plateaus around 0.4 with noise
        asymptote = -0.3 + rng.normal(0, 0.05)
        scale = 0.8 + rng.normal(0, 0.05)
        midpoint = 60 + rng.randint(-10, 10)
        steepness = 0.05 + rng.normal(0, 0.005)
    else:  # llm_guided
        asymptote = -0.15 + rng.normal(0, 0.03)
        scale = 1.0 + rng.normal(0, 0.04)
        midpoint = 35 + rng.randint(-8, 8)
        steepness = 0.08 + rng.normal(0, 0.005)

    signal = -asymptote + scale / (1.0 + np.exp(-steepness * (t - midpoint)))
    noise = rng.normal(0, 0.03, size=num_episodes)
    rewards = signal + noise

    # Scale to negative values (like MARL cooperative tasks)
    return (-rewards).tolist()


def mock_runner_node(state: BenchPilotState) -> dict:
    """Run toy experiments for each setting and seed, produce metrics."""
    config = state.experiment_config
    settings_metrics: list[SettingMetrics] = []

    for setting in config.settings:
        curves: list[EpisodeCurve] = []
        for seed_idx in range(config.num_seeds):
            actual_seed = config.seed + seed_idx + (0 if setting == "baseline" else 100)
            rewards = _generate_curve(config.num_episodes, actual_seed, setting)
            curves.append(EpisodeCurve(seed=actual_seed, rewards=rewards))

        # Compute aggregate metrics
        all_rewards = np.array([c.rewards for c in curves])
        final_returns = all_rewards[:, -1]
        best_returns = np.max(all_rewards, axis=1)
        aucs = np.trapezoid(all_rewards, axis=1)

        sm = SettingMetrics(
            setting=setting,
            curves=curves,
            final_return_mean=float(np.mean(final_returns)),
            best_return_mean=float(np.mean(best_returns)),
            auc_mean=float(np.mean(aucs)),
            seed_std=float(np.std(final_returns)),
        )
        settings_metrics.append(sm)

    # Compute improvement of llm_guided over baseline
    improvement: dict[str, float] = {}
    baseline = {sm.setting: sm for sm in settings_metrics}.get("baseline")
    guided = {sm.setting: sm for sm in settings_metrics}.get("llm_guided")
    if baseline and guided:
        improvement["final_return_delta"] = guided.final_return_mean - baseline.final_return_mean
        improvement["auc_delta"] = guided.auc_mean - baseline.auc_mean
        improvement["seed_std_ratio"] = (
            guided.seed_std / baseline.seed_std if baseline.seed_std > 0 else 1.0
        )

    metrics = ExperimentMetrics(
        run_id=state.run_id,
        environment=config.environment,
        settings=settings_metrics,
        improvement=improvement,
    )

    return {"metrics": metrics, "status": "executed"}
