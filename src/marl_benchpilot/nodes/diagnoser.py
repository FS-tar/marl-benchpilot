"""Diagnoser node: inspect curves and produce a Diagnosis."""

from __future__ import annotations

import numpy as np

from marl_benchpilot.schemas import BenchPilotState, Diagnosis


def diagnoser_node(state: BenchPilotState) -> dict:
    """Inspect the reward curves and produce a structured diagnosis."""
    metrics = state.metrics
    raw_rows = getattr(state, "metrics_raw_rows", None)
    env_is_real = (
        state.experiment_config is not None
        and state.experiment_config.environment.startswith("pettingzoo_mpe_")
    )

    # If real env + no mock metrics, generate a simple diagnosis
    if env_is_real and raw_rows:
        team_returns = [r["team_return"] for r in raw_rows]
        mean_return = sum(team_returns) / len(team_returns) if team_returns else 0.0

        diagnosis = Diagnosis(
            reward_improving=False,
            high_seed_variance=False,
            training_unstable=False,
            needs_real_env=False,
            summary=(
                f"- Random baseline on PettingZoo MPE simple_spread_v3\n"
                f"- Mean team return: {mean_return:.3f}\n"
                f"- {len(raw_rows)} episode(s) collected across {state.experiment_config.num_seeds if state.experiment_config else 1} seed(s)\n"
                f"- This establishes a lower bound for future algorithm comparisons\n"
                f"- No learning was performed — purely random actions"
            ),
            severity="ok",
        )
        return {"diagnosis": diagnosis, "status": "diagnosed"}
    metrics = state.metrics

    reward_improving = True
    high_seed_variance = False
    training_unstable = False

    for sm in metrics.settings:
        if sm.curves:
            max_len = max(len(c.rewards) for c in sm.curves)
            grid = np.full((len(sm.curves), max_len), np.nan)
            for i, c in enumerate(sm.curves):
                grid[i, : len(c.rewards)] = c.rewards

            # Check if reward is improving (first 10% vs last 10% of episodes)
            early = int(max_len * 0.1)
            late_start = int(max_len * 0.9)
            if late_start > early:
                early_mean = np.nanmean(grid[:, :early])
                late_mean = np.nanmean(grid[:, late_start:])
                if late_mean <= early_mean:
                    reward_improving = False

            # Check seed variance (CV > 0.3 = high)
            seed_means = np.nanmean(grid, axis=1)
            cv = float(np.std(seed_means) / (abs(np.mean(seed_means)) + 1e-8))
            if cv > 0.3:
                high_seed_variance = True

            # Check training stability (spikes in mean curve)
            mean_curve = np.nanmean(grid, axis=0)
            diffs = np.abs(np.diff(mean_curve))
            if np.max(diffs) > 3 * np.mean(diffs) + 1e-8:
                training_unstable = True

    # Determine severity
    issues = 0
    if not reward_improving:
        issues += 1
    if high_seed_variance:
        issues += 1
    if training_unstable:
        issues += 1

    if issues == 0:
        severity = "ok"
    elif issues == 1:
        severity = "warning"
    else:
        severity = "critical"

    summary_lines = [
        "- Reward improving: {}".format("yes" if reward_improving else "no"),
        "- High seed variance: {}".format("yes" if high_seed_variance else "no"),
        "- Training unstable: {}".format("yes" if training_unstable else "no"),
        "- Needs real PettingZoo experiments: yes (mock data only)",
    ]

    diagnosis = Diagnosis(
        reward_improving=reward_improving,
        high_seed_variance=high_seed_variance,
        training_unstable=training_unstable,
        needs_real_env=True,
        summary="\n".join(summary_lines),
        severity=severity,
    )

    return {"diagnosis": diagnosis, "status": "diagnosed"}
