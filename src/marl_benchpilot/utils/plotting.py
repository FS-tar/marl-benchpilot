"""Plotting utilities: reward curves."""

from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np

from marl_benchpilot.schemas import SettingMetrics


def plot_reward_curves(settings: list[SettingMetrics], output_path: Path) -> None:
    """Plot per-setting reward curves with seed-level curves and mean."""
    fig, ax = plt.subplots(figsize=(10, 5))
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

    for idx, sm in enumerate(settings):
        colour = colours[idx % len(colours)]
        # Plot individual seed curves
        for curve in sm.curves:
            ax.plot(
                range(1, len(curve.rewards) + 1),
                curve.rewards,
                alpha=0.25,
                color=colour,
                linewidth=0.8,
            )
        # Plot mean curve
        if sm.curves:
            max_len = max(len(c.rewards) for c in sm.curves)
            grid = np.full((len(sm.curves), max_len), np.nan)
            for i, c in enumerate(sm.curves):
                grid[i, : len(c.rewards)] = c.rewards
            mean_curve = np.nanmean(grid, axis=0)
            ax.plot(
                range(1, max_len + 1),
                mean_curve,
                color=colour,
                linewidth=2,
                label=f"{sm.setting} (mean ± std)",
            )
            std_curve = np.nanstd(grid, axis=0)
            ax.fill_between(
                range(1, max_len + 1),
                mean_curve - std_curve,
                mean_curve + std_curve,
                color=colour,
                alpha=0.15,
            )

    ax.set_xlabel("Episode")
    ax.set_ylabel("Episode Reward")
    ax.set_title("Mock Reward Curves (smoke test — not real MARL results)")
    ax.legend()
    ax.grid(True, alpha=0.3)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
