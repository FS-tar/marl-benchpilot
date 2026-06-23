"""Analyzer node: compute aggregate statistics from metrics."""

from __future__ import annotations

from marl_benchpilot.schemas import BenchPilotState, EpisodeCurve, SettingMetrics, ExperimentMetrics


def analyzer_node(state: BenchPilotState) -> dict:
    """Compute aggregate statistics and attach them to the state metrics.

    For mock_runner runs, validates and prints a summary.
    For pettingzoo_runner runs, computes summary from raw rows.
    """
    raw_rows = getattr(state, "metrics_raw_rows", None)
    metrics = state.metrics

    # If we have raw rows from pettingzoo_runner, use those
    if raw_rows:
        # Compute per-episode returns per seed
        team_returns = [r["team_return"] for r in raw_rows]
        if team_returns:
            rew_list = team_returns
        else:
            rew_list = [0.0]

        curves = [EpisodeCurve(seed=raw_rows[0].get("seed", 0), rewards=rew_list)]
        sm = SettingMetrics(
            setting="random_baseline",
            curves=curves,
            final_return_mean=float(sum(rew_list) / len(rew_list)) if rew_list else 0.0,
            best_return_mean=float(max(rew_list)) if rew_list else 0.0,
            auc_mean=float(sum(rew_list) / len(rew_list)) if rew_list else 0.0,
            seed_std=0.0,
        )
        metrics = ExperimentMetrics(
            run_id=state.run_id,
            environment=state.experiment_config.environment if state.experiment_config else "unknown",
            settings=[sm],
        )
        return {"metrics": metrics, "status": "analyzed"}

    if metrics is None:
        return {"status": "analyzed", "error_message": "No metrics to analyze."}

    summary_parts: list[str] = []
    for sm in metrics.settings:
        summary_parts.append(
            f"  [{sm.setting}] final_return_mean={sm.final_return_mean:.3f}, "
            f"best_return_mean={sm.best_return_mean:.3f}, "
            f"auc_mean={sm.auc_mean:.3f}, seed_std={sm.seed_std:.3f}"
        )

    if metrics.improvement:
        imp = metrics.improvement
        summary_parts.append(
            f"  Improvement (llm_guided vs baseline): "
            f"final_return_delta={imp.get('final_return_delta', 0):.3f}, "
            f"auc_delta={imp.get('auc_delta', 0):.3f}"
        )

    return {"status": "analyzed"}
