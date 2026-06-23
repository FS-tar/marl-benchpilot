"""Analyzer node: compute aggregate statistics from metrics."""

from __future__ import annotations

from marl_benchpilot.schemas import BenchPilotState


def analyzer_node(state: BenchPilotState) -> dict:
    """Compute aggregate statistics and attach them to the state metrics.

    The heavy lifting is done in mock_runner; this node validates and
    prints a summary. In future versions this may compute additional
    derived metrics (e.g., convergence episode, IQR).
    """
    metrics = state.metrics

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
