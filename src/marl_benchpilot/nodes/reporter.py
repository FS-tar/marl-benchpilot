"""Reporter node: generate the final Markdown report."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from marl_benchpilot.schemas import BenchPilotState


def _fmt(value: Optional[float], precision: int = 3) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{precision}f}"


def _is_real_env(config) -> bool:
    """Check whether the environment is a real PettingZoo MPE env."""
    if config is None:
        return False
    return config.environment.startswith("pettingzoo_mpe_")


def reporter_node(state: BenchPilotState) -> dict:
    """Generate the final Markdown report from all state fields."""
    plan = state.experiment_plan
    config = state.experiment_config
    metrics = state.metrics
    diagnosis = state.diagnosis
    raw_rows = getattr(state, "metrics_raw_rows", None)

    lines: list[str] = []

    env_is_real = _is_real_env(config)

    # Title
    if env_is_real:
        lines.append("# MARL-BenchPilot Random Baseline Report")
    else:
        lines.append("# MARL-BenchPilot Smoke Test Report")
    lines.append("")
    lines.append(f"**Run ID**: `{state.run_id}`")
    lines.append(f"**Generated**: {state.run_id}")
    lines.append("")

    # Project goal
    lines.append("## 1. Project Goal")
    lines.append("")
    if state.research_goal:
        lines.append(f"{state.research_goal.text}")
    else:
        lines.append("(No research goal specified.)")
    lines.append("")

    # Configuration
    lines.append("## 2. Configuration")
    lines.append("")
    if config:
        if env_is_real:
            # v1: real PettingZoo config — use accurate labels
            # Infer num_agents from raw rows (agent_X_return keys) or fall back to config
            num_agents = config.num_agents
            if raw_rows:
                agent_keys = [k for k in raw_rows[0].keys()
                              if k.endswith("_return")]
                if agent_keys:
                    num_agents = len(agent_keys)

            lines.append("| Parameter | Value |")
            lines.append("|-----------|-------|")
            lines.append(f"| Backend | PettingZoo MPE |")
            lines.append(f"| Environment | simple_spread_v3 |")
            lines.append(f"| Algorithm | random_baseline |")
            lines.append(f"| Baseline type | random-action baseline |")
            lines.append(f"| Num agents | {num_agents} |")
            lines.append(f"| Num episodes | {config.num_episodes} |")
            lines.append(f"| Num seeds | {config.num_seeds} |")
            lines.append(f"| Max cycles | {config.max_cycles} |")
            lines.append(f"| LLM guided | False |")
            lines.append(f"| Smoke / mock data | False |")
        else:
            lines.append("| Parameter | Value |")
            lines.append("|-----------|-------|")
            lines.append(f"| Environment | {config.environment} |")
            lines.append(f"| Num agents | {config.num_agents} |")
            lines.append(f"| Num episodes | {config.num_episodes} |")
            lines.append(f"| Num seeds | {config.num_seeds} |")
            lines.append(f"| Settings | {', '.join(config.settings)} |")
            lines.append(f"| Smoke test | {config.smoke_test} |")
            if getattr(config, "max_cycles", None):
                lines.append(f"| Max cycles | {config.max_cycles} |")
    lines.append("")

    # Output files
    lines.append("## 3. Output Files")
    lines.append("")
    lines.append("| File | Path | Description |")
    lines.append("|------|------|-------------|")
    lines.append(f"| Plan (YAML) | `{state.plan_yaml_path}` | Experiment plan |")
    lines.append(f"| State (JSON) | `{state.state_json_path}` | Full workflow state |")
    if raw_rows:
        lines.append(f"| Metrics (CSV) | `{state.metrics_csv_path}` | Aggregate summary metrics |")
        # raw_metrics.csv path
        raw_path = str(Path(state.run_dir) / "raw_metrics.csv")
        lines.append(f"| Raw Metrics (CSV) | `{raw_path}` | Per-episode rollout metrics |")
    else:
        lines.append(f"| Metrics (CSV) | `{state.metrics_csv_path}` | Aggregate summary metrics |")
    lines.append(f"| Reward curve (PNG) | `{state.reward_curve_png_path}` | Reward curves |")
    lines.append(f"| Diagnosis (MD) | `{state.diagnosis_md_path}` | Diagnosis summary |")
    lines.append(f"| Report (MD) | `{state.report_md_path}` | This report |")
    lines.append("")

    # Raw metrics table (for real env runs)
    if raw_rows:
        lines.append("## 4. Random Baseline Metrics")
        lines.append("")
        lines.append("### Per-Episode Summary")
        lines.append("")
        # Determine columns
        keys = list(raw_rows[0].keys())
        lines.append("| " + " | ".join(keys) + " |")
        lines.append("|" + "|".join(["---" for _ in keys]) + "|")
        for row in raw_rows[:20]:  # first 20 rows only
            vals = [str(row.get(k, "")) for k in keys]
            lines.append("| " + " | ".join(vals) + " |")
        if len(raw_rows) > 20:
            lines.append(f"| ... | ... ({len(raw_rows) - 20} more rows) |")
        lines.append("")

        # Compute summary stats
        if raw_rows:
            team_returns = [r["team_return"] for r in raw_rows]
            ep_lengths = [r["episode_length"] for r in raw_rows if "episode_length" in r]
            lines.append("### Summary Statistics")
            lines.append("")
            lines.append(f"- **Mean team return**: {sum(team_returns)/len(team_returns):.3f}")
            lines.append(f"- **Min team return**: {min(team_returns):.3f}")
            lines.append(f"- **Max team return**: {max(team_returns):.3f}")
            if ep_lengths:
                lines.append(f"- **Mean episode length**: {sum(ep_lengths)/len(ep_lengths):.1f}")
            lines.append("")

        lines.append("> ✅ **This run uses a random-action baseline on a real PettingZoo MPE")
        lines.append("> environment (simple_spread_v3).** No learning algorithm was used —")
        lines.append("> every agent takes uniformly random actions at each step.")
        lines.append("")

    # Metrics table (from mock_runner)
    if metrics and metrics.settings:
        lines.append("## 5. Aggregate Metrics")
        lines.append("")
        lines.append("| Setting | Final Return Mean | Best Return Mean | AUC Mean | Seed Std |")
        lines.append("|---------|-------------------|------------------|----------|----------|")
        for sm in metrics.settings:
            lines.append(
                f"| {sm.setting} | {_fmt(sm.final_return_mean)} | "
                f"{_fmt(sm.best_return_mean)} | {_fmt(sm.auc_mean)} | {_fmt(sm.seed_std)} |"
            )
        if metrics.improvement:
            lines.append("")
            lines.append("**Improvement:**")
            lines.append("")
            imp = metrics.improvement
            lines.append(f"- Final return delta: {_fmt(imp.get('final_return_delta'))}")
            lines.append(f"- AUC delta: {_fmt(imp.get('auc_delta'))}")
        lines.append("")

    # Curve description
    if not env_is_real:
        lines.append("## 6. Reward Curve")
        lines.append("")
        lines.append("The reward curve plot (`reward_curve.png`) shows:")
        lines.append("")
        lines.append("- **Baseline** (blue): Slow improvement, plateaus at a lower return level.")
        lines.append("- **LLM-guided** (orange): Faster improvement, plateaus at a higher return level.")
        lines.append("- Shaded regions indicate ±1 standard deviation across seeds.")
        lines.append("")
        lines.append("> ⚠️ **These are mock/synthetic curves generated by the smoke-test runner.**")
        lines.append("> They do NOT represent real MARL training results. The purpose is to validate")
        lines.append("> that the full workflow (plan → execute → analyze → diagnose → report) runs")
        lines.append("> end-to-end without errors.")
        lines.append("")

    # Diagnosis
    diag_section = "7" if not env_is_real else "5" if metrics and metrics.settings else "5"
    lines.append(f"## {diag_section}. Diagnosis")
    lines.append("")
    if diagnosis:
        lines.append(f"**Severity**: `{diagnosis.severity}`")
        lines.append("")
        lines.append(diagnosis.summary)
    lines.append("")

    # Next steps
    next_section = str(int(diag_section) + 1)
    lines.append(f"## {next_section}. Next Steps")
    lines.append("")
    if env_is_real:
        lines.append("1. ✅ MVP v1: PettingZoo MPE random baseline — complete (this run).")
        lines.append("2. ⏭️ MVP v2: Integrate a real MARL algorithm (IPPO/MAPPO).")
        lines.append("3. ⏭️ MVP v4: Enable LLM-generated reward shaping and curriculum learning.")
        lines.append("")
        lines.append("## Disclaimer")
        lines.append("")
        lines.append("> **This report reflects a random-action baseline on PettingZoo MPE.**")
        lines.append("> **No learning algorithm was used — results serve as a lower bound for")
        lines.append("> future algorithm comparisons.**")
        lines.append("> **This project is a personal research training project.**")
    else:
        lines.append("1. ✅ MVP v0 smoke test — complete (this run).")
        lines.append("2. ⏭️ MVP v1: Install PettingZoo and run with real environments.")
        lines.append("3. ⏭️ MVP v1: Replace mock_runner with real random/heuristic agent interaction.")
        lines.append("4. ⏭️ MVP v2: Integrate a real MARL algorithm (IPPO/MAPPO).")
        lines.append("5. ⏭️ MVP v4: Enable LLM-generated reward shaping and curriculum learning.")
        lines.append("")
        lines.append("## Disclaimer")
        lines.append("")
        lines.append("> **This report is a smoke test of the MARL-BenchPilot engineering pipeline.**")
        lines.append("> **All metrics, curves, and analysis are based on synthetic/mock data.**")
        lines.append("> **They do NOT represent real multi-agent reinforcement learning results.**")
        lines.append("> **This project is a personal research training project.**")
    lines.append("")

    report = "\n".join(lines)
    return {"status": "reported", "report_content": report}
