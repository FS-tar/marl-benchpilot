"""PettingZoo adapter: wraps MPE environments for benchmark use."""

from __future__ import annotations

from typing import Any


def make_env(env_id: str, **kwargs: Any):
    """Create a PettingZoo MPE environment by env_id.

    Args:
        env_id: Short name like 'simple_spread_v3'.
        **kwargs: Forwarded to the environment constructor (e.g. max_cycles).

    Returns:
        A parallel environment instance.
    """
    mapping = {
        "simple_spread_v3": _make_simple_spread_v3,
    }
    factory = mapping.get(env_id)
    if factory is None:
        raise ValueError(
            f"Unknown env_id: {env_id}. Available: {list(mapping.keys())}"
        )
    return factory(**kwargs)


def _make_simple_spread_v3(**kwargs: Any):
    from pettingzoo.mpe import simple_spread_v3

    return simple_spread_v3.parallel_env(**kwargs)


def run_random_episodes(
    env,
    num_episodes: int,
    seed: int,
    max_cycles: int,
) -> list[dict[str, Any]]:
    """Run random-action episodes and return per-episode metrics.

    Each episode runs until termination or max_cycles steps.

    Returns:
        List of dicts with keys: episode, seed, team_return, episode_length,
        and per-agent returns (agent_X_return).
    """
    episodes: list[dict[str, Any]] = []

    for ep in range(num_episodes):
        ep_seed = seed + ep
        observations, _ = env.reset(seed=ep_seed)
        agents = env.agents

        episode_return: float = 0.0
        episode_length: int = 0
        per_agent_return: dict[str, float] = {a: 0.0 for a in agents}

        while True:
            actions = {a: env.action_space(a).sample() for a in agents}
            observations, rewards, terminated, truncated, infos = env.step(
                actions
            )

            for a in agents:
                r = float(rewards[a])
                episode_return += r
                per_agent_return[a] += r

            episode_length += 1

            done_all = all(terminated.values()) or all(truncated.values())
            if done_all:
                break
            if episode_length >= max_cycles:
                break

        row: dict[str, Any] = {
            "episode": ep + 1,
            "seed": ep_seed,
            "team_return": episode_return,
            "episode_length": episode_length,
        }
        for a in agents:
            row[f"{a}_return"] = per_agent_return[a]

        episodes.append(row)

    return episodes
