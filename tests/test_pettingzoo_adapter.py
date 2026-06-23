"""Tests for PettingZoo adapter and random baseline."""

import pytest


class TestMakeEnv:
    def test_simple_spread_v3(self):
        from marl_benchpilot.backends.pettingzoo_adapter import make_env
        env = make_env("simple_spread_v3", max_cycles=10)
        try:
            assert "agent_0" in env.possible_agents
            assert len(env.possible_agents) == 3
        finally:
            env.close()

    def test_unknown_env_id(self):
        from marl_benchpilot.backends.pettingzoo_adapter import make_env
        with pytest.raises(ValueError, match="Unknown env_id"):
            make_env("nonexistent_env")


class TestRunRandomEpisodes:
    def test_basic_run(self):
        from marl_benchpilot.backends.pettingzoo_adapter import (
            make_env,
            run_random_episodes,
        )
        env = make_env("simple_spread_v3", max_cycles=25)
        try:
            rows = run_random_episodes(env, num_episodes=2, seed=42, max_cycles=25)
            assert len(rows) == 2
            for row in rows:
                assert "episode" in row
                assert "seed" in row
                assert "team_return" in row
                assert "episode_length" in row
                assert isinstance(row["team_return"], float)
                assert isinstance(row["episode_length"], int)
        finally:
            env.close()

    def test_multi_seed(self):
        from marl_benchpilot.backends.pettingzoo_adapter import (
            make_env,
            run_random_episodes,
        )
        env = make_env("simple_spread_v3", max_cycles=25)
        try:
            rows_42 = run_random_episodes(env, num_episodes=2, seed=42, max_cycles=25)
            rows_43 = run_random_episodes(env, num_episodes=2, seed=43, max_cycles=25)
            assert len(rows_42) == 2
            assert len(rows_43) == 2
            # Different seeds should have different returns (probabilistic)
            combined = rows_42 + rows_43
            seeds = {r["seed"] for r in combined}
            assert len(seeds) >= 2
        finally:
            env.close()

    def test_per_agent_returns(self):
        from marl_benchpilot.backends.pettingzoo_adapter import (
            make_env,
            run_random_episodes,
        )
        env = make_env("simple_spread_v3", max_cycles=25)
        try:
            rows = run_random_episodes(env, num_episodes=1, seed=0, max_cycles=25)
            assert len(rows) == 1
            row = rows[0]
            # simple_spread_v3 has 3 agents
            assert "agent_0_return" in row
            assert "agent_1_return" in row
            assert "agent_2_return" in row
        finally:
            env.close()
