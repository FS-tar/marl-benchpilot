"""Tests for Pydantic schemas."""

import pytest

from marl_benchpilot.schemas import (
    ResearchGoal,
    ExperimentPlan,
    ExperimentConfig,
    EpisodeCurve,
    SettingMetrics,
    ExperimentMetrics,
    Diagnosis,
    BenchPilotState,
)


class TestResearchGoal:
    def test_create_default(self):
        g = ResearchGoal(text="test")
        assert g.text == "test"
        assert g.resolved_environment is None

    def test_create_full(self):
        g = ResearchGoal(text="goal", resolved_environment="mpe", resolved_metric="reward")
        assert g.resolved_environment == "mpe"
        assert g.resolved_metric == "reward"


class TestExperimentPlan:
    def test_create_default(self):
        p = ExperimentPlan()
        assert p.environment == "mock_env_v0"
        assert p.num_agents == 2
        assert p.settings == ["baseline", "llm_guided"]

    def test_custom_settings(self):
        p = ExperimentPlan(settings=["baseline"])
        assert len(p.settings) == 1


class TestExperimentConfig:
    def test_create(self):
        c = ExperimentConfig(
            experiment_name="test",
            environment="mock",
            num_agents=3,
            num_episodes=50,
            num_seeds=2,
            settings=["baseline"],
            success_criteria="improve",
        )
        assert c.num_agents == 3
        assert c.smoke_test is True


class TestEpisodeCurve:
    def test_create(self):
        c = EpisodeCurve(seed=42, rewards=[-1.0, -0.5, -0.3])
        assert len(c.rewards) == 3
        assert c.seed == 42


class TestSettingMetrics:
    def test_create(self):
        curves = [EpisodeCurve(seed=0, rewards=[-1.0, -0.5])]
        sm = SettingMetrics(
            setting="baseline",
            curves=curves,
            final_return_mean=-0.5,
            best_return_mean=-0.5,
            auc_mean=-0.75,
            seed_std=0.0,
        )
        assert sm.setting == "baseline"
        assert len(sm.curves) == 1


class TestExperimentMetrics:
    def test_create(self):
        sm = SettingMetrics(setting="baseline", curves=[], seed_std=0.0)
        m = ExperimentMetrics(
            run_id="run001",
            environment="mock",
            settings=[sm],
            improvement={"delta": 0.1},
        )
        assert m.run_id == "run001"
        assert m.improvement is not None


class TestDiagnosis:
    def test_create(self):
        d = Diagnosis(
            reward_improving=True,
            high_seed_variance=False,
            training_unstable=False,
            needs_real_env=True,
            summary="all good",
            severity="ok",
        )
        assert d.severity == "ok"


class TestBenchPilotState:
    def test_create_default(self):
        s = BenchPilotState()
        assert s.status == "init"
        assert s.run_id.startswith("run_")

    def test_create_with_goal(self):
        goal = ResearchGoal(text="test goal")
        s = BenchPilotState(research_goal=goal)
        assert s.research_goal is not None
        assert s.research_goal.text == "test goal"

    def test_model_dump(self):
        s = BenchPilotState()
        d = s.model_dump()
        assert d["status"] == "init"
        assert "run_id" in d
