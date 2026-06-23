"""LangGraph StateGraph assembly for the MARL-BenchPilot workflow."""

from __future__ import annotations

from langgraph.graph import END, StateGraph

from marl_benchpilot.schemas import BenchPilotState
from marl_benchpilot.nodes.planner import planner_node
from marl_benchpilot.nodes.config_generator import config_generator_node
from marl_benchpilot.nodes.mock_runner import mock_runner_node
from marl_benchpilot.nodes.analyzer import analyzer_node
from marl_benchpilot.nodes.diagnoser import diagnoser_node
from marl_benchpilot.nodes.reporter import reporter_node


def build_workflow() -> StateGraph:
    """Build the MARL-BenchPilot workflow graph.

    Flow: planner -> config_generator -> mock_runner -> analyzer -> diagnoser -> reporter -> END

    Returns a compiled StateGraph ready for invocation.
    """
    workflow = StateGraph(BenchPilotState)

    # Add nodes
    workflow.add_node("planner", planner_node)
    workflow.add_node("config_generator", config_generator_node)
    workflow.add_node("mock_runner", mock_runner_node)
    workflow.add_node("analyzer", analyzer_node)
    workflow.add_node("diagnoser", diagnoser_node)
    workflow.add_node("reporter", reporter_node)

    # Add edges (linear pipeline for MVP v0)
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "config_generator")
    workflow.add_edge("config_generator", "mock_runner")
    workflow.add_edge("mock_runner", "analyzer")
    workflow.add_edge("analyzer", "diagnoser")
    workflow.add_edge("diagnoser", "reporter")
    workflow.add_edge("reporter", END)

    return workflow.compile()
