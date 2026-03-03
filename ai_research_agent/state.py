"""Shared state definition for the multi-agent workflow."""

from __future__ import annotations

from typing import Annotated, TypedDict

from langgraph.graph.message import add_messages


class ResearchFinding(TypedDict):
    """A single research finding from a web source."""

    query: str
    title: str
    url: str
    snippet: str
    content: str


class AnalysisResult(TypedDict):
    """Output from the analysis agent."""

    summary: str
    key_insights: list[str]
    contradictions: list[str]
    gaps: list[str]
    quality_score: float
    recommendations: list[str]


class AgentState(TypedDict):
    """Shared state passed through the LangGraph workflow.

    All agents read from and write to this state. LangGraph manages
    state transitions between nodes automatically.
    """

    # Input
    topic: str

    # Research
    search_queries: list[str]
    research_findings: list[ResearchFinding]

    # Analysis
    analysis: AnalysisResult | None
    gaps: list[str]

    # Workflow control
    iteration: int
    max_iterations: int
    quality_score: float

    # Report
    report: str

    # Observability
    messages: Annotated[list, add_messages]
    errors: list[str]
    status: str
