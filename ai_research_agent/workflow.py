"""LangGraph workflow orchestration for the multi-agent research system.

Defines the state graph with conditional edges for feedback loops:
  Research → Analysis → (gaps found?) → Research (loop) or Report (done)
"""

import logging

from langgraph.graph import END, StateGraph

from ai_research_agent.agents.research import research_node
from ai_research_agent.agents.analysis import analysis_node
from ai_research_agent.agents.report import report_node
from ai_research_agent.state import AgentState

logger = logging.getLogger(__name__)


def should_continue(state: AgentState) -> str:
    """Routing function: decide whether to loop back to research or proceed to report.

    Returns:
        "research" if more research is needed (gaps found, under iteration limit).
        "report" if quality is sufficient or iteration limit reached.
    """
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    quality_score = state.get("quality_score", 0.0)
    gaps = state.get("gaps", [])
    quality_threshold = 0.7  # Will be read from state/config

    logger.info(
        f"Routing decision: iteration={iteration}/{max_iterations}, "
        f"quality={quality_score:.2f}, gaps={len(gaps)}"
    )

    # Stop conditions
    if iteration >= max_iterations:
        logger.info("Max iterations reached → generating report")
        return "report"

    if quality_score >= quality_threshold and not gaps:
        logger.info("Quality threshold met, no gaps → generating report")
        return "report"

    if quality_score >= quality_threshold:
        logger.info("Quality threshold met (minor gaps) → generating report")
        return "report"

    # Continue researching if gaps exist
    if gaps:
        logger.info(f"Gaps found ({len(gaps)}) → continuing research")
        return "research"

    # Default: proceed to report
    logger.info("No gaps identified → generating report")
    return "report"


def build_workflow() -> StateGraph:
    """Build and compile the LangGraph workflow.

    Workflow:
        START → research → analysis → [conditional] → research (loop) or report → END

    The conditional edge implements the feedback loop:
    if the analysis agent identifies gaps and we haven't exceeded max iterations,
    route back to the research agent with the specific gaps to fill.
    """
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("research", research_node)
    workflow.add_node("analysis", analysis_node)
    workflow.add_node("report", report_node)

    # Define edges
    workflow.set_entry_point("research")
    workflow.add_edge("research", "analysis")

    # Conditional edge: analysis → research (loop) or report (done)
    workflow.add_conditional_edges(
        "analysis",
        should_continue,
        {
            "research": "research",
            "report": "report",
        },
    )

    workflow.add_edge("report", END)

    return workflow.compile()


def run_research(topic: str, max_iterations: int = 3) -> AgentState:
    """Run the full research workflow on a topic.

    Args:
        topic: The technical topic to research.
        max_iterations: Maximum research-analysis loop iterations.

    Returns:
        Final AgentState with all findings, analysis, and report.
    """
    logger.info(f"Starting research workflow for: '{topic}'")
    logger.info(f"Max iterations: {max_iterations}")

    app = build_workflow()

    initial_state: AgentState = {
        "topic": topic,
        "search_queries": [],
        "research_findings": [],
        "analysis": None,
        "gaps": [],
        "iteration": 0,
        "max_iterations": max_iterations,
        "quality_score": 0.0,
        "report": "",
        "messages": [],
        "errors": [],
        "status": "started",
    }

    # Run the workflow
    final_state = app.invoke(initial_state)

    logger.info(f"Workflow completed. Status: {final_state.get('status')}")
    logger.info(f"Total iterations: {final_state.get('iteration')}")
    logger.info(f"Final quality score: {final_state.get('quality_score', 0):.2f}")
    logger.info(f"Errors: {len(final_state.get('errors', []))}")

    return final_state
