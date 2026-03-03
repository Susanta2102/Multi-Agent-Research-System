"""Research Agent - Searches the web and extracts information on a given topic."""

import json
import logging

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

from ai_research_agent.config import get_settings
from ai_research_agent.llm import get_llm
from ai_research_agent.state import AgentState
from ai_research_agent.tools.search import search_web
from ai_research_agent.tools.scraper import scrape_url

logger = logging.getLogger(__name__)

QUERY_GENERATION_PROMPT = """You are a research query generator. Given a topic and optional gaps to fill,
generate focused search queries to find comprehensive, high-quality information.

Rules:
- Generate 3-5 search queries
- Make queries specific and targeted
- Cover different aspects of the topic
- If gaps are provided, focus queries on filling those gaps
- Return ONLY a JSON array of query strings, no other text

Example output: ["query 1", "query 2", "query 3"]"""


def _generate_queries(topic: str, gaps: list[str], llm) -> list[str]:
    """Use the LLM to generate targeted search queries."""
    if gaps:
        user_msg = f"Topic: {topic}\n\nGaps to fill:\n" + "\n".join(f"- {g}" for g in gaps)
    else:
        user_msg = f"Topic: {topic}\n\nGenerate initial research queries covering key aspects of this topic."

    response = llm.invoke([
        SystemMessage(content=QUERY_GENERATION_PROMPT),
        HumanMessage(content=user_msg),
    ])

    try:
        # Parse JSON array from response
        text = response.content.strip()
        # Handle markdown code blocks
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
        queries = json.loads(text)
        if isinstance(queries, list):
            return [str(q) for q in queries]
    except (json.JSONDecodeError, IndexError):
        logger.warning(f"Failed to parse query response, using fallback")

    # Fallback: split by newlines
    return [topic]


def research_node(state: AgentState) -> dict:
    """Research agent node for the LangGraph workflow.

    Generates search queries, searches the web, and extracts content
    from the most relevant results.
    """
    settings = get_settings()
    iteration = state.get("iteration", 0)
    topic = state["topic"]
    gaps = state.get("gaps", [])
    existing_findings = state.get("research_findings", [])
    errors = list(state.get("errors", []))

    logger.info(f"=== Research Agent (iteration {iteration + 1}) ===")
    logger.info(f"Topic: {topic}")
    if gaps:
        logger.info(f"Gaps to address: {gaps}")

    try:
        llm = get_llm(temperature=0.3)

        # Generate search queries
        queries = _generate_queries(topic, gaps, llm)
        logger.info(f"Generated {len(queries)} search queries")

        new_findings = []

        for query in queries:
            # Search
            results = search_web(
                query,
                max_results=settings.max_search_results,
                max_retries=settings.max_retries,
                retry_delay=settings.retry_delay,
            )

            for result in results:
                url = result.get("href", "")

                # Skip already scraped URLs
                if any(f["url"] == url for f in existing_findings + new_findings):
                    continue

                # Scrape content
                content = scrape_url(url, max_retries=2)

                finding = {
                    "query": query,
                    "title": result.get("title", ""),
                    "url": url,
                    "snippet": result.get("body", ""),
                    "content": content if content else result.get("body", ""),
                }
                new_findings.append(finding)

        all_findings = existing_findings + new_findings
        logger.info(
            f"Research complete: {len(new_findings)} new findings, "
            f"{len(all_findings)} total"
        )

        return {
            "search_queries": queries,
            "research_findings": all_findings,
            "iteration": iteration + 1,
            "errors": errors,
            "status": "researched",
            "messages": [AIMessage(
                content=f"Research iteration {iteration + 1}: Found {len(new_findings)} "
                        f"new sources. Total sources: {len(all_findings)}."
            )],
        }

    except Exception as e:
        error_msg = f"Research agent error: {str(e)}"
        logger.error(error_msg)
        errors.append(error_msg)
        return {
            "iteration": iteration + 1,
            "errors": errors,
            "status": "research_error",
            "messages": [AIMessage(content=f"Research error: {error_msg}")],
        }
