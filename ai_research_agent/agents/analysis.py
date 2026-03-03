"""Analysis Agent - Synthesizes research findings, identifies gaps, and scores quality."""

import json
import logging
import re

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

from ai_research_agent.config import get_settings
from ai_research_agent.llm import get_llm
from ai_research_agent.state import AgentState

logger = logging.getLogger(__name__)

ANALYSIS_PROMPT = """You are a research analysis expert. Your job is to synthesize research findings,
evaluate their quality and completeness, identify gaps or contradictions, and provide recommendations.

Analyze the provided research findings and return a JSON object with EXACTLY this structure:
{
    "summary": "A comprehensive synthesis of all findings (3-5 paragraphs)",
    "key_insights": ["insight 1", "insight 2", ...],
    "contradictions": ["contradiction 1", ...] or [],
    "gaps": ["gap 1", ...] or [],
    "quality_score": 0.0 to 1.0,
    "recommendations": ["recommendation 1", ...]
}

Quality scoring guidelines:
- 0.0-0.3: Very poor - few sources, shallow content, major gaps
- 0.3-0.5: Below average - some sources but significant gaps remain
- 0.5-0.7: Adequate - reasonable coverage but notable gaps
- 0.7-0.85: Good - solid coverage with minor gaps
- 0.85-1.0: Excellent - comprehensive coverage, multiple corroborating sources

Be thorough and critical. If information is thin or unreliable, the quality score should reflect that.
Return ONLY the JSON object, no other text."""


def _parse_json_safe(text: str) -> dict:
    """Parse JSON with fallback repair for truncated LLM output."""
    # First try: strict=False to allow control characters
    try:
        return json.loads(text, strict=False)
    except json.JSONDecodeError:
        pass

    # Second try: extract quality_score and key fields with regex
    logger.warning("JSON parse failed, attempting regex extraction")
    result = {
        "summary": "",
        "key_insights": [],
        "contradictions": [],
        "gaps": [],
        "quality_score": 0.0,
        "recommendations": [],
    }

    # Extract quality_score
    score_match = re.search(r'"quality_score"\s*:\s*([\d.]+)', text)
    if score_match:
        result["quality_score"] = float(score_match.group(1))

    # Extract summary
    summary_match = re.search(r'"summary"\s*:\s*"((?:[^"\\]|\\.)*)', text)
    if summary_match:
        result["summary"] = summary_match.group(1).replace("\\n", "\n")

    # Extract array fields
    for field in ["key_insights", "contradictions", "gaps", "recommendations"]:
        pattern = rf'"{field}"\s*:\s*\[((?:[^\]]*?))\]'
        match = re.search(pattern, text, re.DOTALL)
        if match:
            items = re.findall(r'"((?:[^"\\]|\\.)*)"', match.group(1))
            result[field] = items

    return result


def _format_findings(findings: list[dict], max_total_chars: int = 8000) -> str:
    """Format research findings into a readable string for the LLM.

    Truncates content per-source to stay within token limits.
    """
    # Calculate max chars per finding to stay within budget
    max_per_finding = max(500, max_total_chars // max(len(findings), 1))

    parts = []
    total_chars = 0
    for i, finding in enumerate(findings, 1):
        content = finding.get("content", finding.get("snippet", "No content"))
        if len(content) > max_per_finding:
            content = content[:max_per_finding] + "..."

        entry = (
            f"--- Source {i} ---\n"
            f"Title: {finding.get('title', 'N/A')}\n"
            f"URL: {finding.get('url', 'N/A')}\n"
            f"Query: {finding.get('query', 'N/A')}\n"
            f"Content:\n{content}\n"
        )

        if total_chars + len(entry) > max_total_chars:
            break
        parts.append(entry)
        total_chars += len(entry)

    return "\n".join(parts)


def analysis_node(state: AgentState) -> dict:
    """Analysis agent node for the LangGraph workflow.

    Synthesizes research findings, evaluates quality, identifies gaps,
    and determines whether more research is needed.
    """
    settings = get_settings()
    topic = state["topic"]
    findings = state.get("research_findings", [])
    iteration = state.get("iteration", 0)
    errors = list(state.get("errors", []))

    logger.info(f"=== Analysis Agent (after iteration {iteration}) ===")
    logger.info(f"Analyzing {len(findings)} research findings")

    if not findings:
        logger.warning("No findings to analyze")
        return {
            "analysis": {
                "summary": "No research findings available for analysis.",
                "key_insights": [],
                "contradictions": [],
                "gaps": [f"No data found on: {topic}"],
                "quality_score": 0.0,
                "recommendations": ["Retry with different search queries"],
            },
            "gaps": [f"No data found on: {topic}"],
            "quality_score": 0.0,
            "status": "analyzed",
            "messages": [AIMessage(content="Analysis: No findings to analyze. Quality score: 0.0")],
            "errors": errors,
        }

    try:
        llm = get_llm(temperature=0.2)

        formatted = _format_findings(findings)

        response = llm.invoke([
            SystemMessage(content=ANALYSIS_PROMPT),
            HumanMessage(
                content=f"Topic: {topic}\n\n"
                        f"Number of sources: {len(findings)}\n\n"
                        f"Research Findings:\n{formatted}"
            ),
        ])

        # Parse the analysis JSON
        text = response.content.strip()
        if text.startswith("```"):
            text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

        analysis = _parse_json_safe(text)

        # Validate and extract fields
        quality_score = float(analysis.get("quality_score", 0.0))
        gaps = analysis.get("gaps", [])

        logger.info(f"Analysis complete: quality={quality_score:.2f}, gaps={len(gaps)}")
        logger.info(f"Key insights: {len(analysis.get('key_insights', []))}")

        return {
            "analysis": analysis,
            "gaps": gaps,
            "quality_score": quality_score,
            "status": "analyzed",
            "messages": [AIMessage(
                content=f"Analysis complete. Quality: {quality_score:.2f}/1.0. "
                        f"Gaps found: {len(gaps)}. "
                        f"Key insights: {len(analysis.get('key_insights', []))}."
            )],
            "errors": errors,
        }

    except json.JSONDecodeError as e:
        error_msg = f"Failed to parse analysis response: {e}"
        logger.error(error_msg)
        errors.append(error_msg)
        # Return a degraded analysis rather than failing
        return {
            "analysis": {
                "summary": response.content if response else "Analysis parsing failed",
                "key_insights": [],
                "contradictions": [],
                "gaps": [],
                "quality_score": 0.5,
                "recommendations": [],
            },
            "gaps": [],
            "quality_score": 0.5,
            "status": "analysis_partial",
            "messages": [AIMessage(content=f"Analysis partially complete (parse error): {error_msg}")],
            "errors": errors,
        }

    except Exception as e:
        error_msg = f"Analysis agent error: {str(e)}"
        logger.error(error_msg)
        errors.append(error_msg)
        return {
            "analysis": None,
            "gaps": [],
            "quality_score": 0.0,
            "status": "analysis_error",
            "messages": [AIMessage(content=f"Analysis error: {error_msg}")],
            "errors": errors,
        }
