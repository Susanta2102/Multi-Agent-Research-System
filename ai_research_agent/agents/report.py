"""Report Generation Agent - Produces structured markdown reports with citations."""

import logging
import os
from datetime import datetime, timezone

from langchain_core.messages import AIMessage, SystemMessage, HumanMessage

from ai_research_agent.config import get_settings
from ai_research_agent.llm import get_llm
from ai_research_agent.state import AgentState

logger = logging.getLogger(__name__)

REPORT_PROMPT = """You are a professional technical report writer. Generate a comprehensive,
well-structured research report based on the provided analysis and source materials.

The report MUST follow this exact structure:

# {topic} - Research Report

## Executive Summary
(A concise 2-3 paragraph overview of the key findings and conclusions)

## Table of Contents
(Auto-generated section list)

## 1. Introduction
(Brief context about the topic and why it matters)

## 2. Key Findings
(Detailed findings organized by theme/subtopic, with subsections as needed)

## 3. Analysis & Insights
(Deeper analysis, patterns, trends, and implications)

## 4. Contradictions & Considerations
(Any conflicting information found, with balanced perspective)

## 5. Recommendations
(Actionable recommendations based on the research)

## 6. Conclusion
(Summary and forward-looking statements)

## Sources
(Numbered list of all sources with URLs)

---
*Report generated on {date} by AI Research Agent*

Rules:
- Use proper markdown formatting
- Include inline citations as [Source N] referencing the Sources section
- Be comprehensive but concise
- Base ALL claims on the provided research data
- Do not fabricate information not present in the sources
- Use professional, objective tone"""


def _build_source_list(findings: list[dict]) -> str:
    """Build a deduplicated numbered source list."""
    seen_urls = set()
    sources = []
    for finding in findings:
        url = finding.get("url", "")
        if url and url not in seen_urls:
            seen_urls.add(url)
            title = finding.get("title", "Untitled")
            sources.append(f"[{len(sources) + 1}] {title} - {url}")
    return "\n".join(sources)


def _format_analysis_for_report(
    analysis: dict, findings: list[dict], max_total_chars: int = 8000
) -> str:
    """Format the analysis and findings for the report generation prompt."""
    parts = []

    if analysis:
        parts.append("=== ANALYSIS SUMMARY ===")
        parts.append(analysis.get("summary", "No summary available"))

        if analysis.get("key_insights"):
            parts.append("\n=== KEY INSIGHTS ===")
            for insight in analysis["key_insights"]:
                parts.append(f"- {insight}")

        if analysis.get("contradictions"):
            parts.append("\n=== CONTRADICTIONS ===")
            for c in analysis["contradictions"]:
                parts.append(f"- {c}")

        if analysis.get("recommendations"):
            parts.append("\n=== RECOMMENDATIONS ===")
            for r in analysis["recommendations"]:
                parts.append(f"- {r}")

    # Calculate remaining budget for source materials
    analysis_text = "\n".join(parts)
    remaining = max(2000, max_total_chars - len(analysis_text))
    max_per_source = max(300, remaining // max(len(findings), 1))

    parts.append("\n=== SOURCE MATERIALS ===")
    total_source_chars = 0
    for i, finding in enumerate(findings, 1):
        content = finding.get("content", finding.get("snippet", "N/A"))
        if len(content) > max_per_source:
            content = content[:max_per_source] + "..."

        entry = (
            f"\n--- Source {i} ---\n"
            f"Title: {finding.get('title', 'N/A')}\n"
            f"URL: {finding.get('url', 'N/A')}\n"
            f"Content: {content}\n"
        )
        if total_source_chars + len(entry) > remaining:
            break
        parts.append(entry)
        total_source_chars += len(entry)

    return "\n".join(parts)


def report_node(state: AgentState) -> dict:
    """Report generation agent node for the LangGraph workflow.

    Produces a structured markdown report from analysis results
    and research findings.
    """
    settings = get_settings()
    topic = state["topic"]
    analysis = state.get("analysis")
    findings = state.get("research_findings", [])
    errors = list(state.get("errors", []))

    logger.info("=== Report Generation Agent ===")
    logger.info(f"Generating report for: {topic}")
    logger.info(f"Using {len(findings)} sources")

    try:
        llm = get_llm(temperature=0.4)

        now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        formatted_data = _format_analysis_for_report(analysis, findings)
        source_list = _build_source_list(findings)

        prompt = REPORT_PROMPT.replace("{topic}", topic).replace("{date}", now)

        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(
                content=f"Generate a comprehensive research report on: {topic}\n\n"
                        f"Available data:\n{formatted_data}\n\n"
                        f"Source list for citations:\n{source_list}"
            ),
        ])

        report = response.content

        # Save report to file
        os.makedirs(settings.output_dir, exist_ok=True)
        safe_topic = "".join(c if c.isalnum() or c in " -_" else "" for c in topic)
        safe_topic = safe_topic.replace(" ", "_")[:50]
        filename = f"{safe_topic}_report.md"
        filepath = os.path.join(settings.output_dir, filename)

        with open(filepath, "w", encoding="utf-8") as f:
            f.write(report)

        logger.info(f"Report saved to: {filepath}")

        return {
            "report": report,
            "status": "completed",
            "messages": [AIMessage(
                content=f"Report generated successfully ({len(report)} chars). Saved to {filepath}"
            )],
            "errors": errors,
        }

    except Exception as e:
        error_msg = f"Report generation error: {str(e)}"
        logger.error(error_msg)
        errors.append(error_msg)

        # Generate a minimal fallback report
        fallback = _generate_fallback_report(topic, analysis, findings)

        return {
            "report": fallback,
            "status": "completed_with_errors",
            "messages": [AIMessage(content=f"Report generated with fallback: {error_msg}")],
            "errors": errors,
        }


def _generate_fallback_report(topic: str, analysis: dict | None, findings: list[dict]) -> str:
    """Generate a basic report without the LLM as a fallback."""
    now = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
    lines = [
        f"# {topic} - Research Report",
        "",
        "## Executive Summary",
        "",
        analysis.get("summary", "Analysis summary unavailable.") if analysis else "No analysis available.",
        "",
        "## Key Findings",
        "",
    ]

    if analysis and analysis.get("key_insights"):
        for insight in analysis["key_insights"]:
            lines.append(f"- {insight}")
    else:
        lines.append("No key insights available.")

    lines.extend(["", "## Sources", ""])
    seen = set()
    for i, f in enumerate(findings, 1):
        url = f.get("url", "")
        if url and url not in seen:
            seen.add(url)
            lines.append(f"{i}. [{f.get('title', 'Source')}]({url})")

    lines.extend([
        "",
        "---",
        f"*Report generated on {now} by AI Research Agent (fallback mode)*",
    ])

    return "\n".join(lines)
