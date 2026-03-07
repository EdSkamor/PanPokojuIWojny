import logging
import os
from typing import Any

from pydantic import BaseModel

from cmai.utils.event_bus import event_bus

logger = logging.getLogger("ResearchAgent")


class ResearchResult(BaseModel):
    """Structured outcome of a research activity."""

    query: str
    summary: str
    sources: list[str]


async def perform_research(query: str) -> ResearchResult:
    """Fetches web data using Firecrawl (simulated for prototype)."""
    api_key = os.getenv("FIRECRAWL_API_KEY", "MOCK_KEY")
    masked_key = f"{api_key[:4]}***" if api_key else "NONE"
    logger.info(f"Researching: {query} with API Key: {masked_key}")

    # In a real scenario, this would call Firecrawl's /scrape or /search
    # For the prototype, we simulate a web response.
    simulated_summary = f"Research summary for '{query}': The latest trends show significant growth in AI agentic workflows."
    simulated_sources = ["https://example.com/ai-trends", "https://firecrawl.dev"]

    return ResearchResult(
        query=query,
        summary=simulated_summary,
        sources=simulated_sources,
    )


async def research_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node: Executes research based on orchestrator decision."""
    logger.info("Research Node: Performing web research...")
    event_bus.emit("AGENT_STARTED", {"agent": "ResearchAgent"})

    messages = state.get("messages", [])
    if not messages:
        return {"metadata": {"research_error": "No query found"}}

    query = messages[-1].content
    result = await perform_research(query)

    logger.info("Research completed.")

    return {
        "metadata": {
            "research_summary": result.summary,
            "research_sources": result.sources,
        },
    }
