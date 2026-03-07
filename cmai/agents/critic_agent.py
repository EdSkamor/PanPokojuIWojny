import logging
from typing import Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from cmai.models.model_registry import registry
from cmai.utils.event_bus import event_bus

logger = logging.getLogger("CriticAgent")
_evaluation_cache: dict[str, dict[str, Any]] = {}


class CriticResponse(BaseModel):
    """Structured response from the Critic Agent."""

    score: float = Field(..., ge=0, le=10, description="Score from 0 to 10")
    reasoning: str = Field(..., description="Explanation for the score")
    passed: bool = Field(..., description="Whether the response passed criteria")


async def critic_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node: Evaluates the last AI message in the state."""
    logger.info("Critic Node: Evaluating response...")
    event_bus.emit("AGENT_STARTED", {"agent": "CriticAgent"})

    messages = state["messages"]
    if not messages or not isinstance(messages[-1], AIMessage):
        logger.warning("No AI message found to evaluate.")
        return {"evaluation_scores": [0.0], "passed": False}

    last_ai_message = messages[-1].content

    # Structured Output Caching
    import hashlib

    msg_hash = hashlib.md5(last_ai_message.encode()).hexdigest()
    if msg_hash in _evaluation_cache:
        logger.info("CACHED: Reusing previous evaluation for this response.")
        return _evaluation_cache[msg_hash]

    # Real LLM-based evaluation
    from cmai.models.model_registry import registry

    critique_prompt = f"""
    Evaluate the following AI response for quality, accuracy, and technical depth.
    Response to evaluate: "{last_ai_message}"
    
    Provide your evaluation in JSON format with the following fields:
    - score: (float, 0-10)
    - reasoning: (string)
    - passed: (boolean, true if score >= 5)
    """

    orchestrator = state.get("orchestrator")

    try:
        response: CriticResponse = await registry.generate_structured(
            critique_prompt, response_model=CriticResponse, state="STABLE",
        )
        score = response.score
        reasoning = response.reasoning
        passed = response.passed
        if orchestrator:
            orchestrator.reset_llm_failure()
    except Exception as e:
        logger.exception("Critic Agent validation failed: %s. Reporting to Orchestrator.", e)
        if orchestrator:
            orchestrator.report_llm_failure()
        score = 0.0
        reasoning = f"Validation failed: {e}"
        passed = False

    if not passed:
        event_bus.emit("CRITIQUE_FAILED", {"score": score, "reason": reasoning})

    logger.info("Critic Result: Score=%.1f, Passed=%s", score, passed)

    result = {
        "evaluation_scores": [score],
        "metadata": {"critic_reasoning": reasoning, "passed": passed},
    }
    _evaluation_cache[msg_hash] = result
    return result
