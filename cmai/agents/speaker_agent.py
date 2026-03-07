import logging
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage
from pydantic import BaseModel, Field

from cmai.models.model_registry import registry
from cmai.utils.event_bus import event_bus

if TYPE_CHECKING:
    from cmai.agents.orchestrator_agent import OrchestratorAgent
    from cmai.user.profile import UserProfile

logger = logging.getLogger("SpeakerAgent")


class SpeakerResponse(BaseModel):
    """Structured response from the Speaker Agent."""

    content: str = Field(..., description="The main response text")
    tone: str = Field(default="informative", description="The tone of the response")


async def speaker_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node: Generates a validated response based on the current state."""
    logger.info("Speaker Node: Generating structured response...")
    event_bus.emit("AGENT_STARTED", {"agent": "SpeakerAgent"})

    # Extract context from state
    messages = state["messages"]
    user_profile: UserProfile | None = state.get("user_profile")
    current_task = state.get("current_task", "general conversation")

    # Optimized prompt construction
    last_message = messages[-1].content if messages else ""
    prompt = (
        f"Generate a helpful response for the user.\n"
        f"Context: {user_profile}\n"
        f"Current Task: {current_task}\n"
        f"User Message: {last_message}"
    )

    orchestrator: OrchestratorAgent | None = state.get("orchestrator")

    # Check for early fallback
    if orchestrator and orchestrator.should_use_fallback():
        logger.warning("Orchestrator triggers immediate heuristic fallback.")
        return {"messages": [AIMessage(content=orchestrator.get_heuristic_response())]}

    try:
        # Use structured generation with Pydantic validation
        response: SpeakerResponse = await registry.generate_structured(
            prompt, response_model=SpeakerResponse, state="STABLE",
        )
        response_text = response.content
        if orchestrator:
            orchestrator.reset_llm_failure()
        logger.info("Speaker Agent generated a validated response (Tone: %s).", response.tone)
    except Exception as e:
        logger.exception("Speaker Agent validation failed: %s. Reporting to Orchestrator.", e)
        if orchestrator:
            orchestrator.report_llm_failure()
            if orchestrator.should_use_fallback():
                response_text = orchestrator.get_heuristic_response()
            else:
                response_text = (
                    "I encountered a validation error. Here is a safe response: "
                    "I'm processing your request but having trouble formatting the output properly. "
                    "How else can I help you?"
                )
        else:
            response_text = "I encountered an error while generating a response."

    return {"messages": [AIMessage(content=response_text)]}
