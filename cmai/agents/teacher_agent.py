import logging
from typing import TYPE_CHECKING, Any

from langchain_core.messages import AIMessage

from cmai.utils.event_bus import event_bus

if TYPE_CHECKING:
    from cmai.user.profile import UserProfile

logger = logging.getLogger("TeacherAgent")


async def teacher_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node: Adapts the Speaker's response based on the User's RPG profile."""
    logger.info("Teacher Node: Adapting response for the user...")
    event_bus.emit("AGENT_STARTED", {"agent": "TeacherAgent"})

    messages = state.get("messages", [])
    user_profile: UserProfile | None = state.get("user_profile")

    if not messages or not isinstance(messages[-1], AIMessage) or not user_profile:
        return {}

    original_content = messages[-1].content
    stats = user_profile.stats

    adapted_content = original_content

    # 1. Technical Depth Adjustment (LaTeX/Code)
    if stats.technical_depth >= 7:
        adapted_content = f"### [Expert Insight]\n{adapted_content}\n\n*Technical Note: Implementing this requires specialized knowledge of the underlying mathematical frameworks.*"
    elif stats.technical_depth <= 3:
        adapted_content = f"### [Foundational Learning]\n{adapted_content}\n\n*Analogy: Think of this like a library where books are organized by topic.*"

    # 2. Curiosity Index Adjustment (Deep Dives)
    if stats.curiosity_index >= 8:
        adapted_content += "\n\n---\n**🚀 Level Up Quest: Deep Dive**\nWould you like to explore the related concepts of 'Asymptotic Complexity' or 'Distributed Systems'?"

    logger.info("Response adapted successfully.")

    # We replace the last message with the adapted one
    new_messages = [*messages[:-1], AIMessage(content=adapted_content)]

    return {"messages": new_messages}
