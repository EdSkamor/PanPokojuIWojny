import logging
from typing import Any

from cmai.user.profile import UserProfile
from cmai.utils.event_bus import event_bus

logger = logging.getLogger("EventHandlers")


def setup_event_handlers(user_profile: UserProfile) -> None:
    """Sets up listeners for the central EventBus."""

    @event_bus.on("KNOWLEDGE_STORED")
    def handle_knowledge_stored(data: dict[str, Any]) -> None:
        logger.info(f"EventHandler: Knowledge stored event received: {data}")
        # Update User Inventory: Step 12 Requirement
        doc_id = data.get("doc_id")
        if doc_id and "known_concepts" in user_profile.inventory:
            # Heuristic: Add the source or type to the inventory
            concept = str(data.get("type", "New Knowledge"))
            if concept not in user_profile.inventory["known_concepts"]:
                user_profile.inventory["known_concepts"].append(concept)
                logger.info(f"UserProfile Inventory updated with: {concept}")

    @event_bus.on("CRITIQUE_FAILED")
    def handle_critique_failed(data: dict[str, Any]) -> None:
        logger.warning(f"EventHandler: Critique failed notification: {data}")

    logger.info("Event handlers successfully registered.")
