import asyncio
import logging
from unittest.mock import patch

from cmai.main import CMAINetwork
from cmai.user.profile import UserProfile

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("StressTest")


async def simulate_critic_rejection_loop() -> None:
    """Simulates a scenario where the Critic rejections a response multiple times."""
    profile = UserProfile(name="Tester", technical_depth=5)
    cmai = CMAINetwork(profile)

    logger.info("Starting Stress Test: Critic Rejection Loop (3x)")

    rejections = [0]

    async def mock_critic_node(state):
        rejections[0] += 1
        if rejections[0] <= 3:
            logger.info(f"MOCK: Critic rejecting response (Attempt {rejections[0]})")
            return {"metadata": {"passed": False, "critic_reasoning": "Simulated failure"}}
        logger.info("MOCK: Critic finally accepting response.")
        return {"metadata": {"passed": True, "critic_reasoning": "Simulated success"}}

    with patch("cmai.agents.critic_agent.critic_node", side_effect=mock_critic_node):
        await cmai.run("Stress test query.")

    logger.info("Stress Test Completed.")
    logger.info(f"Total rejections: {rejections[0] - 1}")

    # Verify inventory update if any knowledge was ingested
    logger.info(f"Final User Inventory: {profile.inventory}")


if __name__ == "__main__":
    asyncio.run(simulate_critic_rejection_loop())
