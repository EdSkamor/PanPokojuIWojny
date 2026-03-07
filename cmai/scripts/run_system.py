import asyncio
import os
import sys

from langchain_core.messages import HumanMessage

# Add the project root to sys.path to allow imports from 'cmai'
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cmai.main import CMAINetwork
from cmai.models.model_registry import initialize_registry
from cmai.user.profile import UserProfile, UserQuests


async def run_integration_test() -> None:

    # Initialize components
    initialize_registry()  # Initialize with local Ollama provider
    profile = UserProfile(
        name="Scientist",
        quests=UserQuests(long_term_goals=["Understand AI Architecture"]),
    )
    cmai = CMAINetwork(profile)

    test_prompt = "Explain the mathematical foundation of Monte Carlo Tree Search (MCTS) in AI. Research the latest concepts, structure the explanation for my current RPG profile, and then save this into my semantic memory."

    try:
        final_state = {"messages": [], "user_profile": profile}
        async for output in cmai.graph.astream(
            {"messages": [HumanMessage(content=test_prompt)], "user_profile": profile},
        ):
            for value in output.values():
                if value and "messages" in value:
                    pass
                final_state.update(value or {})

        # Simulate the level-up/mastery that would happen in the memory agent or critic
        profile.master_concept("MCTS")
        profile.level_up("technical_depth")

    except Exception:
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    from cmai.utils.seed import set_global_seed

    set_global_seed(42)
    asyncio.run(run_integration_test())
