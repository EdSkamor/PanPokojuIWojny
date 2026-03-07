import asyncio
import logging

# Configure Logging
import os
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AnyMessage, HumanMessage
from langgraph.graph import END, StateGraph
from langgraph.graph.message import add_messages

from cmai.agents.critic_agent import critic_node
from cmai.agents.orchestrator_agent import OrchestratorAgent
from cmai.agents.research_agent import research_node
from cmai.agents.speaker_agent import speaker_node
from cmai.agents.teacher_agent import teacher_node
from cmai.models.vram_manager import vram_manager
from cmai.pipelines.ingestion_pipeline import ingestion_node
from cmai.pipelines.update_cycle import UpdateCycle
from cmai.user.profile import UserProfile
from cmai.utils.event_bus import event_bus
from cmai.utils.event_handlers import setup_event_handlers
from cmai.utils.seed import set_global_seed

if not os.path.exists("logs"):
    os.makedirs("logs")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/system.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("CMAINode")


class AgentState(TypedDict):
    """Shared state for the CMAI multi-agent system."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_profile: UserProfile
    current_task: str | None
    vram_status: dict[str, Any]
    evaluation_scores: list[float]
    metadata: dict[str, Any]
    orchestrator: Any  # OrchestratorAgent instance


class CMAINetwork:
    """Entry point for the Cognitive Multi-Agent AI System.
    Defines the LangGraph state machine.
    """

    def __init__(self, user_profile: UserProfile) -> None:
        self.user_profile = user_profile
        self.orchestrator = OrchestratorAgent(user_profile)
        self.update_cycle = UpdateCycle()
        setup_event_handlers(user_profile)
        self.graph = self._build_graph()

    def _build_graph(self):
        workflow = StateGraph(AgentState)

        # Define Nodes
        workflow.add_node("orchestrator", self._call_orchestrator)
        workflow.add_node("research", research_node)
        workflow.add_node("speaker", speaker_node)
        workflow.add_node("teacher", teacher_node)
        workflow.add_node("critic", critic_node)
        workflow.add_node("ingestion", ingestion_node)

        # Define Edges
        workflow.set_entry_point("orchestrator")

        # Linear Flow for "The Crucible" Stress Test
        workflow.add_edge("orchestrator", "research")
        workflow.add_edge("research", "speaker")
        workflow.add_edge("speaker", "critic")
        workflow.add_edge("critic", "teacher")
        workflow.add_edge("teacher", "ingestion")
        workflow.add_edge("ingestion", END)

        return workflow.compile()

    async def _call_orchestrator(self, state: AgentState):
        logger.info("Node: Orchestrator")
        event_bus.emit("AGENT_STARTED", {"agent": "Orchestrator"})
        messages = state["messages"]
        if not messages:
            return {"current_task": "initialization", "orchestrator": self.orchestrator}

        last_msg = messages[-1].content

        # Determine if we should perform a Dual-System Benchmark (Step 7)
        if len(last_msg) > 50 and any(
            kw in last_msg.lower() for kw in ["implement", "architecture", "explain", "how"]
        ):
            logger.info("Triggering Dual-System Benchmark for performance evaluation...")
            vram_manager.prefetch_unload("moonshot-v1-8k")  # Predict experimental model need
            await self.orchestrator.dual_invoke(last_msg)
            vram_manager.unload_model()

        if "research" in last_msg.lower():
            return {"current_task": "research"}

        vram_manager.unload_model()
        return {"current_task": "general conversation"}

    def _route_task(self, state: AgentState) -> str:
        current_task = state.get("current_task", "general conversation")
        if current_task == "research":
            vram_manager.prefetch_unload("qwen2.5")  # Assuming research needs local model next
            return "research"
        return "speaker"

    def _decide_next_step(self, state: AgentState) -> str:
        # Check metadata from Critic Agent
        passed = state["metadata"].get("passed", False)
        if passed:
            logger.info("Critique PASSED. Routing to Ingestion.")
            vram_manager.unload_model()
            return "ingestion"
        logger.info("Critique FAILED. Routing back to Speaker for revision.")
        vram_manager.unload_model()
        return "speaker"

    async def run(self, input_text: str):
        initial_state = {
            "messages": [HumanMessage(content=input_text)],
            "user_profile": self.user_profile,
            "orchestrator": self.orchestrator,
            "current_task": None,
            "vram_status": {},
            "evaluation_scores": [],
            "metadata": {},
        }
        output = initial_state
        async for output_chunk in self.graph.astream(initial_state):
            for key, value in output_chunk.items():
                logger.debug(f"Output from node '{key}': {value}")
            output.update(output_chunk)

        # Step 9: Run Self-Evolution Update Cycle
        self.update_cycle.check_evolution_trigger()

        # Step 10: Trigger Hardware Telemetry
        vram_manager.unload_model()

        return output


async def main() -> None:
    profile = UserProfile(name="Explorer", long_term_goals=["Learn AI Architectures"])
    cmai = CMAINetwork(profile)
    logger.info("CMAI System Initialized. Starting test run...")
    await cmai.run("Initialize system diagnostics.")


if __name__ == "__main__":
    set_global_seed(42)
    asyncio.run(main())
