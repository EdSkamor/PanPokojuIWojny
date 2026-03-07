import asyncio
import logging
import unittest.mock

import mlflow
import torch

from cmai.agents.critic_agent import CriticResponse
from cmai.agents.orchestrator_agent import OrchestratorAgent
from cmai.agents.speaker_agent import SpeakerResponse
from cmai.models.model_registry import registry
from cmai.user.profile import UserProfile
from cmai.utils.seed import set_global_seed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Phase3Verify")

async def verify_phase3():
    logger.info("Starting Phase 3 Verification (Backend-Agnostic)...")
    
    # 1. Verify Seed
    set_global_seed(42)
    val1 = torch.randn(1)
    set_global_seed(42)
    val2 = torch.randn(1)
    assert torch.equal(val1, val2), "Seed consistency failed!"
    logger.info("SUCCESS: Global seed is consistent.")

    # 2. Verify Structured Output Validation (via Mocks)
    with unittest.mock.patch.object(registry, "generate_structured", new_callable=unittest.mock.AsyncMock) as mock_gen:
        mock_gen.return_value = SpeakerResponse(content="Hello World", tone="happy")
        
        from cmai.agents.speaker_agent import speaker_node
        state = {"messages": [], "user_profile": UserProfile(name="Tester"), "current_task": "test"}
        result = await speaker_node(state)
        
        logger.info(f"Speaker Agent result: {result['messages'][-1].content}")
        assert "Hello World" in result["messages"][-1].content
        logger.info("SUCCESS: Speaker Agent structured validation works.")

        mock_gen.return_value = CriticResponse(score=9.5, reasoning="Excellent", passed=True)
        from langchain_core.messages import AIMessage

        from cmai.agents.critic_agent import critic_node
        state = {"messages": [AIMessage(content="Test Response")]}
        result = await critic_node(state)
        
        logger.info(f"Critic Agent result: {result['evaluation_scores']}")
        assert result["evaluation_scores"][0] == 9.5
        logger.info("SUCCESS: Critic Agent structured validation works.")

    # 3. Verify MLflow Tracking
    logger.info("Testing MLflow Logging via Orchestrator...")
    profile = UserProfile(name="Tester")
    orchestrator = OrchestratorAgent(profile)
    
    with unittest.mock.patch.object(registry, "generate_from_state", new_callable=unittest.mock.AsyncMock) as mock_state_gen:
        mock_state_gen.return_value = "Mocked LLM Response"
        
        # This will call dual_invoke and trigger MLflow
        await orchestrator.dual_invoke("Test Prompt")
        
        logger.info("Verifying MLflow Runs...")
        # Search for runs in the specific experiment
        experiment = mlflow.get_experiment_by_name("CMAI_Model_Evolution")
        if experiment is None:
             raise Exception("MLflow Experiment 'CMAI_Model_Evolution' not found!")
        
        runs = mlflow.search_runs(experiment_ids=[experiment.experiment_id])
        logger.info(f"Found {len(runs)} runs in MLflow.")
        
        if len(runs) == 0:
            raise Exception("No runs logged in MLflow!")
        
        # Check if the latest run has the expected metrics
        latest_run = runs.iloc[0]
        logger.info(f"Latest run metrics: {latest_run.filter(like='metrics.')}")
        assert "metrics.generation_time" in latest_run or "metrics.reasoning_score" in latest_run
        logger.info("SUCCESS: MLflow run contains expected metrics.")

    logger.info("Phase 3 Verification Complete.")

if __name__ == "__main__":
    asyncio.run(verify_phase3())
