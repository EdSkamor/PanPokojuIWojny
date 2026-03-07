from cmai.agents.orchestrator_agent import OrchestratorAgent
from cmai.user.profile import UserProfile


def test_orchestrator_fallback_logic():
    profile = UserProfile(name="Tester")
    orchestrator = OrchestratorAgent(profile)
    
    assert not orchestrator.should_use_fallback()
    
    # 3 failures trigger fallback
    orchestrator.report_llm_failure()
    orchestrator.report_llm_failure()
    orchestrator.report_llm_failure()
    
    assert orchestrator.should_use_fallback()
    assert orchestrator.get_heuristic_response() == "System overload: Context saved for offline processing."
    
    # Success resets it
    orchestrator.reset_llm_failure()
    assert not orchestrator.should_use_fallback()

def test_failure_count_persistence():
    profile = UserProfile(name="Tester")
    orchestrator = OrchestratorAgent(profile)
    
    orchestrator.report_llm_failure()
    assert orchestrator.llm_failure_count == 1
    orchestrator.report_llm_failure()
    assert orchestrator.llm_failure_count == 2
