import asyncio
import logging
from cmai.main import CMAINetwork
from cmai.user.profile import UserProfile
from cmai.utils.seed import set_global_seed

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Diagnostics")

async def run_diagnostics():
    logger.info("Starting System-Wide Diagnostics...")
    set_global_seed(42)
    
    profile = UserProfile(name="DiagnosticBot")
    cmai = CMAINetwork(profile)
    
    test_queries = [
        "Explain the benefit of vectorization in PyTorch.",
        "How do I optimize VRAM usage for LLMs?"
    ]
    
    results = []
    for query in test_queries:
        logger.info(f"Testing Query: {query}")
        try:
            output = await cmai.run(query)
            # Verify orchestrator is in state
            if "orchestrator" not in output:
                logger.error("Orchestrator missing from state!")
            
            # Verify results
            last_msg = output["messages"][-1].content
            logger.info(f"Final response length: {len(last_msg)}")
            results.append({"query": query, "status": "SUCCESS", "response_preview": last_msg[:50]})
        except Exception as e:
            logger.exception(f"Query FAILED: {query}")
            results.append({"query": query, "status": "FAILED", "error": str(e)})

    # Log results to file
    with open("docs/diagnostic_report_final.md", "w") as f:
        f.write("# Final System Diagnostic Report\n\n")
        f.write("| Query | Status | Preview/Error |\n")
        f.write("| :--- | :--- | :--- |\n")
        for r in results:
            if r["status"] == "SUCCESS":
                f.write(f"| {r['query']} | **{r['status']}** | {r['response_preview']}... |\n")
            else:
                f.write(f"| {r['query']} | **{r['status']}** | {r['error']} |\n")
    
    logger.info("Diagnostics Complete. Report saved to docs/diagnostic_report_final.md")

if __name__ == "__main__":
    asyncio.run(run_diagnostics())
