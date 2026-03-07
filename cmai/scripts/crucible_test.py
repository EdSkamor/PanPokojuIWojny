import asyncio
import logging
import os
import time

from cmai.main import CMAINetwork
from cmai.models.model_registry import initialize_registry
from cmai.user.profile import UserProfile

# Ensure logs and docs directories exist
os.makedirs("logs", exist_ok=True)
os.makedirs("docs", exist_ok=True)

# Configure logging for the test
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler("logs/crucible_test.log"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger("CrucibleTest")

QUESTIONS = [
    "Explain the exact difference between PPO and DPO in reinforcement learning using mathematical formulas.",
    "Write a complete, executable Python script that implements a basic Graph Neural Network from scratch using only NumPy.",
    "Analyze the philosophical implications of Gödel's Incompleteness Theorems on Artificial General Intelligence.",
    "How does RoPE (Rotary Position Embedding) work in modern transformers? Provide the core mechanism.",
    "Diagnose a hypothetical CUDA OutOfMemory error in a distributed training setup using DeepSpeed ZeRO-3. What are the first 3 steps?",
    "Explain quantum entanglement to a 5-year-old, and then strictly adapt the explanation for a post-doc in quantum physics.",
    "What are the step-by-step biological mechanisms of CRISPR-Cas9?",
    "Design a high-level architecture for a real-time trading engine capable of sub-millisecond latency.",
    "Compare the memory hierarchy of an NVIDIA H100 GPU to an AMD MI300X.",
    "Generate a step-by-step logical proof for the irrationality of the square root of 3, and then critique your own proof.",
]


async def run_crucible() -> None:
    logger.info("Starting THE CRUCIBLE - Step 18 Extreme Stress Test")

    # Initialize system
    # Since we removed mocks, we need a real Kimi key or just use Ollama
    # For the test, we'll assume Ollama is running and maybe Kimi is optional
    initialize_registry(kimi_key=os.getenv("KIMI_API_KEY"))

    profile = UserProfile(
        name="Principal Architect",
        long_term_goals=["Validate Cognitive Architecture"],
        stats={"technical_depth": 10, "curiosity_index": 10},
    )
    cmai = CMAINetwork(profile)

    results = []

    for i, question in enumerate(QUESTIONS):
        logger.info(f"CRUCIBLE QUESTION {i + 1}: {question}")

        vram_start = time.time()
        try:
            # Wrap in extra try block for robust traceback logging as requested
            try:
                output = await cmai.run(question)
                
                # Extract data from state
                messages = output.get("messages", [])
                final_response = messages[-1].content if messages else "No output"

                critic_meta = output.get("metadata", {}).get("critic_reasoning", "N/A")
                critic_score = output.get("evaluation_scores", [0.0])[-1]

                memory_event = (
                    "Success" if "ingested_doc_id" in output.get("metadata", {}) else "Failed"
                )

                vram_time = time.time() - vram_start

                results.append(
                    {
                        "q": question,
                        "output": final_response,
                        "critic_score": critic_score,
                        "critic_feedback": critic_meta,
                        "vram_time": f"{vram_time:.2f}s",
                        "memory_event": memory_event,
                    },
                )
            except Exception:
                import traceback
                error_msg = traceback.format_exc()
                logger.error(f"CRUCIBLE CRITICAL ERROR [INTERNAL] on Q{i + 1}:\n{error_msg}")
                raise  # Re-raise to be caught by the outer loop handler

        except Exception as e:
             # This catch ensures the loop continues to the next question
            results.append(
                {
                    "q": question,
                    "error": str(e),
                    "vram_time": "N/A",
                    "memory_event": "Failed",
                },
            )
            logger.warning(f"Question {i+1} failed, but continuing Crucible...")

    # Save to docs/crucible_results.md
    with open("docs/crucible_results.md", "w", encoding="utf-8") as f:
        f.write("# THE CRUCIBLE - Stress Test Results\n\n")
        f.write(f"**Date:** {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write("**Test Mode:** EXTREME (Un-mocked)\n\n")

        for i, res in enumerate(results):
            f.write(f"## Q{i + 1}: {res['q']}\n")
            if "error" in res:
                f.write("**STATUS:** FAILED\n")
                f.write(f"**Error:** `{res['error']}`\n\n")
            else:
                f.write(f"### Raw LLM Output\n{res['output']}\n\n")
                f.write(
                    f"### Critic Score & Feedback\n- **Score:** {res['critic_score']}/10\n- **Feedback:** {res['critic_feedback']}\n\n",
                )
                f.write(
                    f"### Metrics\n- **VRAM Time:** {res['vram_time']}\n- **Memory Event:** {res['memory_event']}\n\n",
                )
            f.write("---\n\n")

    logger.info("THE CRUCIBLE Execution Complete. Results saved to docs/crucible_results.md")


if __name__ == "__main__":
    asyncio.run(run_crucible())
