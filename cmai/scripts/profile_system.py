import asyncio
import cProfile
import io
import logging
import pstats
import time

from cmai.main import CMAINetwork
from cmai.user.profile import UserProfile

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("Profiler")


async def run_profile() -> None:
    """Runs a full system loop under profiling to identify bottlenecks."""
    logger.info("Initializing system for profiling...")
    user_profile = UserProfile(username="protest", interests=["high-performance computing"])
    network = CMAINetwork(user_profile)

    pr = cProfile.Profile()
    pr.enable()

    logger.info("Starting performance-critical loop...")
    start_time = time.time()

    # Simulate a complex user query
    await network.run(
        "Explain the optimization of KV-cache in distributed LLM architectures.",
    )

    duration = time.time() - start_time
    pr.disable()

    logger.info(f"System loop completed in {duration:.4f}s")

    # Analyze profile results
    s = io.StringIO()
    sortby = pstats.SortKey.CUMULATIVE
    ps = pstats.Stats(pr, stream=s).sort_stats(sortby)
    ps.print_stats(20)  # Top 20 functions

    # Check TTFT/TPS from logs (simulated analysis)


if __name__ == "__main__":
    asyncio.run(run_profile())
