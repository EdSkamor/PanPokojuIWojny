import asyncio
import os
import sys

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cmai.pipelines.update_cycle import UpdateCycle, apply_evolution


def simulate_failures(log_path="logs/system.log", count=20) -> None:
    """Simulates log entries with high error rate."""
    if not os.path.exists("logs"):
        os.makedirs("logs")

    with open(log_path, "a") as f:
        f.writelines(
            f"2026-03-06 21:35:{i:02} - UpdateCycle - ERROR - Simulated Failure {i}\n"
            for i in range(count)
        )


async def test_step9() -> None:

    log_path = "logs/system.log"
    # Ensure log file exists and is clean-ish for the test
    if os.path.exists(log_path):
        # We'll just append failures to ensure > 15% rate if we analyze the last 100
        pass

    simulate_failures(log_path, count=25)

    cycle = UpdateCycle(log_path=log_path)
    triggered = cycle.check_evolution_trigger()

    if triggered:
        # Find the latest proposal
        proposals = os.listdir("docs/proposals")
        proposals.sort()
        latest_proposal = os.path.join("docs/proposals", proposals[-1])

        apply_evolution(latest_proposal, target_state="EXPERIMENTAL")

        apply_evolution(latest_proposal, target_state="STABLE", user_approved=False)

        apply_evolution(latest_proposal, target_state="STABLE", user_approved=True)
    else:
        pass


if __name__ == "__main__":
    asyncio.run(test_step9())
