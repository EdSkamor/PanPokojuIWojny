import logging
import os
from datetime import datetime
from typing import Any

logger = logging.getLogger("UpdateCycle")


class UpdateCycle:
    """Monitors system logs and performance to trigger model evolution."""

    def __init__(
        self,
        log_path: str = "logs/system.log",
        proposal_dir: str = "docs/proposals",
    ) -> None:
        self.log_path = log_path
        self.proposal_dir = proposal_dir
        if not os.path.exists(self.proposal_dir):
            os.makedirs(self.proposal_dir)

    def analyze_logs(self, window_size: int = 100) -> float:
        """Calculates the error rate from the last N log entries."""
        if not os.path.exists(self.log_path):
            return 0.0

        try:
            with open(self.log_path) as f:
                lines = f.readlines()[-window_size:]

            if not lines:
                return 0.0

            error_count = sum(1 for line in lines if "ERROR" in line)
            error_rate = (error_count / len(lines)) * 100
            logger.info(f"System Error Rate: {error_rate:.2f}%")
            return error_rate
        except Exception as e:
            logger.exception(f"Failed to analyze logs: {e}")
            return 0.0

    def generate_proposal(self, reason: str, metrics: dict[str, Any]):
        """Generates a Markdown evolution proposal."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"proposal_{timestamp}.md"
        filepath = os.path.join(self.proposal_dir, filename)

        proposal_content = f"""# MODEL EVOLUTION PROPOSAL: {timestamp}

## TECHNICAL_JUSTIFICATION
{reason}
- Observed Error Rate: {metrics.get("error_rate", "N/A")}%
- VRAM Efficiency: {metrics.get("vram_efficiency", "N/A")}

## PROPOSED_CHANGES
1. Upgrade EXPERIMENTAL model to a more robust version (e.g., qwen2.5-coder).
2. Adjust context window to reduce OOM errors.
3. Optimize VRAM allocation strategy.

## EXPECTED_IMPROVEMENT
- Reduction in API 404/401 errors.
- Improved reasoning score in benchmarks.
- Lower latency in dual-invocation cycles.

---
*Status: PENDING_APPROVAL*
"""
        with open(filepath, "w") as f:
            f.write(proposal_content)

        logger.info(f"Evolution proposal generated: {filepath}")
        return filepath

    def check_evolution_trigger(self) -> bool:
        """Main loop trigger for evolution check."""
        error_rate = self.analyze_logs()
        if error_rate > 15:
            logger.warning(
                f"High error rate detected ({error_rate:.2f}%). Generating evolution proposal.",
            )
            metrics = {"error_rate": f"{error_rate:.2f}", "vram_efficiency": "LOW"}
            self.generate_proposal("High error rate observed in logs.", metrics)
            return True
        return False


# Approval Flow Logic (Simulated for Step 9)
def apply_evolution(
    proposal_path: str,
    target_state: str = "EXPERIMENTAL",
    user_approved: bool = False,
) -> bool:
    """Applies the proposed evolution.
    EXPERIMENTAL: Auto-applied.
    STABLE: Requires user_approved=True.
    """
    if target_state == "EXPERIMENTAL":
        logger.info(f"Auto-applying evolution to EXPERIMENTAL: {proposal_path}")
        return True
    if target_state == "STABLE" and user_approved:
        logger.info(f"User approved evolution for STABLE: {proposal_path}")
        return True
    logger.info(f"Evolution for {target_state} pending user approval.")
    return False
