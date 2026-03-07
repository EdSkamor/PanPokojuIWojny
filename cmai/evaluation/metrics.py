import logging
import time
from typing import Any

logger = logging.getLogger("MetricsEngine")


class MetricsEngine:
    """Calculates performance and quality metrics for models."""

    @staticmethod
    def calculate_reasoning_score(response: str) -> float:
        """Calculates consistency and logic based on heuristics.
        In a real system, this would use a reference model or formal logic check.
        """
        # Heuristic: Check for structure, keywords like 'therefore', 'because', 'analysis'
        keywords = ["therefore", "because", "consequently", "analysis", "step", "reason", "proof"]
        score = sum(1 for kw in keywords if kw in response.lower())
        # Normalize to 0-10
        return min(10.0, score * 1.5)

    @staticmethod
    def calculate_knowledge_delta(new_info: list[str], existing_info: list[str]) -> float:
        """Measures how much unique information was introduced compared to existing memory."""
        if not new_info:
            return 0.0

        # Simple overlap check
        unique = set(new_info) - set(existing_info)
        return float(len(unique)) / len(new_info) * 10.0

    @staticmethod
    def calculate_vram_efficiency(load_time: float, gen_time: float) -> float:
        """Scores efficiency: (Generation Speed) / (Load Overhead).
        Higher is better.
        """
        if load_time == 0:
            load_time = 0.001  # Prevent div by zero

        # We want low load time and high gen speed (low gen time)
        # Score = 10 / (load_time + gen_time) - simplified
        efficiency = 10.0 / (load_time + gen_time + 0.1)
        return min(10.0, efficiency)

    @classmethod
    def benchmark_model(
        cls,
        model_id: str,
        prompt: str,
        response: str,
        start_time: float,
        load_time: float,
    ) -> dict[str, Any]:
        """Aggregates metrics for a single model invocation."""
        gen_time = time.time() - start_time

        metrics = {
            "reasoning_score": cls.calculate_reasoning_score(response),
            "vram_efficiency": cls.calculate_vram_efficiency(load_time, gen_time),
            "generation_time": gen_time,
            "load_time": load_time,
            "timestamp": time.time(),
        }

        logger.info("Metrics for %s: %s", model_id, metrics)
        return metrics
