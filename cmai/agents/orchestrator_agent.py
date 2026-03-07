import json
import logging
import os
import time
from typing import Any

from cmai.evaluation.metrics import MetricsEngine
from cmai.models.model_registry import registry
from cmai.user.profile import UserProfile

logger = logging.getLogger("OrchestratorAgent")


import mlflow
import mlflow.pyfunc


class OrchestratorAgent:
    """Central controller for task routing and pipeline management.
    Now supports Dual-System Architecture for Model Evolution.
    """

    def __init__(self, user_profile: UserProfile) -> None:
        self.user_profile = user_profile
        self.benchmark_path = "cmai/evaluation/benchmark_results.json"
        self.llm_failure_count = 0
        self.fallback_threshold = 3
        
        # Initialize MLflow experiment
        try:
            mlflow.set_experiment("CMAI_Model_Evolution")
        except Exception as e:
            logger.warning("Failed to initialize MLflow experiment: %s", e)

    async def dual_invoke(self, prompt: str) -> dict[str, Any]:
        """Invokes both STABLE and EXPERIMENTAL models and benchmarks them."""
        logger.info("Executing Dual-System Invocation...")

        results = {}
        states = ["STABLE", "EXPERIMENTAL"]

        for state in states:
            from cmai.models.vram_manager import vram_manager
            
            with mlflow.start_run(run_name=f"DualSystem-{state}-{int(time.time())}"):
                start_time = time.time()
                # In a real scenario, we'd track actual load time from VRAMManager
                load_start = time.time()
                # ... loading happens ...
                load_time = time.time() - load_start

                try:
                    # Log parameters to MLflow
                    model_info = registry.get_model_for_state(state)
                    mlflow.log_param("state", state)
                    mlflow.log_param("provider", model_info.get("provider"))
                    mlflow.log_param("model", model_info.get("model"))
                    mlflow.log_param("prompt_preview", prompt[:100])

                    response = await registry.generate_from_state(prompt, state=state)
                    metrics = MetricsEngine.benchmark_model(
                        model_id=state,
                        prompt=prompt,
                        response=response,
                        start_time=start_time,
                        load_time=load_time,
                    )
                    
                    # Log metrics to MLflow
                    mlflow.log_metrics(metrics)
                    
                    # Log VRAM telemetry
                    vram_usage = vram_manager.get_current_vram_usage()
                    if vram_usage:
                        # Extract allocated MB if available
                        allocated_gb = vram_usage.get("allocated_mb", 0) / 1024.0
                        mlflow.log_metric("vram_allocated_gb", allocated_gb)

                    results[state] = {
                        "response": response,
                        "metrics": metrics,
                    }
                except Exception as e:
                    logger.exception("Error during %s invocation: %s", state, e)
                    mlflow.log_param("error", str(e))
                    results[state] = {"error": str(e)}

        self._log_benchmark(prompt, results)
        return results

    def report_llm_failure(self) -> None:
        """Increments the LLM failure counter."""
        self.llm_failure_count += 1
        logger.warning(f"LLM failure reported (Count: {self.llm_failure_count})")

    def reset_llm_failure(self) -> None:
        """Resets the LLM failure counter upon success."""
        if self.llm_failure_count > 0:
            logger.info("LLM success reported: resetting failure counter.")
            self.llm_failure_count = 0

    def should_use_fallback(self) -> bool:
        """Checks if the system should fall back to heuristics."""
        return self.llm_failure_count >= self.fallback_threshold

    def get_heuristic_response(self) -> str:
        """Returns a deterministic baseline response."""
        return "System overload: Context saved for offline processing."

    def _log_benchmark(self, prompt: str, results: dict[str, Any]) -> None:
        """Logs results to benchmark_results.json."""
        logger.info(f"Logging benchmark for prompt: {prompt[:50]}...")
        log_entry = {
            "timestamp": time.time(),
            "prompt": prompt,
            "results": results,
        }

        data = []
        if os.path.exists(self.benchmark_path):
            try:
                with open(self.benchmark_path) as f:
                    data = json.load(f)
            except Exception as e:
                logger.exception(f"Failed to read existing benchmark file: {e}")
                data = []

        data.append(log_entry)

        try:
            os.makedirs(os.path.dirname(self.benchmark_path), exist_ok=True)
            with open(self.benchmark_path, "w") as f:
                json.dump(data, f, indent=4)
            logger.info(f"SUCCESS: Benchmark logged to {os.path.abspath(self.benchmark_path)}")
        except Exception as e:
            logger.exception(f"CRITICAL: Failed to write benchmark log: {e}")

    async def route_task(self, state: dict[str, Any]) -> str:
        """Decision node to determine the next agent or pipeline step."""
        logger.info("Orchestrator routing task...")
        # Basic logic: if research is needed, go there, else speaker
        last_msg = state.get("messages", [])[-1].content.lower()
        if "research" in last_msg or "latest" in last_msg:
            return "research"
        return "speaker"
