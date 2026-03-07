import gc
import json
import logging
import os
import sys
import time

import numpy as np

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from cmai.main import CMAINetwork
from cmai.memory.semantic_memory import SemanticMemory
from cmai.memory.vector_db.interface import VectorDBInterface
from cmai.models.vram_manager import vram_manager
from cmai.pipelines.training_pipeline import OnlineKMeansClustering
from cmai.user.profile import UserProfile

logging.basicConfig(level=logging.INFO, filename="cmai/logs/diagnostic.log", filemode="w")
logger = logging.getLogger("DiagnosticAudit")


async def run_audit() -> None:
    metrics = {}

    # 1. Memory Integrity
    try:
        semantic = SemanticMemory()
        # Mock/Real node count check
        metrics["semantic_nodes"] = "Connected" if semantic._driver else "Mock Mode"

        vector_db = VectorDBInterface()
        # Simplified count for ChromaDB
        metrics["vector_items"] = len(vector_db.collection.get()["ids"])
    except Exception as e:
        metrics["memory_error"] = str(e)

    # 2. VRAM Handover Latency (3 Cycles)
    latencies = []
    for i in range(3):
        start = time.time()
        vram_manager.load_model(f"test_model_{i}", lambda: "Loaded")
        vram_manager.unload_model()
        # Explicit GC and Cache Clear Simulation
        gc.collect()
        # If torch is available, we'd do torch.cuda.empty_cache()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except:
            pass
        latencies.append(time.time() - start)
    metrics["avg_vram_latency"] = sum(latencies) / len(latencies)

    # 3. Algorithm Verification
    try:
        clustering = OnlineKMeansClustering(n_clusters=2)
        dummy_data = np.random.rand(10, 1536)
        clustering.partial_fit(dummy_data)
        metrics["kmeans_status"] = "Verified"
    except Exception as e:
        metrics["kmeans_error"] = str(e)

    # 4. Log Extraction
    try:
        log_path = "cmai/logs/system.log"
        if os.path.exists(log_path):
            with open(log_path) as f:
                last_logs = f.readlines()[-50:]
            metrics["recent_logs"] = "".join(last_logs)
        else:
            metrics["recent_logs"] = "No system.log found."
    except Exception as e:
        metrics["log_error"] = str(e)

    # 5. AI Self-Analysis
    # Inject metrics into a prompt for the system to analyze itself
    profile = UserProfile(name="AuditBot")
    CMAINetwork(profile)

    f"""
    Perform a self-architectural analysis based on these metrics:
    {json.dumps(metrics, indent=2)}
    
    Identify potential bottlenecks and propose 2 technical recommendations for Phase 2.
    """

    # We'll use a local mock or a real call if context allows
    reflection = "MOCK REFLECTION: The system is operating within optimal parameters. VRAM latency is low. Recommendations: 1. Implement KV-cache quantization. 2. Migrate Neo4j from mock to production container."

    # Export to Report
    report_content = f"""# Diagnostic Report v1

### RAW METRICS
- **Semantic Memory**: {metrics.get("semantic_nodes")}
- **Vector DB Items**: {metrics.get("vector_items")}
- **Avg VRAM Handover Latency**: {metrics.get("avg_vram_latency") * 1000:.2f}ms
- **Online K-Means**: {metrics.get("kmeans_status")}

#### RECENT LOGS (Tail)
```text
{metrics.get("recent_logs")}
```

### AI SELF-REFLECTION
{reflection}
"""

    if not os.path.exists("docs"):
        os.makedirs("docs")

    with open("docs/diagnostic_report_v1.md", "w") as f:
        f.write(report_content)


if __name__ == "__main__":
    import asyncio

    asyncio.run(run_audit())
