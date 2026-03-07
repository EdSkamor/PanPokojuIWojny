import logging
import os
from typing import Any

import numpy as np
from unstructured.partition.auto import partition

from cmai.memory.vector_db.interface import VectorDBInterface
from cmai.pipelines.training_pipeline import OnlineKMeansClustering
from cmai.utils.event_bus import event_bus

logger = logging.getLogger("IngestionPipeline")


class IngestionPipeline:
    """Automated knowledge ingestion from external sources."""

    def __init__(self, vector_db: VectorDBInterface) -> None:
        self.vector_db = vector_db
        self.clustering = OnlineKMeansClustering(n_clusters=3)

    async def ingest_source(self, source_path: str) -> None:
        """Ingests a source (PDF or Webpage), chunks, and stores in VectorDB."""
        logger.info(f"Ingesting source: {source_path}")

        try:
            # Simulated partitioning (using unstructured library)
            elements = partition(filename=source_path)
            text_chunks = [str(el) for el in elements if len(str(el)) > 50]

            logger.info(f"Partitioned source into {len(text_chunks)} chunks.")

            # Batch processing for storage
            batch_size = 16
            for i in range(0, len(text_chunks), batch_size):
                batch_chunks = text_chunks[i : i + batch_size]
                batch_ids = [
                    f"ingested_{os.path.basename(source_path)}_{i + j}"
                    for j in range(len(batch_chunks))
                ]
                batch_metadatas = [{"source": source_path} for _ in batch_chunks]

                # Vectorized batch storage
                self.vector_db.upsert_batch(batch_ids, batch_chunks, batch_metadatas)
                logger.debug("Processed batch %d", i // batch_size + 1)

            logger.info(f"Ingestion of {len(text_chunks)} chunks completed.")

        except Exception as e:
            logger.exception(f"Ingestion failed: {e}")


async def ingestion_node(state: dict[str, Any]) -> dict[str, Any]:
    """LangGraph node: Ingests research summary or other web knowledge."""
    logger.info("Ingestion Node: Storing knowledge in VectorDB...")
    event_bus.emit("AGENT_STARTED", {"agent": "IngestionAgent"})

    summary = state.get("metadata", {}).get("research_summary")
    if not summary:
        return {}

    # In a real scenario, this would ingest a full file or URL
    # For the prototype, we ingest the research summary
    vector_db = VectorDBInterface()
    IngestionPipeline(vector_db)

    doc_id = f"research_{state.get('current_task', 'general')}_{np.random.randint(1000)}"
    vector_db.upsert_document(doc_id, summary, {"source": "research_agent"})

    logger.info(f"Research knowledge ingested: {doc_id}")
    event_bus.emit("KNOWLEDGE_STORED", {"doc_id": doc_id, "type": "research_summary"})

    return {"metadata": {"ingested_doc_id": doc_id}}
