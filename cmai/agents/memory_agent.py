import logging
from typing import Any

import numpy as np
from pydantic import BaseModel, Field

from cmai.memory.episodic_memory import EpisodicMemory
from cmai.memory.semantic_memory import SemanticMemory
from cmai.memory.vector_db.interface import VectorDBInterface
from cmai.pipelines.training_pipeline import OnlineKMeansClustering

logger = logging.getLogger("MemoryAgent")


class MemoryRequest(BaseModel):
    """Schema for memory agent interactions."""

    action: str = Field(..., description="'store' or 'retrieve'")
    layer: str = Field(..., description="'episodic', 'semantic', or 'long_term'")
    payload: dict[str, Any]


class MemoryAgent:
    """Central facade for the CMAI memory system.
    Decision logic for which memory layer to target.
    Includes online clustering for semantic organization.
    """

    def __init__(self, db_url: str | None = None) -> None:
        self.episodic = EpisodicMemory(db_url) if db_url else EpisodicMemory()
        self.semantic = SemanticMemory()
        self.long_term = VectorDBInterface()
        self.clustering = OnlineKMeansClustering(n_clusters=10)

    async def handle_request(self, request: MemoryRequest) -> Any:
        """Routes the request to the appropriate storage or retrieval logic."""
        logger.info(f"MemoryAgent handling {request.action} for {request.layer}")

        if request.layer == "episodic":
            if request.action == "store":
                self.episodic.store_message(
                    role=request.payload["role"],
                    content=request.payload["content"],
                    message_id=request.payload.get("message_id"),
                    session_id=request.payload.get("session_id", "default"),
                    metadata=request.payload.get("metadata"),
                )
                return True
            return self.episodic.get_history(
                session_id=request.payload.get("session_id", "default"),
                limit=request.payload.get("limit", 50),
            )

        if request.layer == "semantic":
            if request.action == "store":
                self.semantic.add_relation(
                    entity1=request.payload["entity1"],
                    relation=request.payload["relation"],
                    entity2=request.payload["entity2"],
                )
                return True
            return self.semantic.get_subgraph(entity=request.payload["entity"])

        if request.layer == "long_term":
            if request.action == "store":
                # Step 8: Integrate k-Means clustering
                text = request.payload["text"]
                # In a real scenario, we'd get embeddings from an EmbeddingProvider
                # For now, we simulate with a dummy vector
                dummy_embedding = np.random.rand(1, 1536)
                self.clustering.partial_fit(dummy_embedding)
                cluster_id = self.clustering.predict(dummy_embedding)[0]

                metadata = request.payload.get("metadata", {})
                metadata["cluster_id"] = int(cluster_id)

                self.long_term.upsert_document(
                    doc_id=request.payload["doc_id"],
                    text=text,
                    metadata=metadata,
                )
                return True
            return self.long_term.query_similarity(query_text=request.payload["query"])

        msg = f"Unknown memory layer: {request.layer}"
        raise ValueError(msg)
