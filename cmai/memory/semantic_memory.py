import logging
from typing import Any

from neo4j import GraphDatabase

logger = logging.getLogger("SemanticMemory")


class SemanticMemory:
    """Interface for knowledge graph storage using Neo4j.
    Supports Cypher queries for adding nodes and relationships.
    """

    def __init__(
        self,
        uri: str = "bolt://localhost:7687",
        user: str = "neo4j",
        password: str = "password",
    ) -> None:
        self.uri = uri
        self.user = user
        self.password = password
        self._driver = None
        try:
            self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
            self._driver.verify_connectivity()
            logger.info("Connected to Neo4j Semantic Memory.")
        except Exception as e:
            logger.exception(f"Neo4j Connection Failed: {e}")
            raise

    def close(self) -> None:
        if hasattr(self, "_driver") and self._driver:
            self._driver.close()

    def add_knowledge_node(
        self,
        concept: str,
        context: str | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Creates a specialized Knowledge Node in the Neo4j graph.
        In a real scenario, this would use the 4 core algorithms (SGD, RL, etc.)
        to determine the strength and type of relationship.
        """
        logger.info(f"Adding Knowledge Node: {concept}")
        if not self._driver:
            logger.warning("Neo4j driver not initialized. Skipping node creation.")
            return

        assert self._driver is not None, "Driver must be initialized"
        try:
            with self._driver.session() as session:
                session.execute_write(self._create_knowledge_node, concept, context, metadata)
        except Exception as e:
            logger.exception(f"Error adding knowledge node to Neo4j: {e}")

    @staticmethod
    def _create_knowledge_node(
        tx,
        concept: str,
        context: str | None,
        metadata: dict[str, Any] | None,
    ) -> None:
        query = (
            "MERGE (k:Knowledge {name: $name}) "
            "SET k.context = $context, k.last_updated = timestamp() "
            "RETURN k"
        )
        tx.run(query, name=concept, context=context)

    def link_concepts(self, entity1: str, entity2: str, weight: float = 1.0) -> None:
        """Links two concepts with a weighted relationship.
        The weight can be influenced by the SGD/RL feedback loops.
        """
        if not self._driver:
            logger.warning("Neo4j driver not initialized. Skipping linking.")
            return

        assert self._driver is not None, "Driver must be initialized"
        try:
            with self._driver.session() as session:
                session.execute_write(self._link_concepts_tx, entity1, entity2, weight)
        except Exception as e:
            logger.exception(f"Error linking concepts in Neo4j: {e}")

    @staticmethod
    def _link_concepts_tx(tx, e1: str, e2: str, weight: float) -> None:
        query = (
            "MATCH (a {name: $e1}), (b {name: $e2}) "
            "MERGE (a)-[r:RELATED_TO]->(b) "
            "SET r.weight = $weight "
            "RETURN r"
        )
        tx.run(query, e1=e1, e2=e2, weight=weight)

    def prune_low_relevance_nodes(self, threshold_timestamp: int) -> None:
        """Archives or deletes nodes that haven't been updated recently.
        Part of the Semantic Decay optimization.
        """
        logger.info(f"PRUNING: Identifying nodes older than {threshold_timestamp}")
        if not self._driver:
            logger.warning("Neo4j driver not initialized. Skipping pruning.")
            return

        assert self._driver is not None, "Driver must be initialized"
        query = "MATCH (k:Knowledge) WHERE k.last_updated < $threshold DETACH DELETE k"
        try:
            with self._driver.session() as session:
                session.run(query, threshold=threshold_timestamp)
            logger.info("Semantic Decay: Pruning complete.")
        except Exception as e:
            logger.exception(f"Pruning failed: {e}")
