from unittest.mock import MagicMock, patch

import pytest

from cmai.agents.memory_agent import MemoryAgent, MemoryRequest

# Tests use in-memory SQLite
DB_URL = "sqlite:///:memory:"


@pytest.fixture
def memory_agent():
    with patch("cmai.memory.vector_db.interface.chromadb.PersistentClient"):
        return MemoryAgent(db_url=DB_URL)


@pytest.mark.asyncio
async def test_episodic_memory_flow(memory_agent) -> None:
    # Store a message
    store_req = MemoryRequest(
        action="store",
        layer="episodic",
        payload={"role": "user", "content": "Hello, CMAI!", "session_id": "test_session"},
    )
    await memory_agent.handle_request(store_req)

    # Retrieve history
    retrieve_req = MemoryRequest(
        action="retrieve",
        layer="episodic",
        payload={"session_id": "test_session"},
    )
    history = await memory_agent.handle_request(retrieve_req)

    assert len(history) == 1
    assert history[0].content == "Hello, CMAI!"
    assert history[0].role == "user"


@pytest.mark.asyncio
async def test_semantic_memory_mock_flow(memory_agent) -> None:
    # Test MOCK mode handling
    store_req = MemoryRequest(
        action="store",
        layer="semantic",
        payload={"entity1": "AI", "relation": "IS_A", "entity2": "Technology"},
    )
    result = await memory_agent.handle_request(store_req)
    assert result is True


@pytest.mark.asyncio
async def test_long_term_memory_mock_flow(memory_agent) -> None:
    # Mock ChromaDB Upsert
    memory_agent.long_term.collection = MagicMock()

    store_req = MemoryRequest(
        action="store",
        layer="long_term",
        payload={
            "doc_id": "doc1",
            "text": "Deep learning is powerful.",
            "metadata": {"source": "test"},
        },
    )
    await memory_agent.handle_request(store_req)

    memory_agent.long_term.collection.upsert.assert_called_once()
