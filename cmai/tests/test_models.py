from unittest.mock import MagicMock, patch

import pytest

from cmai.models.model_registry import ModelProvider, registry
from cmai.models.vram_manager import vram_manager


@pytest.fixture(autouse=True)
def cleanup_vram():
    """Ensure VRAM is cleared before and after each test."""
    vram_manager.unload_model()
    yield
    vram_manager.unload_model()


def test_vram_manager_singleton() -> None:
    from cmai.models.vram_manager import VRAMManager

    vm2 = VRAMManager()
    assert vram_manager is vm2


@patch("torch.cuda.is_available", return_value=True)
@patch("torch.cuda.empty_cache")
@patch("torch.cuda.ipc_collect")
@patch("gc.collect")
def test_strict_unload_protocol(mock_gc, mock_ipc, mock_empty_cache, mock_cuda_avail) -> None:
    # Load a mock model
    vram_manager.load_model("test-model", lambda: "model-instance")
    assert vram_manager.current_model_name == "test-model"

    # Unload and verify protocol
    vram_manager.unload_model()

    assert vram_manager.current_model_name is None
    mock_gc.assert_called()
    mock_empty_cache.assert_called_once()


def test_sequential_loading_triggers_unload() -> None:
    load_count = 0

    def mock_loader() -> str:
        nonlocal load_count
        load_count += 1
        return f"model-{load_count}"

    vram_manager.load_model("model-1", mock_loader)
    assert vram_manager.current_model_name == "model-1"

    # Loading a new model should trigger unload of model-1
    with patch.object(vram_manager, "unload_model", wraps=vram_manager.unload_model) as spy_unload:
        vram_manager.load_model("model-2", mock_loader)
        spy_unload.assert_called_once()
        assert vram_manager.current_model_name == "model-2"


@pytest.mark.asyncio
async def test_model_registry_routing() -> None:
    mock_provider = MagicMock(spec=ModelProvider)
    mock_provider.generate.return_value = "mock response"

    registry.register_provider("test-provider", mock_provider)

    response = await registry.generate("hello", "test-provider", model="test-m")
    assert response == "mock response"
    mock_provider.generate.assert_called_with("hello", model="test-m")


def test_vram_telemetry_no_cuda() -> None:
    with patch("torch.cuda.is_available", return_value=False):
        usage = vram_manager.get_current_vram_usage()
        assert "error" in usage
        assert usage["allocated_gb"] == 0
