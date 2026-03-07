import gc
import logging
from typing import Any

try:
    import torch

    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    logging.warning("Torch not found. VRAM management will be restricted.")

from cmai.utils.compute import get_device

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("VRAMManager")


class VRAMManager:
    """Strict VRAM Manager to ensure only one LLM is loaded at a time.
    Provides explicit load/unload handles with garbage collection.
    """

    _instance = None
    _current_model: Any | None = None
    _current_model_name: str | None = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    @property
    def current_model_name(self) -> str | None:
        return self._current_model_name

    def get_current_vram_usage(self) -> dict:
        """Returns the current VRAM usage for telemetry.

        In a real scenario, this would use device-specific memory summaries.
        """
        device = get_device()
        if device.type == "cuda":
            current_device = torch.cuda.current_device()
            allocated = torch.cuda.memory_allocated(current_device) / (1024**3)
            reserved = torch.cuda.memory_reserved(current_device) / (1024**3)
            return {
                "allocated_gb": round(allocated, 2),
                "reserved_gb": round(reserved, 2),
                "device": torch.cuda.get_device_name(current_device),
            }
        if device.type == "mps":
            # MPS doesn't have direct memory allocation queries like CUDA in torch yet
            return {"device": "MPS", "status": "Active (Telemetry Limited)"}

        return {"device": "CPU", "allocated_gb": 0, "reserved_gb": 0}

    def unload_model(self) -> None:
        """Strictly unloads the current model and clears VRAM/RAM.

        Follows 'del' -> 'gc.collect()' -> 'torch.cuda.empty_cache()' protocol.
        """
        if self._current_model is not None:
            name = self._current_model_name
            logger.info("CRITICAL: Commencing strict unload of %s", name)

            # 1. Explicit deletion
            self._current_model = None
            self._current_model_name = None

            # 2. Trigger Python Garbage Collection
            gc.collect()

            # 3. Clear Cache based on device
            device = get_device()
            if device.type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()
            elif device.type == "mps":
                # torch.mps.empty_cache() is available in newer torch versions
                if hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
                    torch.mps.empty_cache()

            # Actual Telemetry
            usage = self.get_current_vram_usage()
            logger.info("TELEMETRY: %s", usage)
            logger.info("VRAM Cache Cleared for %s", name)

            logger.info("Successfully unloaded %s", name)
        else:
            logger.debug("No model currently loaded in VRAM.")

    def load_model(self, model_name: str, loader_fn: Any, *args, **kwargs) -> Any:
        """Unloads any existing model and loads a new one using the provided loader function."""
        if self._current_model_name == model_name:
            logger.info(f"Model {model_name} is already active.")
            return self._current_model

        # Ensure VRAM is cleared before loading the next model
        if self._current_model is not None:
            self.unload_model()

        logger.info(f"Loading {model_name} into VRAM...")
        try:
            self._current_model = loader_fn(*args, **kwargs)
            self._current_model_name = model_name
            logger.info(f"Model {model_name} is now active.")
            return self._current_model
        except Exception as e:
            logger.exception(f"VRAM LOAD FAILURE: {model_name} - {e!s}")
            self.unload_model()  # Emergency cleanup
            raise

    def prefetch_unload(self, next_model_name: str) -> None:
        """Predictively unloads the current model if the next agent requires a different one.
        Reduces 'dead time' between agent handovers.
        """
        if self._current_model_name and self._current_model_name != next_model_name:
            logger.info(
                f"PREDICTIVE: Next task requires {next_model_name}. Unloading {self._current_model_name} early.",
            )
            self.unload_model()


# Singleton instance
vram_manager = VRAMManager()
