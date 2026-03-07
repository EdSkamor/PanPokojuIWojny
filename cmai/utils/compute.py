import logging

import torch

logger = logging.getLogger("ComputeUtils")


def get_device() -> torch.device:
    """Dynamically detects and returns the best available compute device.
    Supports NVIDIA (CUDA), Apple Silicon (MPS), and falls back to CPU.
    """
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.debug("Hardware Detection: NVIDIA GPU (CUDA) detected.")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.debug("Hardware Detection: Apple Silicon (MPS) detected.")
    else:
        device = torch.device("cpu")
        logger.debug("Hardware Detection: No GPU found. Falling back to CPU.")

    return device


def set_seed(seed: int = 42) -> None:
    """Sets global random seeds for reproducibility across Python, NumPy, and Torch."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    logger.info(f"Global random seed set to: {seed}")
