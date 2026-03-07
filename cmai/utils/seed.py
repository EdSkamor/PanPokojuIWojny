import logging
import random

import numpy as np
import torch

logger = logging.getLogger("SeedUtility")

def set_global_seed(seed: int = 42) -> None:
    """Locks random seeds across Python, NumPy, and Torch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    
    # Ensure deterministic behavior where possible
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    
    logger.info(f"Reproducibility: Global random seed locked to {seed}")
