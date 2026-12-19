"""Seed fissato per random, numpy e torch, per poter ripetere le run."""

import os
import random

import numpy as np
import torch


def set_seed(seed=42, deterministic=True):
    """Fissa i seed di random, numpy e torch, più le impostazioni deterministiche di cuDNN.

    Su MPS alcune operazioni non hanno una versione deterministica: torch avvisa ma non si ferma.
    """
    # Seed di tutte le sorgenti di casualità
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic

    if deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)  # Avvisa, senza fermarsi, se un'operazione non è deterministica
