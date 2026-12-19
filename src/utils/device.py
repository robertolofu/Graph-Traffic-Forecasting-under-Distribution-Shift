"""Scelta del device: GPU Apple (MPS) o CUDA se disponibili, altrimenti CPU."""

import torch


def get_device(arg="auto"):
    """Con "auto" sceglie da solo; altrimenti usa quello indicato (cpu, mps, cuda)."""
    if arg != "auto":
        return torch.device(arg)  # Device scelto a mano da riga di comando

    device = torch.device("cpu")  # Valore di partenza se non c'è nessuna GPU
    if torch.backends.mps.is_available():
        device = torch.device("mps")  # GPU dei Mac con Apple Silicon
    elif torch.cuda.is_available():
        device = torch.device("cuda")  # GPU NVIDIA

    return device
