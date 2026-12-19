"""Mitigazione A: pinball pesata, con le finestre congestionate che contano di più."""

import torch

from src.data.dataset import FEATURE_NAMES, denormalize
from src.losses import TAUS

# Posizione dei canali in x
SPEED = FEATURE_NAMES.index("speed_scaled")
VALID = FEATURE_NAMES.index("valid_mask")


def is_congested(x, mean, std, threshold_mph):
    """Stessa regola di src/data/stress.py, ricalcolata dal batch: velocità media della rete
    all'ultimo passo di storia sotto la soglia."""
    last = x[:, -1]  # Ultimo passo di storia, [B, N, C]
    speed = denormalize(last[..., SPEED], mean, std)  # Velocità in mph
    valid = last[..., VALID] > 0.5  # Canale maschera: 1 = lettura valida
    n_valid = valid.sum(dim=1)  # Sensori validi per finestra
    total = torch.where(valid, speed, torch.zeros_like(speed)).sum(dim=1)
    network_speed = total / n_valid.clamp(min=1)  # Media sui sensori validi (clamp evita la divisione per zero)
    return (network_speed < threshold_mph) & (n_valid > 0)  # Senza sensori validi la finestra non è congestionata


def weighted_pinball(pred, target, mask, weight, taus=TAUS):
    """Pinball con un peso per finestra: somma(w * mask * L) / somma(w * mask)."""
    tau = torch.tensor(taus, dtype=pred.dtype, device=pred.device)
    error = target.unsqueeze(-1) - pred  # Come in src/losses.py
    loss = torch.maximum(tau * error, (tau - 1) * error)  # Pinball per ogni quantile
    w = weight.to(pred.dtype).view(-1, *([1] * (loss.dim() - 1)))  # Peso per finestra, [B, 1, 1, 1] per il broadcast
    w = (w * mask.unsqueeze(-1)).expand_as(loss)  # I target mancanti hanno peso 0
    return (w * loss).sum() / w.sum()  # Media pesata
