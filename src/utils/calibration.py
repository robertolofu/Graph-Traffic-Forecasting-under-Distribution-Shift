"""Metriche di calibrazione per la testa a quantili: coverage, ampiezza, frequenze dei quantili."""

import torch

from src.data.dataset import HORIZONS
from src.losses import TAUS, _masked_mean, masked_pinball
from src.utils.metrics import HORIZON_MINUTES


def coverage(lower, upper, target, mask):
    """Frazione dei target validi che cadono dentro [lower, upper]."""
    inside = (target >= lower) & (target <= upper)  # True se il target è dentro l'intervallo
    return _masked_mean(inside.to(lower.dtype), mask)  # Media di 0/1 = frazione dentro


def mean_interval_width(lower, upper, mask):
    """Ampiezza media dell'intervallo, in mph."""
    return _masked_mean(upper - lower, mask)


def quantile_frequency(pred, target, mask):
    """Per ogni quantile, frazione di target sotto la previsione (idealmente uguale a tau)."""
    below = (target.unsqueeze(-1) <= pred).to(pred.dtype)  # 1 se il target sta sotto il quantile, [..., Q]
    return torch.stack([_masked_mean(below[..., k], mask) for k in range(pred.shape[-1])])  # Una frequenza per quantile


# Raccoglie in un dizionario tutte le metriche probabilistiche
def _summary(pred, target, mask, taus):
    # Intervallo fra il quantile più basso e il più alto (q10-q90, nominale 0.8)
    lower, upper = pred[..., 0], pred[..., -1]
    freq = quantile_frequency(pred, target, mask)
    return {
        "pinball": float(masked_pinball(pred, target, mask, taus)),
        "coverage": float(coverage(lower, upper, target, mask)),
        "nominal": round(taus[-1] - taus[0], 6),  # Coverage attesa: 0.9 - 0.1 = 0.8
        "width": float(mean_interval_width(lower, upper, mask)),
        "quantile_frequency": {str(t): float(f) for t, f in zip(taus, freq)},
    }


def evaluate_probabilistic(pred, target, mask, horizons=HORIZONS, taus=TAUS) -> dict:
    """Metriche per orizzonte e complessive. pred: [..., orizzonti, quantili]."""
    assert pred.shape[:-1] == target.shape == mask.shape, "incompatible shapes"
    assert pred.shape[-1] == len(taus), "one output per quantile"
    out = {}
    # Metriche separate per ogni orizzonte
    for i, h in enumerate(horizons):
        out[f"h{h}"] = {
            "minutes": HORIZON_MINUTES.get(h, h * 5),
            **_summary(pred[..., i, :], target[..., i], mask[..., i], taus),
            "n_valid": int(mask[..., i].sum()),  # Numero di target validi usati
        }
    out["overall"] = _summary(pred, target, mask, taus)  # Metriche su tutti gli orizzonti insieme
    return out
