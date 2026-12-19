"""Mitigazione B: ricalibrazione dei quantili nel regime congestionato.

Per ogni orizzonte e quantile si stima sulla validation congestionata uno spostamento
costante, poi lo si applica alle previsioni del test congestionato.
"""

import torch

from src.losses import TAUS


def fit_offsets(pred, target, mask, taus=TAUS):
    """Offset [orizzonti, quantili]: quantile tau dei residui (y - q_tau).

    Aggiungendo l'offset, la frazione di target sotto il quantile torna a tau sui dati
    su cui è stimato. Gli intervalli si spostano, non si allargano a piacere.
    """
    n_horizons, n_quantiles = pred.shape[-2], pred.shape[-1]
    offsets = torch.zeros(n_horizons, n_quantiles)  # Un offset per ogni coppia (orizzonte, quantile)
    for h in range(n_horizons):
        valid = mask[..., h]  # Solo i target validi dell'orizzonte h
        for k, tau in enumerate(taus):
            residual = (target[..., h] - pred[..., h, k])[valid]  # Residui del quantile k
            offsets[h, k] = torch.quantile(residual.float().cpu(), tau)  # Spostamento che riporta la frequenza a tau
    return offsets


# Applica gli offset stimati sulla validation alle previsioni del test
def apply_offsets(pred, offsets):
    return pred + offsets.to(device=pred.device, dtype=pred.dtype)  # Offset [orizzonti, quantili] in broadcast sul batch
