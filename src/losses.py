"""Loss e metriche mascherate: i target mancanti (0.0 nel file) non contano.

Le funzioni lavorano in mph, dopo la denormalizzazione. masked_mae e masked_pinball sono le
due loss di training; le altre servono solo come metriche.
"""

import torch

EPS = 1e-6  # Piccola costante per evitare divisioni per zero e radici di zero

# Quantile basso, mediana e quantile alto: [q10, q90] è un intervallo all'80%
TAUS = (0.1, 0.5, 0.9)


# Media dell'errore calcolata solo sui punti validi della maschera.
# Tutte le loss e le metriche qui sotto passano da questa funzione
def _masked_mean(error, mask):
    # Se non c'è nessun punto valido si restituisce NaN e non 0: uno 0 sembrerebbe il punteggio
    # perfetto proprio quando qualcosa è andato storto
    m = mask.to(error.dtype)  # Da booleano a 0/1
    denom = m.sum()  # Numero di punti validi
    if denom < 1:
        return torch.full((), float("nan"), dtype=error.dtype, device=error.device)
    return (error * m).sum() / denom


# Errore assoluto medio (MAE)
def masked_mae(pred, target, mask):
    return _masked_mean((pred - target).abs(), mask)


# Errore quadratico medio, usato per calcolare l'RMSE
def masked_mse(pred, target, mask):
    return _masked_mean((pred - target) ** 2, mask)


# RMSE
def masked_rmse(pred, target, mask):
    return torch.sqrt(masked_mse(pred, target, mask) + EPS)


# Errore percentuale medio (MAPE)
def masked_mape(pred, target, mask):
    # Si escludono i target vicini a zero, dove la percentuale esplode
    usable = mask & (target.abs() > 1.0)
    return _masked_mean(((pred - target) / target.clamp(min=EPS)).abs(), usable) * 100.0


def masked_pinball(pred, target, mask, taus=TAUS):
    """
    Per ogni tau la loss vale tau * e se il modello sottostima (e > 0) e (1 - tau) * |e| se
    sovrastima: il minimo atteso si ha proprio sul quantile tau.
    """
    tau = torch.tensor(taus, dtype=pred.dtype, device=pred.device)  # [Q]
    error = target.unsqueeze(-1) - pred  # Il target viene ripetuto su ogni quantile, [..., Q]
    loss = torch.maximum(tau * error, (tau - 1) * error)  # Pinball loss per ogni quantile
    return _masked_mean(loss, mask.unsqueeze(-1).expand_as(loss))  # Stessa maschera per tutti i quantili
