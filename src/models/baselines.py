"""Le due baseline senza apprendimento: persistence e historical average.

Restituiscono (pred, y, mask) con forma [B, N, orizzonti], in mph.
"""

import numpy as np

from src.data.dataset import SLOTS_PER_DAY, time_slot


# Funzione di supporto usata da entrambe le baseline per recuperare target e maschera
# delle finestre, così da valutarle esattamente sugli stessi punti del modello
def _targets(dataset):
    # Righe dei target: ultimo passo della storia + orizzonte
    rows = np.stack(
        [dataset.starts + dataset.window_size + h - 1 for h in dataset.horizons], axis=-1
    )  # [B, orizzonti]
    y = dataset.raw[rows].transpose(0, 2, 1)  # Velocità vere in mph, [B, N, orizzonti]
    mask = dataset.mask[rows].transpose(0, 2, 1)  # True dove la lettura è valida
    return y.astype(np.float32), mask


def persistence(dataset):
    """Ripete l'ultima lettura valida di ogni sensore per tutti gli orizzonti."""
    B, N, H = len(dataset.starts), dataset.raw.shape[1], len(dataset.horizons)
    last = np.empty((B, N), dtype=np.float32)  # Ultima lettura valida per finestra e sensore

    for i, t in enumerate(dataset.starts):
        win = dataset.raw[t : t + dataset.window_size]  # Storia della finestra, [T, N]
        wmask = dataset.mask[t : t + dataset.window_size]  # Maschera della storia, [T, N]
        # Indice dell'ultimo passo valido nella finestra (-1 se il sensore è muto per tutta la storia)
        idx = np.where(wmask.any(0), dataset.window_size - 1 - wmask[::-1].argmax(0), -1)
        col = np.arange(N)
        last[i] = np.where(idx >= 0, win[idx, col], np.nan)  # NaN segnala il sensore muto

    # Sensore muto per tutta la finestra: si usa la media degli altri sensori in quell'istante
    fallback = np.nanmean(last, axis=1, keepdims=True)
    last = np.where(np.isnan(last), fallback, last)

    pred = np.repeat(last[:, :, None], H, axis=2)  # Stessa previsione per ogni orizzonte
    y, mask = _targets(dataset)
    return pred.astype(np.float32), y, mask


def historical_average_table(values, mask, index, train_idx):
    """Media per (giorno della settimana, slot di 5 minuti, sensore), calcolata solo sul train."""
    N = values.shape[1]
    table = np.full((7, SLOTS_PER_DAY, N), np.nan, dtype=np.float32)  # 7 giorni x 288 slot x sensori

    # Solo le righe del train, per non portare informazione da val e test
    train_index = index[train_idx]
    train_values = values[train_idx]
    train_mask = mask[train_idx]
    dow = train_index.dayofweek.values  # Giorno della settimana (0 = lunedì)
    slot = time_slot(train_index)  # Slot di 5 minuti nella giornata

    # Somma delle letture valide e loro numero, per ogni cella della tabella
    total = np.zeros((7, SLOTS_PER_DAY, N), dtype=np.float64)
    count = np.zeros((7, SLOTS_PER_DAY, N), dtype=np.int64)
    np.add.at(total, (dow, slot), np.where(train_mask, train_values, 0.0))  # Le letture mancanti valgono 0
    np.add.at(count, (dow, slot), train_mask.astype(np.int64))

    nonzero = count > 0
    table[nonzero] = (total[nonzero] / count[nonzero]).astype(np.float32)  # Media sulle sole celle con dati
    # Le celle senza dati prendono la media globale del train
    global_mean = float(train_values[train_mask].mean())
    return np.where(np.isnan(table), global_mean, table)


def historical_average(dataset, index, table):
    """Previsione = valore della tabella per il giorno e l'orario del target."""
    rows = np.stack([dataset.starts + dataset.window_size + h - 1 for h in dataset.horizons], axis=-1)
    stamps = index[rows.ravel()]  # Istanti dei target
    dow = stamps.dayofweek.values
    slot = time_slot(stamps)
    pred = table[dow, slot].reshape(rows.shape[0], rows.shape[1], -1)  # [B, orizzonti, N]
    pred = pred.transpose(0, 2, 1).astype(np.float32)  # [B, N, orizzonti]
    y, mask = _targets(dataset)
    return pred, y, mask
