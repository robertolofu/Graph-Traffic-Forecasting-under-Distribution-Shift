"""Caricamento di METR-LA, split cronologico, normalizzazione e finestre."""

import h5py
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset

# Percorso del dataset e parametri delle finestre (storia 12 passi, orizzonti 15/30/60 min)
DEFAULT_H5 = "data/raw/metr-la.h5"
WINDOW_SIZE = 12  # Passi di storia: 12 x 5 minuti = un'ora
HORIZONS = (3, 6, 12)  # Orizzonti in passi da 5 minuti: 15, 30 e 60 minuti
SLOTS_PER_DAY = 288  # Slot da 5 minuti in una giornata

# Canali di ingresso per ogni sensore e istante
FEATURE_NAMES = ("speed_scaled", "valid_mask", "tod_sin", "tod_cos")
# tod_sin, tod_cos: ora del giorno come seno e coseno di 2*pi*t/24h. Così le
# 23:55 e le 00:00 sono vicine (sul cerchio), e la coppia identifica ogni ora
# in modo univoco: il seno da solo confonderebbe, per esempio, le 6:00 e le 18:00.

# Questa funzione legge il file .h5 e restituisce velocità, maschera dei valori validi,
# istanti temporali e identificativi dei sensori
def load_metr_la(path=DEFAULT_H5):
    # Il file è stato scritto con una versione vecchia di pandas, quindi si legge con h5py
    with h5py.File(path, "r") as f:
        values = f["df/block0_values"][:].astype(np.float32)  # Velocità, [T, N]
        index = pd.to_datetime(f["df/axis1"][:])  # Istanti, uno ogni 5 minuti
        columns = [c.decode() if isinstance(c, bytes) else str(c) for c in f["df/axis0"][:]]  # Id dei sensori

    assert values.shape == (len(index), len(columns)), "inconsistent shape in the .h5 file"
    # Nel file 0.0 vuol dire lettura mancante, non velocità zero
    mask = values != 0.0
    return values, mask, index, columns


# Divisione cronologica in train, validation e test
def chronological_split(n_steps, test_size=0.2, val_size=0.1):
    # 70/10/20 senza mescolare: prima si stacca il test, poi dal resto la validation
    steps = np.arange(n_steps)

    trainval, test = train_test_split(steps, test_size=test_size, shuffle=False)  # shuffle=False tiene l'ordine nel tempo

    # val_size è una frazione del totale, va riscalata sulla parte rimasta
    val_fraction = val_size / (1.0 - test_size)
    train, val = train_test_split(trainval, test_size=val_fraction, shuffle=False)

    # Tre slice di timestep contigui
    return (
        slice(int(train[0]), int(train[-1]) + 1),
        slice(int(val[0]), int(val[-1]) + 1),
        slice(int(test[0]), int(test[-1]) + 1),
    )


# Calcola le statistiche per lo z-score, usando solo il train per non avere leakage
def fit_scaler(values, mask):
    # Media e deviazione solo sui valori validi del train (gli zeri abbasserebbero la media di ~4 mph)
    valid = values[mask]
    if valid.size == 0:
        raise ValueError("no valid values to compute the normalization on")

    mean = float(valid.mean())
    std = float(valid.std())
    if std < 1e-6:  # Una deviazione quasi nulla indica dati sbagliati
        raise ValueError("standard deviation ~0: suspicious data")

    return mean, std


# Z-score: da mph a valori con media 0 e deviazione 1
def normalize(x, mean, std):
    return (x - mean) / std


# Operazione inversa: da valori normalizzati di nuovo a mph
def denormalize(x, mean, std):
    return x * std + mean


# Converte ogni istante nel suo slot di 5 minuti nella giornata (da 0 a 287)
def time_slot(index):
    return (index.hour.values * 60 + index.minute.values) // 5


def build_features(scaled, mask, index):
    """Da [T, N] a [T, N, 4]: velocità normalizzata, maschera, ora del giorno (sin, cos)."""
    T, N = scaled.shape
    # I buchi vanno a 0, che dopo lo z-score è la media; la maschera dice al modello che sono buchi
    speed = np.where(mask, scaled, 0.0).astype(np.float32)

    # Ora del giorno come angolo, da 0 a 2*pi
    slot = time_slot(index)
    angle = 2 * np.pi * slot.astype(np.float32) / SLOTS_PER_DAY

    # L'ora è la stessa per tutti i sensori: si ripete su ogni colonna, da [T] a [T, N]
    def broadcast(x):
        return np.repeat(x[:, None], N, axis=1).astype(np.float32)

    # I quattro canali impilati sull'ultima dimensione
    return np.stack(
        [
            speed,
            mask.astype(np.float32),
            broadcast(np.sin(angle)),
            broadcast(np.cos(angle)),
        ],
        axis=-1,
    )


def create_sequences(mask, bounds, window_size=WINDOW_SIZE, horizons=HORIZONS,
                     min_history_coverage=0.5):
    """Indici di partenza delle finestre che stanno tutte dentro `bounds`.

    Si scartano le finestre con meno di `min_history_coverage` di storia valida
    (blackout della rete) e quelle senza nessun target valido.
    """
    h_max = max(horizons)  # Orizzonte più lontano: serve a non uscire dallo split
    lo, hi = bounds.start, bounds.stop
    # Si lavora sugli indici dei timestep, così nessuna finestra scavalca il confine fra split
    starts = np.arange(lo, hi - window_size - h_max + 1)
    if starts.size == 0:
        return starts, {"short_history": 0, "empty_targets": 0}

    # Frazione di letture valide nella storia di ogni finestra
    coverage = np.asarray([mask[t : t + window_size].mean() for t in starts], dtype=np.float32)
    keep_history = coverage >= min_history_coverage

    # Per ogni orizzonte: c'è almeno un sensore valido?
    target_rows = np.stack(
        [mask[starts + window_size + h - 1].any(axis=1) for h in horizons], axis=1
    )
    keep_target = target_rows.any(axis=1)  # Basta un orizzonte con almeno un target valido

    keep = keep_history & keep_target
    # Finestre scartate per ciascun motivo
    discarded = {
        "short_history": int((~keep_history).sum()),
        "empty_targets": int((keep_history & ~keep_target).sum()),
    }
    return starts[keep], discarded


# Dataset che restituisce (x, y, y_mask)
class METRLADataset(Dataset):

    def __init__(self, features, raw_values, mask, starts,
                 window_size=WINDOW_SIZE, horizons=HORIZONS):
        super().__init__()
        self.features = features  # Feature normalizzate, [T, N, 4]
        self.raw = raw_values  # Velocità in mph, usate come target
        self.mask = mask  # True dove la lettura è valida
        self.starts = starts  # Indice di partenza di ogni finestra
        self.window_size = window_size
        self.horizons = tuple(horizons)

    def __len__(self):
        return len(self.starts)  # Una finestra per ogni indice di partenza

    def __getitem__(self, i):
        t = int(self.starts[i])

        # x: [window_size, N, 4]
        x = self.features[t : t + self.window_size]

        # y in mph (non normalizzati) e relativa maschera: [N, n_orizzonti]
        rows = [t + self.window_size + h - 1 for h in self.horizons]
        y = np.stack([self.raw[r] for r in rows], axis=-1)
        y_mask = np.stack([self.mask[r] for r in rows], axis=-1)

        return torch.from_numpy(x), torch.from_numpy(y), torch.from_numpy(y_mask)


# DataLoader di train e validation: si mescola solo il train, la validation resta in ordine
def make_loaders(train_dataset, val_dataset, batch_size=64, num_workers=0):
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True,
                              num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False,
                            num_workers=num_workers)
    return train_loader, val_loader


def build_all(path=DEFAULT_H5, window_size=WINDOW_SIZE, horizons=HORIZONS,
              min_history_coverage=0.5):
    """Prepara i tre dataset e le statistiche di normalizzazione (calcolate solo sul train)."""
    values, mask, index, sensor_ids = load_metr_la(path)
    n_steps, n_nodes = values.shape  # Numero di istanti e di sensori (207)

    train_idx, val_idx, test_idx = chronological_split(n_steps)
    bounds_per_split = {"train": train_idx, "val": val_idx, "test": test_idx}

    mean, std = fit_scaler(values[train_idx], mask[train_idx])  # Statistiche solo dal train
    features = build_features(normalize(values, mean, std), mask, index)  # Feature per tutta la serie

    datasets = {}
    # Informazioni sui dati, salvate insieme ai risultati
    info = {
        "n_nodes": n_nodes,
        "n_steps": n_steps,
        "sensor_ids": sensor_ids,
        "mean": mean,
        "std": std,
        "splits": {},
    }

    for name, bounds in bounds_per_split.items():
        starts, discarded = create_sequences(
            mask, bounds, window_size, horizons, min_history_coverage
        )
        datasets[name] = METRLADataset(features, values, mask, starts, window_size, horizons)
        # Riassunto dello split: periodo, numero di finestre, finestre scartate e quota di target validi
        info["splits"][name] = {
            "start": str(index[bounds.start]),
            "end": str(index[bounds.stop - 1]),
            "timesteps": bounds.stop - bounds.start,
            "windows": int(len(starts)),
            "discarded": discarded,
            "valid_targets": {
                f"h{h}": float(mask[starts + window_size + h - 1].mean()) for h in horizons
            },
        }

    return datasets["train"], datasets["val"], datasets["test"], mean, std, info
