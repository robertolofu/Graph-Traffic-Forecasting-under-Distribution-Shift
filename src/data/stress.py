"""Stress test: sottoinsieme di finestre ad alta congestione.

Regola e soglia sono in configs/stress.yaml, fissate prima di valutare qualsiasi modello.
"""

import numpy as np
import yaml

from src.data.dataset import METRLADataset

DEFAULT_STRESS = "configs/stress.yaml"


# Legge la configurazione dello stress test (regola e soglia in mph)
def load_stress_config(path=DEFAULT_STRESS):
    with open(path) as f:
        return yaml.safe_load(f)


def network_mean_speed(values, mask):
    """Velocità media della rete a ogni istante, solo sui sensori validi (NaN se tutti muti)."""
    n_valid = mask.sum(axis=1)  # Sensori validi a ogni istante
    total = np.where(mask, values, 0.0).sum(axis=1)  # Somma delle sole letture valide
    speed = np.full(len(values), np.nan)
    np.divide(total, n_valid, out=speed, where=n_valid > 0)  # Dove nessun sensore è valido resta NaN
    return speed


def congestion_subset(dataset, threshold_mph):
    """Tiene le finestre in cui, all'ultimo passo di storia, la rete è sotto la soglia.

    La regola usa solo la storia, quindi non guarda il futuro da prevedere.
    """
    speed = network_mean_speed(dataset.raw, dataset.mask)
    last = dataset.starts + dataset.window_size - 1  # Ultimo passo di storia di ogni finestra
    keep = speed[last] < threshold_mph  # Finestre congestionate
    # Nuovo dataset con le stesse feature e le sole finestre congestionate
    return METRLADataset(dataset.features, dataset.raw, dataset.mask, dataset.starts[keep],
                         dataset.window_size, dataset.horizons)
