"""Grafo dei sensori: adiacenza fornita (adj_mx.pkl), normalizzazione e varianti per l'ablation."""

import pickle

import numpy as np


# Grafo distribuito dagli autori del dataset (repository di DCRNN): kernel gaussiano sulle
# distanze stradali, con i pesi sotto 0.1 azzerati
DEFAULT_ADJ = "data/raw/sensor_graph/adj_mx.pkl"
GRAPH_VARIANTS = ("directed", "symmetric", "identity")  # Le tre varianti confrontate nell'ablation


# Questa funzione carica la matrice di adiacenza e controlla che i nodi siano nell'ordine giusto
def load_adjacency(adj_path, sensor_ids):
    # Pickle salvato con Python 2, serve latin1
    with open(adj_path, "rb") as f:
        pkl_sensor_ids, _, A = pickle.load(f, encoding="latin1")  # Id dei sensori, mappa id -> indice, adiacenza

    # L'ordine dei nodi deve essere lo stesso delle colonne del .h5, altrimenti il grafo è sbagliato
    # senza dare errori
    if list(pkl_sensor_ids) != list(sensor_ids):
        raise ValueError("sensor order in adj_mx.pkl differs from the .h5 columns")

    A = A.astype(np.float32)
    # I self-loop li decide normalize_adj
    np.fill_diagonal(A, 0.0)
    return A


def normalize_adj(A, mode="sym", self_loops=True):
    """sym: D^-1/2 A D^-1/2, rw: D^-1 A, cioè media pesata sui vicini.

    Con self_loops=False il nodo non entra nella media dei vicini: nel modello ha un termine
    suo. Un nodo senza vicini ha riga nulla invece di dividere per zero.
    """
    n_nodes = A.shape[0]
    A_tilde = A + np.eye(n_nodes) if self_loops else A  # A + I solo se si chiedono i self-loop
    D = np.diag(np.sum(A_tilde, axis=1))  # Matrice dei gradi: somma dei pesi in uscita
    deg = np.diag(D)  # Gradi come vettore
    nonzero = deg > 0  # Nodi con almeno un arco: solo su questi si divide

    if mode == "sym":
        # Normalizzazione simmetrica: vale solo se A è simmetrica
        assert np.allclose(A, A.T), "mode='sym' requires a symmetric A"
        d_inv_sqrt = np.zeros_like(deg)
        d_inv_sqrt[nonzero] = deg[nonzero] ** -0.5
        D_inv_sqrt = np.diag(d_inv_sqrt)
        A_norm = D_inv_sqrt @ A_tilde @ D_inv_sqrt
    elif mode == "rw":
        # Normalizzazione per righe: ogni riga somma a 1, quindi il prodotto per A è una media pesata
        d_inv = np.zeros_like(deg)
        d_inv[nonzero] = 1.0 / deg[nonzero]
        D_inv = np.diag(d_inv)
        A_norm = D_inv @ A_tilde
    else:
        raise ValueError(f"unknown mode: {mode}")

    return A_norm.astype(np.float32)


def make_graph(A, variant, self_loops=True):
    """Tre varianti: grafo orientato (principale), simmetrizzato, nessun vicino (ablation)."""
    if variant == "directed":
        # Grafo orientato così come è fornito, normalizzato per righe
        A_variant, mode = A, "rw"
    elif variant == "symmetric":
        # max(A, A^T): l'arco c'è se esiste in almeno un verso
        A_variant, mode = np.maximum(A, A.T), "sym"
    elif variant == "identity":
        # Identity: nessun arco, ogni sensore vede solo sé stesso
        A_variant, mode = np.zeros_like(A), "sym"
    else:
        raise ValueError(f"unknown graph variant: {variant}")

    return A_variant, normalize_adj(A_variant, mode, self_loops)  # Grafo grezzo e grafo normalizzato


def attention_mask(A_variant):
    """Per la GAT: ogni nodo guarda i vicini e sé stesso.

    Senza la diagonale un nodo senza vicini avrebbe la riga tutta mascherata, e la softmax
    darebbe attenzione uniforme su tutti i 207 nodi.
    """
    return (A_variant > 0) | np.eye(A_variant.shape[0], dtype=bool)  # Archi del grafo più la diagonale
