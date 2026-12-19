"""Analisi per sensore sul test, a partire dalle previsioni salvate.

Uso:
    python -m src.analysis --per_sensor       # results/per_sensor_test.csv
    python -m src.analysis --graph_examples   # results/graph_help_hurt.csv

"normal" è il test intero (che contiene anche le finestre congestionate), "congestion" solo
le finestre sotto la soglia di configs/stress.yaml.
"""

import argparse
import csv
import pathlib

import numpy as np
import torch

from src.data.dataset import DEFAULT_H5, load_metr_la
from src.data.graph import DEFAULT_ADJ, load_adjacency
from src.losses import TAUS
from src.utils.calibration import evaluate_probabilistic
from src.utils.metrics import evaluate_point

# Chiavi delle metriche -> etichette degli orizzonti in minuti
HORIZON_LABELS = {"h3": "15", "h6": "30", "h12": "60", "overall": "overall"}


# Scrive le righe in un csv, con 4 decimali per i numeri
def _write_csv(rows, path, columns):
    lines = [",".join(columns)]
    for row in rows:
        cells = []
        for col in columns:
            value = row[col]
            cells.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append(",".join(cells))
    pathlib.Path(path).write_text("\n".join(lines) + "\n")
    print(f"written {path} ({len(rows)} rows)")


# Modelli con le previsioni salvate: identity contro gcn isola l'effetto del grafo
SENSOR_MODELS = [("identity", "graph_temporal_identity_pinball_2b"),
                 ("gcn", "graph_temporal_directed_pinball_2b")]

SENSOR_COLUMNS = ["model", "sensor", "sensor_idx", "regime", "horizon",
                  "MAE", "RMSE", "pinball", "coverage", "width", "n_valid"]


def build_per_sensor(args):
    """Metriche per sensore sul test, nel regime normale e in congestione."""
    _, _, _, sensor_ids = load_metr_la(args.dataroot)  # Servono solo gli id dei sensori
    rows = []
    for name, run in SENSOR_MODELS:
        data = np.load(f"results/predictions/{run}_test.npz")  # Previsioni salvate da evaluate.py --save_predictions
        congested = data["congested"]  # Flag di congestione per finestra
        for regime, keep in (("normal", np.ones_like(congested)), ("congestion", congested)):  # Normal = tutte le finestre
            keep = keep.astype(bool)
            pred = torch.from_numpy(data["pred"][keep])
            target = torch.from_numpy(data["target"][keep])
            mask = torch.from_numpy(data["mask"][keep])
            for n, sensor in enumerate(sensor_ids):
                p, t, m = pred[:, n:n + 1], target[:, n:n + 1], mask[:, n:n + 1]  # Solo il sensore n, tenendo la dimensione
                point = evaluate_point(p[..., TAUS.index(0.5)], t, m)  # Metriche puntuali sulla mediana
                prob = evaluate_probabilistic(p, t, m)
                for i, (key, label) in enumerate(HORIZON_LABELS.items()):
                    n_valid = int(m.sum()) if key == "overall" else int(m[..., i].sum())
                    rows.append({"model": name, "sensor": sensor, "sensor_idx": n,
                                 "regime": regime, "horizon": label,
                                 "MAE": point[key]["MAE"], "RMSE": point[key]["RMSE"],
                                 "pinball": prob[key]["pinball"],
                                 "coverage": prob[key]["coverage"],
                                 "width": prob[key]["width"], "n_valid": n_valid})
        print(f"  {name}: {int(congested.sum())} congested windows of {len(congested)}")
    _write_csv(rows, "results/per_sensor_test.csv", SENSOR_COLUMNS)

# Colonne della tabella "dove il grafo aiuta e dove peggiora"
GRAPH_EXAMPLE_COLUMNS = ["sensor", "sensor_idx", "out_degree",
                         "pinball_identity_normal", "pinball_gcn_normal", "delta_normal",
                         "pinball_identity_congestion", "pinball_gcn_congestion",
                         "delta_congestion", "mae_ratio_congestion", "band_normal",
                         "band_congestion"]


def _spearman(a, b):
    """Correlazione di Spearman (ranghi medi in caso di parità), senza scipy."""
    def rank(x):
        order = np.argsort(x, kind="stable")
        r = np.empty(len(x))
        r[order] = np.arange(len(x), dtype=float)
        for v in np.unique(x):
            tie = x == v
            r[tie] = r[tie].mean()  # Valori uguali: media dei loro ranghi
        return r
    return float(np.corrcoef(rank(np.asarray(a)), rank(np.asarray(b)))[0, 1])  # Spearman = Pearson sui ranghi


def build_graph_examples(args):
    """Dove il grafo aiuta e dove peggiora: pinball della gcn contro identity, sensore per sensore.

    I sensori senza archi in uscita ricevono la stessa informazione nei due modelli: la loro
    differenza dà la banda di rumore del training, e conta solo quello che esce dalla banda.
    """
    # Si rilegge il csv per sensore, solo le righe complessive di identity e gcn
    with open("results/per_sensor_test.csv") as f:
        rows = [r for r in csv.DictReader(f)
                if r["horizon"] == "overall" and r["model"] in ("identity", "gcn")]

    # Ordine dei sensori ricostruito dal csv
    sensors = {}
    for r in rows:
        sensors.setdefault(int(r["sensor_idx"]), r["sensor"])
    sensor_ids = [sensors[i] for i in range(len(sensors))]
    A = load_adjacency(DEFAULT_ADJ, sensor_ids)
    out_degree = (A > 0).sum(axis=1)  # Archi in uscita di ogni sensore

    value = {(r["model"], r["regime"], int(r["sensor_idx"]), k): float(r[k])  # Dizionario (modello, regime, sensore, metrica) -> valore
             for r in rows for k in ("pinball", "MAE")}
    idx = np.arange(len(sensor_ids))
    delta, bands = {}, {}
    isolated = out_degree == 0  # Sensori senza archi in uscita: il grafo non cambia nulla per loro
    for regime in ("normal", "congestion"):
        gcn = np.array([value[("gcn", regime, i, "pinball")] for i in idx])
        ident = np.array([value[("identity", regime, i, "pinball")] for i in idx])
        delta[regime] = (gcn / ident - 1) * 100  # Variazione percentuale della pinball: negativa = il grafo aiuta
        bands[regime] = (delta[regime][isolated].min(), delta[regime][isolated].max())  # Banda di rumore dai sensori isolati

    # Sotto la banda il grafo aiuta, sopra peggiora, dentro non si distingue dal rumore
    def side(d, band):
        return "helps" if d < band[0] else "hurts" if d > band[1] else ""

    # Una riga per sensore
    out_rows = []
    for i in idx:
        out_rows.append({
            "sensor": sensor_ids[i], "sensor_idx": int(i), "out_degree": int(out_degree[i]),
            "pinball_identity_normal": value[("identity", "normal", i, "pinball")],
            "pinball_gcn_normal": value[("gcn", "normal", i, "pinball")],
            "delta_normal": float(delta["normal"][i]),
            "pinball_identity_congestion": value[("identity", "congestion", i, "pinball")],
            "pinball_gcn_congestion": value[("gcn", "congestion", i, "pinball")],
            "delta_congestion": float(delta["congestion"][i]),
            "mae_ratio_congestion": value[("gcn", "congestion", i, "MAE")]
                                    / value[("gcn", "normal", i, "MAE")],
            "band_normal": "isolated" if isolated[i] else side(delta["normal"][i], bands["normal"]),
            "band_congestion": "isolated" if isolated[i]
                               else side(delta["congestion"][i], bands["congestion"]),
        })
    _write_csv(out_rows, "results/graph_help_hurt.csv", GRAPH_EXAMPLE_COLUMNS)

    others = ~isolated
    print("\nGraph effect per sensor — test, pinball gcn vs identity (overall)")
    print(f"   isolated sensors (no out-edges): {idx[isolated].tolist()}")
    for regime in ("normal", "congestion"):
        d, band = delta[regime][others], bands[regime]
        print(f"   {regime:<11} band [{band[0]:+.1f}, {band[1]:+.1f}]%  median {np.median(d):+.1f}%  "
              f"helps {int((d < band[0]).sum())}  hurts {int((d > band[1]).sum())}  "
              f"of {int(others.sum())}  spearman(delta, out_degree) "
              f"{_spearman(d, out_degree[others]):+.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default=DEFAULT_H5)
    parser.add_argument("--per_sensor", action="store_true",
                        help="read results/predictions/*.npz and build "
                             "results/per_sensor_test.csv")
    parser.add_argument("--graph_examples", action="store_true",
                        help="read results/per_sensor_test.csv and build "
                             "results/graph_help_hurt.csv (where the graph helps / hurts)")
    args = parser.parse_args()

    if args.per_sensor:
        build_per_sensor(args)
    elif args.graph_examples:
        build_graph_examples(args)
    else:
        parser.error("choose --per_sensor or --graph_examples")
