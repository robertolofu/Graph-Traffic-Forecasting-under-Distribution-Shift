"""Valutazione su validation o test: baseline, modelli addestrati, stress test e ricalibrazione.

Esempi:
    python -m src.evaluate --split test                                  # baseline
    python -m src.evaluate --name graph_temporal_directed_pinball_2b --split test
    python -m src.evaluate --name graph_temporal_directed_pinball_2b --split test \
        --stress congestion --recalibrate

Il test set viene letto solo qui, mai durante il training o le scelte sulla validation.
"""

import argparse
import json
import pathlib

import numpy as np
import torch
from torch.utils.data import DataLoader

from src.data.dataset import (DEFAULT_H5, FEATURE_NAMES, WINDOW_SIZE, build_all, chronological_split,
                              denormalize, load_metr_la)
from src.data.graph import DEFAULT_ADJ
from src.data.stress import congestion_subset, load_stress_config, network_mean_speed
from src.models.baselines import historical_average, historical_average_table, persistence
from src.train import build_model
from src.losses import TAUS
from src.utils.device import get_device
from src.utils.calibration import evaluate_probabilistic
from src.utils.recalibration import apply_offsets, fit_offsets
from src.utils.metrics import evaluate_point


def evaluate_baselines(args):
    """Persistence e historical average sullo split scelto (eventualmente congestionato)."""
    train_dataset, val_dataset, test_dataset, mean, std, _ = build_all(args.dataroot)  # Dataset e statistiche di normalizzazione
    values, mask, index, _ = load_metr_la(args.dataroot)  # Serie completa, serve alla tabella dell'historical average
    train_idx, _, _ = chronological_split(len(index))  # Righe del train
    dataset = {"train": train_dataset, "val": val_dataset, "test": test_dataset}[args.split]  # Split da valutare

    # Con lo stress test si tengono solo le finestre congestionate
    if args.stress == "congestion":
        threshold = load_stress_config()["congestion"]["threshold_mph"]  # Soglia fissata in configs/stress.yaml
        dataset = congestion_subset(dataset, threshold)
        print(f"stress: congestion, {len(dataset)} windows below {threshold} mph")

    # Informazioni sullo split, salvate insieme alle metriche
    results = {
        "split": args.split,
        "stress": args.stress,
        "mean": mean,
        "std": std,
        "windows": len(dataset.starts),
    }

    pred, y, y_mask = persistence(dataset)  # Ripete l'ultima lettura valida
    results["persistence"] = evaluate_point(
        *(torch.from_numpy(a) for a in (pred, y, y_mask))  # Le metriche lavorano su tensori torch
    )

    # La tabella dell'historical average si costruisce solo sul train
    table = historical_average_table(values, mask, index, train_idx)
    pred, y, y_mask = historical_average(dataset, index, table)  # Media per giorno della settimana e orario
    results["historical_average"] = evaluate_point(
        *(torch.from_numpy(a) for a in (pred, y, y_mask))
    )

    # Risultati in json; con lo stress test il nome del file ha un suffisso
    out = pathlib.Path(args.out)
    if args.stress != "none":
        out = out.with_name(f"{out.stem}_{args.stress}{out.suffix}")
    pathlib.Path("results").mkdir(exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwritten {out}")


def predict(model, adj, dataset, batch_size, mean, std, device):
    """Previsioni denormalizzate (mph) su tutto il dataset, nello stesso ordine delle finestre."""
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)  # Senza mescolare, per tenere l'ordine delle finestre
    preds, targets, masks = [], [], []
    with torch.no_grad():  # In valutazione non servono i gradienti
        for x, y, y_mask in loader:
            x = x.to(device)
            out = model(x) if adj is None else model(x, adj)
            preds.append(denormalize(out, mean, std).cpu())  # Da valori normalizzati a mph
            targets.append(y)
            masks.append(y_mask)
    return torch.cat(preds), torch.cat(targets), torch.cat(masks)  # Batch uniti


def save_predictions(args, dataset, pred, target, mask):
    """Salva previsioni, target, maschera e flag di congestione di ogni finestra."""
    _, _, index, _ = load_metr_la(args.dataroot)
    last = dataset.starts + dataset.window_size - 1  # Ultimo passo di storia di ogni finestra
    threshold = load_stress_config()["congestion"]["threshold_mph"]
    speed = network_mean_speed(dataset.raw, dataset.mask)  # Velocità media di rete, per marcare le finestre congestionate

    out = pathlib.Path("results/predictions") / f"{args.name}_{args.split}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pred=pred.numpy(),
        target=target.numpy(),
        mask=mask.numpy(),
        starts=dataset.starts,
        time=np.asarray(index[last], dtype="datetime64[ns]"),  # Istante di ogni finestra
        congested=speed[last] < threshold,  # True per le finestre congestionate
        horizons=np.array(dataset.horizons),
        taus=np.array(TAUS),
    )
    print(f"written {out}")


def evaluate_model(args):
    """Ricarica il checkpoint migliore di una run e calcola le metriche per orizzonte."""
    run = json.loads((pathlib.Path("results") / f"{args.name}.json").read_text())  # Riassunto della run salvato da train.py
    run_args = run["args"]
    device = get_device(args.device)

    # La configurazione si rilegge dal json della run, così il modello è identico a quello addestrato
    train_dataset, val_dataset, test_dataset, mean, std, info = build_all(
        args.dataroot, run_args.get("window_size", WINDOW_SIZE))
    dataset = {"train": train_dataset, "val": val_dataset, "test": test_dataset}[args.split]  # Split da valutare

    # Con lo stress test si tengono solo le finestre congestionate
    if args.stress == "congestion":
        threshold = load_stress_config()["congestion"]["threshold_mph"]
        dataset = congestion_subset(dataset, threshold)
        print(f"stress: congestion, {len(dataset)} windows below {threshold} mph")

    # Le run con la loss MAE hanno un'uscita sola, quelle con la pinball tre quantili
    n_quantiles = len(TAUS) if run_args.get("loss", "mae") == "pinball" else 1
    # Stesso modello della run, ricostruito con gli argomenti salvati
    model, adj = build_model(run_args.get("model", "gru"), len(FEATURE_NAMES),
                             run_args["hidden_dim"], run_args.get("dropout", 0.0),
                             run_args.get("graph", "directed"),
                             run_args.get("adj_path", DEFAULT_ADJ),
                             info["sensor_ids"], device, n_quantiles,
                             run_args.get("num_layers", 2))
    model.load_state_dict(torch.load(run["checkpoint"], map_location=device, weights_only=True))  # Pesi del checkpoint migliore sulla validation
    model.eval()  # Modalità valutazione

    pred, target, mask = predict(model, adj, dataset, run_args["batch_size"],  # Previsioni in mph sullo split scelto
                                 mean, std, device)
    if args.save_predictions:
        assert args.stress == "none" and not args.recalibrate, \
            "--save_predictions saves the whole split: congestion is stored as a flag"
        save_predictions(args, dataset, pred, target, mask)

    offsets = None
    # Mitigazione B: offset per orizzonte e quantile stimati sulle finestre congestionate della val
    if args.recalibrate:
        assert args.stress == "congestion", "--recalibrate needs --stress congestion"
        assert n_quantiles > 1, "--recalibrate needs a quantile run"
        val_pred, val_target, val_mask = predict(model, adj,
                                                 congestion_subset(val_dataset, threshold),
                                                 run_args["batch_size"], mean, std, device)
        offsets = fit_offsets(val_pred, val_target, val_mask)  # Offset stimati solo sulla validation
        pred = apply_offsets(pred, offsets)  # Applicati alle previsioni dello split valutato
        print(f"recalibrated on {len(val_pred)} congested val windows, "
              f"offsets [horizon, quantile] in mph:\n{offsets}")

    quantile_crossing = None
    probabilistic = None
    if n_quantiles > 1:
        # Quote di punti in cui i quantili escono in ordine sbagliato (non vengono riordinati)
        crossed = (pred[..., 1:] < pred[..., :-1]).any(dim=-1) & mask
        quantile_crossing = float(crossed.sum() / mask.sum())
        print(f"quantile crossing: {quantile_crossing:.4%} of valid points")
        probabilistic = evaluate_probabilistic(pred, target, mask)  # Pinball, coverage, ampiezza e frequenze dei quantili
        # Le metriche puntuali (MAE, RMSE, MAPE) si calcolano sulla mediana
        pred = pred[..., TAUS.index(0.5)]

    metrics = evaluate_point(pred, target, mask)  # MAE, RMSE e MAPE per orizzonte

    # Tutto in un json per run, split e stress test
    results = {
        "name": args.name,
        "split": args.split,
        "stress": args.stress,
        "windows": len(dataset.starts),
        "checkpoint": run["checkpoint"],
        "metrics": metrics,
        "quantile_crossing": quantile_crossing,
        "probabilistic": probabilistic,
        "offsets": offsets.tolist() if offsets is not None else None,
    }
    suffix = "" if args.stress == "none" else f"_{args.stress}"
    if args.recalibrate:
        suffix += "_recal"
    out = pathlib.Path("results") / f"{args.name}_{args.split}{suffix}.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\nwritten {out}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataroot", type=str, default=DEFAULT_H5)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--stress", type=str, default="none", choices=["none", "congestion"],
                        help="evaluate on the congested subset defined in configs/stress.yaml")
    parser.add_argument("--recalibrate", action="store_true",
                        help="shift the quantiles by offsets fitted on the congested val "
                             "subset (needs --stress congestion)")
    parser.add_argument("--out", type=str, default="results/baselines.json")
    parser.add_argument("--name", type=str, default=None,
                        help="run to evaluate (reads results/<name>.json). Without it: baselines")
    parser.add_argument("--device", type=str, default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--save_predictions", action="store_true",
                        help="also write results/predictions/<name>_<split>.npz "
                             "(whole split, congestion as a per-window flag)")
    args = parser.parse_args()

    # Senza --name si valutano le baseline, altrimenti la run indicata
    if args.name is None:
        evaluate_baselines(args)
    else:
        evaluate_model(args)
