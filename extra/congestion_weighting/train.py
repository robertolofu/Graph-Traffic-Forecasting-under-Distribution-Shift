"""Training con la mitigazione A (training pesato sulle finestre congestionate).

Stesso training di src/train.py: cambia solo la loss del ciclo di training, che è la
pinball pesata. La validation non è pesata, quindi early stopping e scheduler guardano
la stessa loss della run base.

Uso:
    python -m extra.congestion_weighting.train --congestion_weight 9.05
"""

import argparse
import csv
import json
import time

import torch
import torch.optim as optim

from src.data.dataset import DEFAULT_H5, FEATURE_NAMES, WINDOW_SIZE, build_all, denormalize, make_loaders
from src.data.graph import DEFAULT_ADJ, GRAPH_VARIANTS
from src.data.stress import DEFAULT_STRESS, load_stress_config
from src.losses import TAUS, masked_pinball
from src.train import build_model
from src.utils.device import get_device
from src.utils.seed import set_seed

from extra.congestion_weighting.paths import CHECKPOINTS, RESULTS
from extra.congestion_weighting.weighting import is_congested, weighted_pinball


def train(args, threshold_mph):
    set_seed(args.seed)  # Seed fisso per poter ripetere la run
    device = get_device(args.device)  # GPU se disponibile, altrimenti CPU

    # Tre dataset, statistiche di normalizzazione e informazioni sui sensori
    train_dataset, val_dataset, test_dataset, mean, std, info = build_all(args.dataroot, getattr(args, "window_size", WINDOW_SIZE))
    train_loader, val_loader = make_loaders(train_dataset, val_dataset, batch_size=args.batch_size)

    input_dim = len(FEATURE_NAMES)  # 4 canali per sensore e istante
    criterion, n_quantiles = masked_pinball, len(TAUS)   # Pinball non pesata: serve alla validation
    model, adj = build_model(args.model, input_dim, args.hidden_dim, args.dropout,
                             args.graph, args.adj_path, info["sensor_ids"], device,
                             n_quantiles, args.num_layers)

    # AdamW applica il weight decay a parte, invece di passarlo dentro il passo adattivo come Adam
    if args.optimizer == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    else:
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)

    n_params = sum(p.numel() for p in model.parameters())  # Numero di parametri addestrabili
    graph = args.graph if args.model != "gru" else "none"
    print(f"device {device} | {args.model} (graph: {graph}) | loss {args.loss} | {n_params} parameters | "
          f"batch {args.batch_size} | lr {args.lr}")
    # Taglia il learning rate quando la val loss si ferma
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=args.lr_factor, patience=args.lr_patience
    )

    # Percorso del checkpoint migliore, nella cartella dell'extra
    checkpoint = CHECKPOINTS / f"{args.name}.pth"
    checkpoint.parent.mkdir(parents=True, exist_ok=True)

    # Liste per il log di ogni epoca e variabili per l'early stopping
    train_losses, val_losses, lrs, grad_norm_means, clipped_fractions = [], [], [], [], []
    val_loss_min, best_epoch, epochs_no_improve = float("inf"), 0, 0
    t_start = time.time()

    for epoch in range(1, args.n_epochs + 1):
        t_epoch = time.time()

        # Somme della loss e numero di target validi, azzerate a ogni epoca
        train_loss, train_valid = 0.0, 0
        val_loss, val_valid = 0.0, 0
        grad_norms = []

        # Training
        model.train()  # Modalità training (attiva il dropout)
        for x, y, y_mask in train_loader:
            x, y, y_mask = x.to(device), y.to(device), y_mask.to(device)  # Batch sul device
            # Peso 1 per le finestre normali, congestion_weight per quelle congestionate
            congested = is_congested(x, mean, std, threshold_mph)  # True per le finestre congestionate del batch
            weight = 1.0 + (args.congestion_weight - 1.0) * congested.float()
            out = model(x) if adj is None else model(x, adj)  # La GRU non riceve il grafo
            # Il modello lavora sui dati normalizzati, la loss si calcola in mph
            pred = denormalize(out, mean, std)
            loss = weighted_pinball(pred, y, y_mask, weight)  # Differenza da src/train.py: pinball pesata
            # Batch senza target validi: la loss è NaN e il batch si salta
            if torch.isnan(loss):
                continue
            optimizer.zero_grad()  # Azzera i gradienti del batch precedente
            loss.backward()  # Backpropagation
            # Con clip=None clip_grad_norm_ non taglia ma restituisce comunque la norma, che finisce nel log
            max_norm = args.clip if args.clip is not None else float("inf")
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm)
            grad_norms.append(float(grad_norm))
            optimizer.step()  # Aggiornamento dei pesi
            # La loss è già una media sui target validi: moltiplicata per il loro numero
            # dà la somma, che alla fine si divide per il totale
            n_valid = int(y_mask.sum())
            train_loss += loss.item() * n_valid
            train_valid += n_valid

        # Validation: stessi passaggi, senza gradienti
        model.eval()  # Modalità valutazione (disattiva il dropout)
        with torch.no_grad():  # Niente grafo computazionale: meno memoria e più velocità
            for x, y, y_mask in val_loader:
                x, y, y_mask = x.to(device), y.to(device), y_mask.to(device)
                out = model(x) if adj is None else model(x, adj)
                pred = denormalize(out, mean, std)
                loss = criterion(pred, y, y_mask)
                if torch.isnan(loss):
                    continue
                n_valid = int(y_mask.sum())
                val_loss += loss.item() * n_valid
                val_valid += n_valid

        # Se non c'è stato nessun batch valido la loss è NaN, non 0
        train_loss = train_loss / train_valid if train_valid else float("nan")
        val_loss = val_loss / val_valid if val_valid else float("nan")

        lr = optimizer.param_groups[0]["lr"]  # Learning rate usato in questa epoca
        scheduler.step(val_loss)  # Lo scheduler guarda la val loss

        # Norma media dei gradienti e quota di batch tagliati dal clipping, per il log
        grad_norm_mean = sum(grad_norms) / len(grad_norms) if grad_norms else float("nan")
        clipped = (sum(n > args.clip for n in grad_norms) / len(grad_norms)
                   if args.clip is not None and grad_norms else 0.0)
        lrs.append(lr)
        grad_norm_means.append(grad_norm_mean)
        clipped_fractions.append(clipped)

        train_losses.append(train_loss)
        val_losses.append(val_loss)

        # Si salva solo il checkpoint migliore sulla validation
        if val_loss < val_loss_min:
            val_loss_min = val_loss
            best_epoch = epoch
            epochs_no_improve = 0
            torch.save(model.state_dict(), checkpoint)
            mark = " *"  # Asterisco nel log sulle epoche migliori
        else:
            epochs_no_improve += 1
            mark = ""

        print(f"epoch {epoch:3d}/{args.n_epochs} | train {train_loss:6.3f} | val {val_loss:6.3f} | "
              f"lr {lr:.5f} | "
              f"grad {grad_norm_mean:6.2f} ({clipped * 100:3.0f}% clipped) | "
              f"{time.time() - t_epoch:5.1f}s{mark}")

        # Patience 10, il doppio di quella dello scheduler: il lr può essere ridotto almeno una volta
        # prima di fermarsi
        if epochs_no_improve >= args.patience:
            print(f"early stopping at epoch {epoch}: "
                  f"{args.patience} epochs without improvement (best: {best_epoch})")
            break

    # best_epoch resta 0 solo se la val loss non è mai stata un numero
    if best_epoch == 0:
        raise RuntimeError("no valid epoch: the val loss was never a number")

    # Log per epoca in csv e riassunto della run in json
    results_dir = RESULTS
    results_dir.mkdir(parents=True, exist_ok=True)

    with open(results_dir / f"{args.name}_log.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "lr", "grad_norm", "clipped_frac"])  # Intestazione del csv
        for epoch, row in enumerate(zip(train_losses, val_losses, lrs,
                                        grad_norm_means, clipped_fractions), start=1):
            train_loss, val_loss, lr, grad_norm_mean, clipped = row
            writer.writerow([epoch, f"{train_loss:.6f}", f"{val_loss:.6f}", f"{lr:.8f}",
                             f"{grad_norm_mean:.6f}", f"{clipped:.4f}"])

    epochs_run = len(train_losses)  # Epoche eseguite prima dell'early stopping
    duration = time.time() - t_start

    metrics = {
        "name": args.name,
        "n_params": n_params,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "loss": args.loss,
        "train_loss": train_losses[best_epoch - 1],  # Valori dell'epoca migliore
        "val_loss": val_losses[best_epoch - 1],
        "duration": duration,
        "seconds_per_epoch": round(duration / max(epochs_run, 1), 2),
        "early_stopping": epochs_run < args.n_epochs,
        "device": str(device),
        "checkpoint": str(checkpoint),
        "args": vars(args)  # Tutti gli argomenti, per poter rilanciare la run
    }

    with open(results_dir / f"{args.name}.json", "w") as f:
        json.dump(metrics, f, indent=2)

    print(f"\nbest: val {args.loss} {val_loss_min:.3f} mph at epoch {best_epoch} "
          f"({epochs_run} epochs in {duration / 60:.1f} min)")
    print(f"checkpoint  {checkpoint}")
    print(f"metrics     {results_dir / f'{args.name}.json'}")

    return metrics


if __name__ == "__main__":
    # Stessi argomenti di src/train.py, più il peso delle finestre congestionate
    parser = argparse.ArgumentParser(description="Train with the pinball loss up-weighted "
                                                 "on congested windows (mitigation A, extra)")

    parser.add_argument("--name", type=str, default="graph_temporal_directed_pinball_cw9")
    parser.add_argument("--dataroot", type=str, default=DEFAULT_H5)
    parser.add_argument("--device", type=str, default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--n_epochs", type=int, default=150)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--hidden_dim", type=int, default=32)
    parser.add_argument("--model", type=str, default="graph_temporal",
                        choices=["gru", "graph_temporal", "graph_attention"])
    parser.add_argument("--graph", type=str, default="directed", choices=GRAPH_VARIANTS)
    parser.add_argument("--adj_path", type=str, default=DEFAULT_ADJ)
    parser.add_argument("--dropout", type=float, default=0.0)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--optimizer", type=str, default="adamw", choices=["adam", "adamw"])
    parser.add_argument("--lr_factor", type=float, default=0.1)
    parser.add_argument("--lr_patience", type=int, default=5)
    parser.add_argument("--clip", type=float, default=5.0, help="0 disables clipping")

    # 9.05 = finestre normali / congestionate sul train (20352 / 2248): i due regimi pesano uguale
    parser.add_argument("--congestion_weight", type=float, default=9.05,
                        help="training weight of congested windows; 9.05 = normal / congested "
                             "windows on train (20352 / 2248), fixed a priori. Val is not weighted")
    parser.add_argument("--stress_config", type=str, default=DEFAULT_STRESS)

    args = parser.parse_args()
    args.loss = "pinball"  # La mitigazione A ha senso solo con la testa a quantili
    # --clip 0 disattiva il clipping
    if args.clip is not None and args.clip <= 0:
        args.clip = None

    threshold = load_stress_config(args.stress_config)["congestion"]["threshold_mph"]  # Stessa soglia dello stress test
    print(f"congestion weighting: weight {args.congestion_weight} below {threshold} mph "
          f"(training only, val unweighted)")

    train(args, threshold)
