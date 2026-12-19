# Graph Traffic Forecasting under Distribution Shift

Probabilistic traffic speed forecasting on **METR-LA** (207 highway sensors in Los Angeles) at 15, 30 and 60 minutes, with a **GCN + GRU** model that outputs three quantiles (10th, 50th, 90th). Beyond average error, the project checks whether the prediction intervals stay reliable when traffic becomes congested.

Deep Learning course project, Politecnico di Bari (Prof. Vito Walter Anelli). Slides: [`docs/slides.pdf`](docs/slides.pdf).

## Highlights

- **The graph model is the best at every horizon**: it is the only model that beats both baselines (persistence and historical average) in MAE at 15, 30 and 60 minutes.
- **The gain comes from the graph, not from model size**: an ablation with the same architecture but no neighbours shows that 82–89% of the improvement comes from message passing.
- **Stress test on congestion peaks**: under congestion the error grows by 59%, and at 60 minutes the lower bound of the interval becomes overconfident (coverage 0.787 instead of 0.80).
- **Regime-specific recalibration** fixes it without retraining: coverage goes back to 0.795, with intervals only 1.4% wider.

| Model | Params | MAE, normal (mph) | MAE, congestion (mph) | Test pinball |
|---|---|---|---|---|
| Persistence | – | 4.34 | 6.75 | – |
| Historical average | – | 4.19 | 7.23 | – |
| GRU without graph | 3,945 | 3.70 | 5.97 | 1.255 |
| **GCN + GRU** | 19,497 | **3.43** | **5.47** | **1.134** |
| GAT + GRU (variant) | 26,153 | 3.47 | 5.56 | 1.151 |

Test set, MAE averaged over the three horizons. "Congestion" is the 802 test windows where the network's average speed is below 50.24 mph (the slowest 10% of training).

## Model

Two spatio-temporal blocks. In each block, two GCN layers run on the directed, distance-weighted sensor graph, followed by a GRU per sensor. Hidden size 32, 12-step history (one hour), pinball loss on three quantiles. Each GCN layer keeps a separate weight for the sensor itself and for its neighbours (H′ = ÂXW + XB), so the sensor's own speed is not diluted in the neighbour average. Message passing is written from scratch in PyTorch, with no graph libraries.

Compared against persistence, historical average and a GRU without graph. The variant uses the same architecture with a graph attention (GAT) layer instead of the GCN.

## Repository structure

```
src/
  data/       loading metr-la.h5, windows, chronological split, graph, stress test
  models/     baselines, GRU without graph, graph-temporal model (GCN and GAT)
  losses.py   masked MAE and pinball loss
  utils/      metrics, calibration, regime-specific recalibration, seed, device
  train.py    training
  evaluate.py evaluation on val/test, including the congested subset
  analysis.py per-sensor analysis
configs/      stress.yaml, the stress-test definition
results/      json and csv for every run, figures
checkpoints/  weights of the main model, the identity ablation and the GRU without graph
extra/        additional experiments, each with its own README
data/         empty: see data/README.md
docs/         slides
```

## Installation

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

or `conda env create -f environment.yaml`. Then download the data as described in [`data/README.md`](data/README.md). Run every command from the project root.

Sanity values you should get when re-running: 22,600 / 3,202 / 6,114 train, val and test windows; scaler mean and std 58.5844 and 12.8227 mph; 1,515 edges in the directed graph; congestion threshold 50.24 mph, with 2,248 / 422 / 802 congested windows.

## Reproducing the results

Main model (about 30 minutes on a Tesla T4):

```bash
python -m src.train --model graph_temporal --graph directed --loss pinball \
    --name graph_temporal_directed_pinball_2b
python -m src.evaluate --name graph_temporal_directed_pinball_2b --split val
python -m src.evaluate --name graph_temporal_directed_pinball_2b --split test --save_predictions
python -m src.evaluate --name graph_temporal_directed_pinball_2b --split test --stress congestion
python -m src.evaluate --name graph_temporal_directed_pinball_2b --split test --stress congestion --recalibrate
```

The other defaults in `train.py` already match the final configuration (AdamW, lr 1e-3, weight decay 1e-4, ReduceLROnPlateau, batch 64, dropout 0, seed 42).

The other runs change only a few arguments:

| Run | Arguments |
|---|---|
| `gru_nograph_pinball` | `--model gru --loss pinball` |
| `graph_temporal_identity_pinball_2b` | `--graph identity` (ablation: no exchange between sensors) |
| `graph_temporal_symmetric_pinball_2b` | `--graph symmetric` |
| `graph_temporal_directed_pinball_2b_l1` / `_l3` | `--num_layers 1` / `3` |
| `graph_attention_directed_pinball_2b` | `--model graph_attention` |

Baselines and per-sensor analysis:

```bash
python -m src.evaluate --split test                                       # persistence and historical average
python -m src.evaluate --split test --stress congestion
python -m src.analysis --per_sensor          # needs the predictions saved with --save_predictions
python -m src.analysis --graph_examples
```

For the per-sensor analysis, also run `--save_predictions` on `graph_temporal_identity_pinball_2b`. Saved predictions are not included in the repository (about 130 MB).

All runs use a single seed (42) on a Colab Tesla T4; every json in `results/` stores the arguments, number of parameters, epochs and timings. The `gru_plateau_*` runs come from an earlier version of the code and only document choices made along the way.

## Extra

| Folder | Contents |
|---|---|
| `extra/congestion_weighting` | second mitigation: loss weighted on congested windows |

## Data and references

METR-LA and the sensor graph come from Li et al., *Diffusion Convolutional Recurrent Neural Network: Data-Driven Traffic Forecasting*, ICLR 2018 ([DCRNN repository](https://github.com/liyaguang/DCRNN)). Only the data is used, none of the DCRNN model code.
