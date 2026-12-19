# Mitigation A: training weighted on congested windows

The project tests mitigations for the model's behaviour under distribution shift. The one adopted in the main model is B, regime-specific recalibration (`src/utils/recalibration.py`). This folder holds the second one, A, which was also tested.

## Idea

Congested windows (same rule as the stress test: network average speed at the last step below 50.24 mph) get a weight of 9.05 in the training pinball loss. That is the ratio of normal to congested windows in the training set, 20,352 / 2,248, so that both regimes count equally; the value was fixed in advance, not chosen by looking at the results. Validation is not weighted, so early stopping and the scheduler use the same loss as the base run.

## Two experiments

A was tested twice: on the final two-block model, compared with the main model, and earlier on the one-block model, compared with its unweighted version. The comparison between the final-model run and the main model is in `results/comparison.csv`, with figures in `results/figures/`. For the one-block experiment only A's results are kept in `results/`; its base run is not included in the repository.

## Results on the final model (two blocks, seed 42, T4)

Run `graph_temporal_directed_pinball_2b_cw9`: 88 epochs, best at epoch 78, 27.4 minutes, 19,497 parameters like the main model. Criterion fixed before the run, on validation only: improve the congested validation set without making the full validation set worse by more than 1%.

| | Main model | A | Change |
|---|---|---|---|
| Val, MAE / pinball | 3.087 / 1.022 | 3.143 / 1.047 | +1.8% / +2.4% |
| Congested val, MAE / pinball | 5.465 / 1.774 | 5.396 / 1.755 | −1.3% / −1.1% |
| Test, MAE / pinball | 3.432 / 1.134 | 3.495 / 1.160 | +1.8% / +2.3% |
| Congested test, MAE / pinball | 5.471 / 1.784 | 5.437 / 1.774 | −0.6% / −0.6% |
| Congested test, width / coverage at 60′ | 16.87 / 0.787 | 16.21 / 0.780 | −3.9% |

A fails the criterion: the full validation set gets 2.4% worse. The test set, not used for the decision, confirms it. Compared with the one-block model the trade-off is worse, because the final model is already stronger under stress. A also hurts calibration where the model is weakest: under congestion it narrows the intervals more than it reduces the error, and coverage at 60 minutes drops from 0.787 to 0.780. B instead fixes the lower tail without these costs. Only one weight value was tried.

## Results on the one-block model (seed 42, T4)

| | Base | A | Change |
|---|---|---|---|
| Val, MAE / pinball | 3.228 / 1.075 | 3.252 / 1.085 | +0.8% / +0.9% |
| Congested val, MAE / pinball | 5.769 / 1.882 | 5.644 / 1.834 | −2.2% / −2.5% |
| Test, MAE / pinball | 3.576 / 1.190 | 3.611 / 1.202 | +1.0% / +1.0% |
| Congested test, MAE / pinball | 5.734 / 1.879 | 5.640 / 1.846 | −1.6% / −1.8% |
| Congested test, width / coverage | 18.543 / 0.801 | 17.819 / 0.798 | −3.9% |

Here too it is a trade-off: it gains under congestion and loses on normal traffic, so A is not adopted; validation already showed this. The gain is small compared with the degradation caused by the shift (MAE +60% under congestion), and differences around 1% with a single seed should be taken with caution.

In A's json, `train_loss` is the weighted pinball loss, so it cannot be compared with the base run's; `val_loss` can.

## Files and commands

| File | What it does |
|---|---|
| `weighting.py` | congestion rule on the batch and weighted pinball loss |
| `train.py` | same training as `src/train.py`; only the training-loop loss changes, and it is weighted |
| `evaluate.py` | `src.evaluate`, reading from and writing to this folder |
| `paths.py` | redirects `src`'s `results/` and `checkpoints/` into this folder |

```bash
python -m extra.congestion_weighting.train --congestion_weight 9.05 --name graph_temporal_directed_pinball_2b_cw9
python -m extra.congestion_weighting.evaluate --name graph_temporal_directed_pinball_2b_cw9 --split test --stress congestion
```
