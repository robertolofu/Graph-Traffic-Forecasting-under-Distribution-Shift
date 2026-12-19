"""Metriche puntuali per orizzonte (MAE, RMSE, MAPE), mascherate."""

from src.data.dataset import HORIZONS
from src.losses import masked_mae, masked_mape, masked_rmse

# Passi da 5 minuti -> minuti
HORIZON_MINUTES = {3: 15, 6: 30, 12: 60}


def evaluate_point(pred, target, mask, horizons=HORIZONS) -> dict:
    """pred, target, mask: [..., orizzonti]. Restituisce un dizionario serializzabile in json."""
    assert pred.shape == target.shape == mask.shape, "incompatible shapes"
    out = {}
    # Metriche separate per ogni orizzonte
    for i, h in enumerate(horizons):
        p, t, m = pred[..., i], target[..., i], mask[..., i]  # Fetta dell'orizzonte i
        out[f"h{h}"] = {
            "minutes": HORIZON_MINUTES.get(h, h * 5),
            "MAE": float(masked_mae(p, t, m)),
            "RMSE": float(masked_rmse(p, t, m)),
            "MAPE": float(masked_mape(p, t, m)),
            "n_valid": int(m.sum()),  # Numero di target validi usati
        }
    # Metriche su tutti gli orizzonti insieme
    out["overall"] = {
        "MAE": float(masked_mae(pred, target, mask)),
        "RMSE": float(masked_rmse(pred, target, mask)),
        "MAPE": float(masked_mape(pred, target, mask)),
    }
    return out
