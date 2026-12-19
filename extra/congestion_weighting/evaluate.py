"""Valuta una run della mitigazione A con src.evaluate, leggendo e scrivendo in questa cartella."""

import argparse

import src.evaluate as base
from src.data.dataset import DEFAULT_H5

from extra.congestion_weighting.paths import redirect


if __name__ == "__main__":
    # Stessi argomenti di src/evaluate.py, ma la run si legge da questa cartella
    parser = argparse.ArgumentParser(description="Evaluate a mitigation-A run")
    parser.add_argument("--name", type=str, default="graph_temporal_directed_pinball_cw9",
                        help="reads extra/congestion_weighting/results/<name>.json")
    parser.add_argument("--dataroot", type=str, default=DEFAULT_H5)
    parser.add_argument("--split", type=str, default="test", choices=["train", "val", "test"])
    parser.add_argument("--stress", type=str, default="none", choices=["none", "congestion"])
    parser.add_argument("--recalibrate", action="store_true")
    parser.add_argument("--device", type=str, default="auto", help="auto | mps | cuda | cpu")
    parser.add_argument("--save_predictions", action="store_true")   # serve a src.evaluate.evaluate_model
    args = parser.parse_args()

    redirect(base)  # results/ e checkpoints/ puntano alla cartella dell'extra
    base.evaluate_model(args)  # Valutazione identica a quella di src
