"""Percorsi della mitigazione A: risultati e checkpoint restano in questa cartella."""

import pathlib

FOLDER = pathlib.Path("extra/congestion_weighting")
RESULTS = FOLDER / "results"  # json, csv e log delle run
CHECKPOINTS = FOLDER / "checkpoints"  # Pesi dei modelli

# Nomi di cartella da reindirizzare -> nuova posizione
_REDIRECT = {"results": RESULTS, "checkpoints": CHECKPOINTS}


class _RedirectedPathlib:
    """Sostituisce pathlib dentro un modulo di src: "results" e "checkpoints" puntano qui."""

    def __getattr__(self, name):
        return getattr(pathlib, name)  # Tutto il resto di pathlib resta uguale

    @staticmethod
    def Path(*parts):
        if parts and str(parts[0]) in _REDIRECT:  # Il percorso inizia con "results" o "checkpoints"?
            return _REDIRECT[str(parts[0])].joinpath(*parts[1:])  # Stesso percorso, ma dentro la cartella dell'extra
        return pathlib.Path(*parts)


def redirect(module):
    """Così si riusano train ed evaluate di src senza modificarli."""
    module.pathlib = _RedirectedPathlib()  # pathlib sostituito solo dentro il modulo passato
