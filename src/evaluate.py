"""Mesure de l'erreur, la même pour tous les modèles."""

import numpy as np


def rmspe(y_true, y_pred):
    """Racine de la moyenne des erreurs relatives au carré. 0.25 = environ 25 % d'erreur."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    return float(np.sqrt(np.mean(((y_true - y_pred) / y_true) ** 2)))
