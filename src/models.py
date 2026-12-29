"""Modèles simples : naïf et régression linéaire."""

import numpy as np
from sklearn.linear_model import LinearRegression

from src.features import FEATURE_COLUMNS


def predict_naive(data):
    """Prévoit que la volatilité future sera celle des 10 dernières minutes (vol_600)."""
    return data["vol_600"]


def fit_linear(train):
    """Entraîne une régression linéaire sur FEATURE_COLUMNS pour prévoir target.

    Chaque ligne a le poids 1 / target² : minimiser l'erreur au carré pondérée
    revient alors à minimiser la RMSPE. Sortie : modèle scikit-learn entraîné.
    """
    weights = 1 / train["target"] ** 2
    return LinearRegression().fit(train[FEATURE_COLUMNS], train["target"], sample_weight=weights)


def apply_floor(predictions, train):
    """Remonte les prévisions trop basses à la plus petite volatilité du train.

    Une volatilité ne peut pas être négative, mais une régression linéaire l'ignore.
    """
    return np.maximum(predictions, train["target"].min())
