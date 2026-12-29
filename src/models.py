"""Modèles : naïf, régression linéaire et LightGBM."""

import numpy as np
from lightgbm import LGBMRegressor, early_stopping
from sklearn.linear_model import LinearRegression

from src.features import FEATURE_COLUMNS


def rmspe_weights(target):
    """Poids 1 / target² : l'erreur au carré pondérée devient l'erreur relative au carré."""
    return 1 / target**2


def predict_naive(data):
    """Prévoit que la volatilité future sera celle des 10 dernières minutes (vol_600)."""
    return data["vol_600"]


def fit_linear(train):
    """Entraîne une régression linéaire sur FEATURE_COLUMNS pour prévoir target.

    Avec les poids de rmspe_weights, elle minimise la RMSPE sur le train.
    """
    weights = rmspe_weights(train["target"])
    return LinearRegression().fit(train[FEATURE_COLUMNS], train["target"], sample_weight=weights)


def fit_lightgbm(train, val, num_leaves, seed):
    """Entraîne LightGBM : une suite de petits arbres, chacun corrige les précédents.

    L'ajout d'arbres s'arrête quand la validation ne progresse plus depuis 50 arbres.
    num_leaves règle la complexité de chaque arbre.
    """
    model = LGBMRegressor(
        n_estimators=2000,  # un maximum, rarement atteint grâce à l'arrêt anticipé
        learning_rate=0.05,
        num_leaves=num_leaves,
        random_state=seed,
        n_jobs=1,  # un seul cœur : mêmes résultats à chaque lancement
        verbose=-1,
    )
    return model.fit(
        train[FEATURE_COLUMNS],
        train["target"],
        sample_weight=rmspe_weights(train["target"]),
        eval_X=val[FEATURE_COLUMNS],
        eval_y=val["target"],
        eval_sample_weight=[rmspe_weights(val["target"])],
        callbacks=[early_stopping(50, verbose=False)],
    )


def apply_floor(predictions, train):
    """Remonte les prévisions trop basses à la plus petite volatilité du train.

    Une volatilité ne peut pas être négative, mais une régression linéaire l'ignore.
    """
    return np.maximum(predictions, train["target"].min())
