"""Comparaison des modèles et analyse de leurs erreurs.

Chaque fonction reçoit le tableau des prévisions : stock_id, time_id, target, puis une
colonne par modèle. Le LSTM a une colonne par graine : lstm_0, lstm_1, lstm_2.
"""

import numpy as np
import pandas as pd

from src.evaluate import rmspe

ID_COLUMNS = ["stock_id", "time_id", "target"]
LEVELS = ["très faible", "faible", "moyenne", "forte", "très forte"]


def median_error(y_true, y_pred):
    """Erreur relative médiane : la moitié des prévisions se trompent de moins que ça."""
    return float((y_pred / y_true - 1).abs().median())


def share_too_low(y_true, y_pred):
    """Part des prévisions plus basses que la vraie valeur."""
    return float((y_pred < y_true).mean())


def measure_models(predictions, measure=rmspe):
    """Applique une mesure à chaque modèle. Pour le LSTM : moyenne des mesures des graines."""
    values = pd.Series({
        column: measure(predictions["target"], predictions[column])
        for column in predictions.columns if column not in ID_COLUMNS
    })
    is_lstm = values.index.str.startswith("lstm_")
    result = values[~is_lstm].copy()
    result["lstm"] = values[is_lstm].mean()
    return result


def scores_by_stock(predictions):
    """RMSPE de chaque modèle, une ligne par action."""
    return pd.DataFrame({
        stock_id: measure_models(group) for stock_id, group in predictions.groupby("stock_id")
    }).T.rename_axis("stock_id")


def scores_by_level(predictions):
    """RMSPE selon la vraie volatilité, rangée en 5 groupes de même taille."""
    levels = pd.qcut(predictions["target"], len(LEVELS), labels=LEVELS)
    return pd.DataFrame({
        level: measure_models(predictions[levels == level]) for level in LEVELS
    }).T.rename_axis("vraie_volatilite")


def bootstrap_gap(predictions, reference, model, seed, n_draws=1000):
    """Intervalle à 95 % de l'écart RMSPE(reference) - RMSPE(model).

    On recalcule l'écart sur n_draws tirages au sort, avec remise, des time_id. On tire des
    time_id entiers car, au même moment, les actions se ressemblent.
    Écart positif : model est meilleur. Si 0 est dans l'intervalle, on ne peut pas conclure.
    """
    rows = list(predictions.groupby("time_id").indices.values())
    rng = np.random.default_rng(seed)
    gaps = []
    for _ in range(n_draws):
        drawn = rng.integers(len(rows), size=len(rows))
        scores = measure_models(predictions.iloc[np.concatenate([rows[i] for i in drawn])])
        gaps.append(scores[reference] - scores[model])
    low, high = np.quantile(gaps, [0.025, 0.975])
    return float(low), float(high)
