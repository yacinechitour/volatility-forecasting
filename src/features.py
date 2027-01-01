"""Variables calculées à partir du carnet d'ordres."""

import numpy as np
import pandas as pd

from src.data import BUCKET_SECONDS, read_book, read_targets

WINDOWS = [600, 300, 150]  # en secondes, comptées depuis la fin
FEATURE_COLUMNS = ["vol_600", "vol_300", "vol_150", "spread_mean"]
STEP_SECONDS = 10  # durée d'un pas de séquence pour le LSTM, donc 60 pas


def compute_wap(book):
    """Calcule le WAP (prix moyen pondéré) de chaque ligne du carnet.

    Entrée : DataFrame avec bid_price1, ask_price1, bid_size1, ask_size1.
    Sortie : Series de même longueur que le carnet, une valeur par ligne.
    """
    wap = (book["bid_price1"]*book["ask_size1"]+book["bid_size1"]*book["ask_price1"])/(book["bid_size1"]+book["ask_size1"])
    return wap

def realized_volatility(wap):
    """Calcule la volatilité réalisée d'une suite de WAP.

    Entrée : Series des WAP d'UNE action et d'UN time_id, dans l'ordre du temps.
    Sortie : un nombre >= 0. Avec moins de deux prix, renvoie 0.0.
    """
 
    rt= np.diff(np.log(wap), n=1)

    return np.sqrt(np.sum(rt**2))


def make_features(book):
    """Calcule les variables d'une action : une ligne par time_id.

    Entrée : carnet d'UNE action, trié par time_id puis par seconde.
    Sortie : DataFrame avec time_id, vol_600, vol_300, vol_150, spread_mean.
    vol_300 est la volatilité réalisée sur les 300 dernières secondes, c'est-à-dire
    les lignes dont seconds_in_bucket >= 300. Le spread est relatif : ask / bid - 1.
    """
    wap = compute_wap(book)
    spread = book["ask_price1"] / book["bid_price1"] - 1

    features = pd.DataFrame({"spread_mean": spread.groupby(book["time_id"]).mean()})
    for window in WINDOWS:
        recent = book["seconds_in_bucket"] >= BUCKET_SECONDS - window
        features[f"vol_{window}"] = (
            wap[recent].groupby(book.loc[recent, "time_id"]).apply(realized_volatility)
        )
    return features.reset_index()


def build_dataset(raw_dir, stocks):
    """Assemble variables et cible : une ligne par couple (stock_id, time_id)."""
    tables = []
    for stock_id in stocks:  # une action à la fois, pour économiser la mémoire
        features = make_features(read_book(raw_dir, stock_id))
        features["stock_id"] = stock_id
        tables.append(features)
    return pd.concat(tables).merge(
        read_targets(raw_dir, stocks), on=["stock_id", "time_id"], validate="one_to_one"
    )


def make_sequences(book):
    """Transforme le carnet d'une action en séquences pour le LSTM.

    Chaque time_id devient 60 pas de 10 secondes, avec 2 variables par pas :
    la volatilité réalisée pendant le pas et le dernier spread connu.
    Sortie : les time_id et un tableau de forme (nombre de time_id, 60, 2).
    """
    n_steps = BUCKET_SECONDS // STEP_SECONDS
    # Le premier prix d'une fenêtre n'a pas de précédent : son rendement vaut 0.
    log_return = np.log(compute_wap(book)).groupby(book["time_id"]).diff().fillna(0)
    steps = pd.DataFrame({
        "time_id": book["time_id"],
        "step": book["seconds_in_bucket"] // STEP_SECONDS,
        "squared_return": log_return**2,
        "spread": book["ask_price1"] / book["bid_price1"] - 1,
    }).groupby(["time_id", "step"])

    # unstack : une ligne par time_id, une colonne par pas. Un pas sans ligne donne NaN.
    all_steps = range(n_steps)
    volatility = np.sqrt(steps["squared_return"].sum()).unstack().reindex(columns=all_steps)
    spread = steps["spread"].last().unstack().reindex(columns=all_steps)
    volatility = volatility.fillna(0)  # pas de mise à jour : aucun mouvement
    spread = spread.ffill(axis=1)  # pas de mise à jour : dernier spread connu

    sequences = np.stack([volatility, spread], axis=2).astype("float32")
    return volatility.index.to_numpy(), sequences


def build_sequences(raw_dir, data):
    """Crée les séquences de toutes les actions, dans l'ordre des lignes de data."""
    all_sequences = np.zeros((len(data), BUCKET_SECONDS // STEP_SECONDS, 2), dtype="float32")
    for stock_id in data["stock_id"].unique():
        time_ids, sequences = make_sequences(read_book(raw_dir, stock_id))
        position = pd.Series(range(len(time_ids)), index=time_ids)
        rows = (data["stock_id"] == stock_id).to_numpy()
        all_sequences[rows] = sequences[position[data.loc[rows, "time_id"]]]
    return all_sequences
