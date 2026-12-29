"""Variables calculées à partir du carnet d'ordres."""

import numpy as np
import pandas as pd

from src.data import BUCKET_SECONDS, read_book, read_targets

WINDOWS = [600, 300, 150]  # en secondes, comptées depuis la fin
FEATURE_COLUMNS = ["vol_600", "vol_300", "vol_150", "spread_mean"]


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
