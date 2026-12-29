"""Lecture des données Optiver, tirage des actions et vérification du carnet d'ordres."""

import random
from pathlib import Path

import pandas as pd
import yaml

BUCKET_SECONDS = 600  # une fenêtre dure 10 minutes : secondes 0 à 599
PRICE_COLUMNS = ["bid_price1", "ask_price1", "bid_price2", "ask_price2"]
SIZE_COLUMNS = ["bid_size1", "ask_size1", "bid_size2", "ask_size2"]


def load_config(path):
    """Lit le fichier de configuration YAML."""
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def require(path):
    """Renvoie le chemin s'il existe, sinon explique quoi faire."""
    if not Path(path).exists():
        raise FileNotFoundError(f"{path} est introuvable. Voir la section Données du README.")
    return Path(path)


def read_stock_ids(raw_dir):
    """Lit les identifiants des actions, sans charger la cible."""
    path = require(Path(raw_dir) / "train.csv")
    return pd.read_csv(path, usecols=["stock_id"])["stock_id"].unique().tolist()


def draw_stocks(stock_ids, n, seed):
    """Tire n actions distinctes. Même graine, même tirage."""
    # On trie d'abord : l'ordre du fichier ne doit pas changer le tirage.
    return sorted(random.Random(seed).sample(sorted(stock_ids), n))


def read_targets(raw_dir, stocks):
    """Lit la cible (volatilité des 10 minutes suivantes) des actions choisies."""
    targets = pd.read_csv(require(Path(raw_dir) / "train.csv"))
    return targets[targets["stock_id"].isin(stocks)].reset_index(drop=True)


def read_book(raw_dir, stock_id):
    """Lit le carnet d'ordres d'une seule action."""
    return pd.read_parquet(require(Path(raw_dir) / "book_train.parquet" / f"stock_id={stock_id}"))


def find_book_problems(book):
    """Compte les anomalies d'un carnet. Zéro partout = carnet propre."""
    seconds = book["seconds_in_bucket"]
    first_second = book.groupby("time_id")["seconds_in_bucket"].min()
    counts = {
        "valeurs manquantes": book.isna().any(axis=1).sum(),
        "doublons (time_id, seconde)": book.duplicated(["time_id", "seconds_in_bucket"]).sum(),
        "prix <= 0": (book[PRICE_COLUMNS] <= 0).any(axis=1).sum(),
        "volumes <= 0": (book[SIZE_COLUMNS] <= 0).any(axis=1).sum(),
        "ask < bid": (book["ask_price1"] < book["bid_price1"]).sum(),
        "secondes hors 0-599": (~seconds.between(0, BUCKET_SECONDS - 1)).sum(),
        "time_id sans seconde 0": (first_second != 0).sum(),
    }
    return {name: int(count) for name, count in counts.items()}


def find_target_problems(targets):
    """Compte les anomalies de la cible. La RMSPE divise par elle : zéro est interdit."""
    return {
        "cibles manquantes": int(targets["target"].isna().sum()),
        "cibles <= 0": int((targets["target"] <= 0).sum()),
        "doublons (stock_id, time_id)": int(targets.duplicated(["stock_id", "time_id"]).sum()),
    }


def check_data(config):
    """Vérifie les actions choisies et renvoie un rapport texte. Ne corrige rien."""
    raw_dir, stocks = config["raw_dir"], config["stocks"]
    all_ids = read_stock_ids(raw_dir)
    expected = draw_stocks(all_ids, config["n_stocks"], config["seed"])
    targets = read_targets(raw_dir, stocks)

    lines = [
        "VÉRIFICATION DES DONNÉES",
        f"Actions disponibles : {len(all_ids)}",
        f"Actions choisies : {stocks}",
        f"Identiques au tirage avec la graine {config['seed']} : "
        + ("oui" if stocks == expected else "NON"),
        "",
        "action | lignes du carnet | time_id | secondes sans mise à jour",
    ]
    problems = [f"cible, {name} : {n}" for name, n in find_target_problems(targets).items() if n]
    if stocks != expected:
        problems.append("la liste des actions ne correspond pas au tirage")

    time_ids_by_stock = []
    for stock_id in stocks:  # une action à la fois, pour économiser la mémoire
        book = read_book(raw_dir, stock_id)
        in_book = set(book["time_id"])
        in_target = set(targets.loc[targets["stock_id"] == stock_id, "time_id"])
        time_ids_by_stock.append(in_target)

        missing_seconds = 1 - len(book) / (len(in_book) * BUCKET_SECONDS)
        lines.append(f"{stock_id:6d} | {len(book):16d} | {len(in_book):7d} | {missing_seconds:.1%}")

        counts = find_book_problems(book)
        counts["cibles sans carnet"] = len(in_target - in_book)
        counts["carnets sans cible"] = len(in_book - in_target)
        problems += [f"action {stock_id}, {name} : {n}" for name, n in counts.items() if n]

    all_time_ids = set.union(*time_ids_by_stock)
    common = set.intersection(*time_ids_by_stock)
    lines += [
        "",
        f"Lignes de cible : {len(targets)}",
        f"time_id différents : {len(all_time_ids)}, dont {len(common)} communs à toutes les actions",
        "",
        "ANOMALIES",
    ]
    lines += problems or ["Aucune anomalie"]
    return "\n".join(lines) + "\n"
