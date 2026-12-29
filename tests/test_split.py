"""Tests de src/split.py sur de petites données inventées."""

import pandas as pd

from src.split import split_time_ids


# --- Séparation et tailles ---

def test_no_time_id_in_two_sets():
    """Aucun time_id ne doit apparaître dans deux ensembles à la fois."""
    train, val, test = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    assert train.isdisjoint(val)
    assert train.isdisjoint(test)
    assert val.isdisjoint(test)


def test_every_time_id_is_used():
    """Tous les time_id donnés en entrée doivent être présents dans la sortie."""
    train, val, test = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    assert train | val | test == set(range(100))


def test_sizes_match_the_fractions():
    """Parts différentes, pour repérer une validation et un test inversés."""
    train, val, test = split_time_ids(range(100), val_fraction=0.20, test_fraction=0.10, seed=42)
    assert len(train) == 70
    assert len(val) == 20
    assert len(test) == 10


# --- Répétitions et actions incomplètes ---

def test_repeated_time_ids_count_once():
    """Des time_id répétés sur 10 actions donnent le même découpage qu'un seul exemplaire."""
    once = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    repeated = split_time_ids(list(range(100)) * 10, val_fraction=0.15, test_fraction=0.15, seed=42)
    assert repeated == once


def test_split_works_when_a_stock_misses_time_ids():
    """Même si une action a moins de time_id, chaque ligne va dans un seul ensemble."""
    stock1 = pd.DataFrame({"stock_id": 1, "time_id": range(100)})
    stock2 = pd.DataFrame({"stock_id": 2, "time_id": range(90)})
    df = pd.concat([stock1, stock2], ignore_index=True)

    train, val, test = split_time_ids(df["time_id"], val_fraction=0.15, test_fraction=0.15, seed=42)

    df_train = df[df["time_id"].isin(train)]
    df_val = df[df["time_id"].isin(val)]
    df_test = df[df["time_id"].isin(test)]

    assert len(df_train) + len(df_val) + len(df_test) == 190

    train_ids = set(df_train["time_id"])
    val_ids = set(df_val["time_id"])
    test_ids = set(df_test["time_id"])
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


# --- Reproductibilité et aléatoire ---

def test_same_seed_gives_same_split():
    """Deux appels avec la même graine donnent exactement le même découpage."""
    first = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    second = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    assert first == second


def test_another_seed_gives_another_split():
    """Deux graines différentes donnent deux découpages différents."""
    split_42 = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    split_43 = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=43)
    assert split_42 != split_43


def test_order_of_time_ids_does_not_matter():
    """L'ordre des time_id en entrée ne change pas le découpage."""
    # Avec ces numéros espacés, Python ne range pas un set dans un ordre fixe.
    ids = list(range(0, 32000, 256))
    forward = split_time_ids(ids, val_fraction=0.15, test_fraction=0.15, seed=42)
    backward = split_time_ids(ids[::-1], val_fraction=0.15, test_fraction=0.15, seed=42)
    assert forward == backward


def test_split_is_random_not_sorted():
    """Le découpage est aléatoire et ne garde pas simplement les 70 premiers."""
    train, _, _ = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    assert train != set(range(70))


# --- Effet de bord et type de retour ---

def test_input_is_not_modified():
    """La liste passée en entrée reste identique après l'appel."""
    ids = [3, 1, 2, 0, 7, 5, 6, 4, 11, 9, 10, 8, 15, 13, 14, 12, 19, 17, 18, 16]
    original = list(ids)
    split_time_ids(ids, val_fraction=0.15, test_fraction=0.15, seed=42)
    assert ids == original


def test_returns_three_sets():
    """La fonction renvoie bien trois ensembles (set) Python."""
    train, val, test = split_time_ids(range(100), val_fraction=0.15, test_fraction=0.15, seed=42)
    assert isinstance(train, set)
    assert isinstance(val, set)
    assert isinstance(test, set)
