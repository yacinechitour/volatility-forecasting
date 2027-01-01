"""Tests de make_sequences (src/features.py) sur des données inventées."""

import numpy as np
import pandas as pd
import pytest

import src.features
from src.features import build_sequences, make_features, make_sequences


def make_book():
    """Mini-carnet avec deux time_id (5 et 11) pour tester make_sequences."""
    # Volumes bid/ask égaux : le WAP vaut exactement le prix milieu p.
    p = np.concatenate([
        np.exp([0.0, 0.03, -0.01, 0.02, 0.02]),
        np.ones(2),
    ])
    return pd.DataFrame({
        "time_id": [5] * 5 + [11] * 2,
        "seconds_in_bucket": [0, 3, 9, 25, 599, 0, 300],
        "bid_price1": p * 0.99,
        "ask_price1": p * 1.01,
        "bid_size1": 10,
        "ask_size1": 10,
    })


def test_shape_and_time_ids():
    time_ids, sequences = make_sequences(make_book())
    assert list(time_ids) == [5, 11]
    assert sequences.shape == (2, 60, 2)


def test_volatility_goes_to_the_right_step():
    _, sequences = make_sequences(make_book())
    # Pas 0 : rendements +0.03 et -0.04 ; pas 1 : vide ; pas 2 : rendement +0.03.
    assert sequences[0, 0, 0] == pytest.approx(0.05, abs=1e-6)
    assert sequences[0, 1, 0] == pytest.approx(0.0, abs=1e-6)
    assert sequences[0, 2, 0] == pytest.approx(0.03, abs=1e-6)


def test_steps_rebuild_the_full_volatility():
    book = make_book()
    time_ids, sequences = make_sequences(book)
    features = make_features(book).set_index("time_id")
    rebuilt = np.sqrt(np.sum(sequences[:, :, 0] ** 2, axis=1))
    assert rebuilt == pytest.approx(features.loc[time_ids, "vol_600"].to_numpy(), abs=1e-6)


def test_spread_is_carried_forward():
    book = make_book()
    row = (book["time_id"] == 11) & (book["seconds_in_bucket"] == 300)
    book.loc[row, "ask_price1"] = 1.02
    _, sequences = make_sequences(book)
    # Le spread de la seconde 0 est conservé jusqu'au pas 29, puis remplacé au pas 30.
    assert sequences[1, :30, 1] == pytest.approx(np.full(30, 1.01 / 0.99 - 1), abs=1e-6)
    assert sequences[1, 30:, 1] == pytest.approx(np.full(30, 1.02 / 0.99 - 1), abs=1e-6)


def test_no_missing_value():
    _, sequences = make_sequences(make_book())
    assert not np.isnan(sequences).any()


def test_sequences_follow_the_order_of_the_rows(monkeypatch):
    monkeypatch.setattr(src.features, "read_book", lambda raw_dir, stock_id: make_book())
    data = pd.DataFrame({"stock_id": [3, 14, 3, 14], "time_id": [11, 5, 5, 11]})
    _, (seq_5, seq_11) = make_sequences(make_book())
    result = build_sequences("data/raw", data)
    for row, expected in zip(result, [seq_11, seq_5, seq_5, seq_11]):
        assert np.array_equal(row, expected)
