"""Tests de src/features.py sur de petites données inventées."""

import math

import numpy as np
import pandas as pd
import pytest

from src.features import compute_wap, realized_volatility


def make_book():
    """Mini-carnet de 3 lignes avec des prix et volumes variés."""
    return pd.DataFrame({
        "bid_price1": [1.00, 0.95, 1.10],
        "ask_price1": [1.02, 0.99, 1.15],
        "bid_size1": [10, 80, 25],
        "ask_size1": [30, 20, 25],
    })


# --- WAP ---

def test_wap_known_value():
    book = pd.DataFrame({
        "bid_price1": [1.00],
        "ask_price1": [1.02],
        "bid_size1": [10],
        "ask_size1": [30],
    })
    wap = compute_wap(book)
    assert wap.iloc[0] == pytest.approx(1.005)


def test_wap_equal_sizes_gives_mid_price():
    book = pd.DataFrame({
        "bid_price1": [1.00],
        "ask_price1": [1.02],
        "bid_size1": [50],
        "ask_size1": [50],
    })
    wap = compute_wap(book)
    assert wap.iloc[0] == pytest.approx(1.01)


def test_wap_is_between_bid_and_ask():
    book = make_book()
    wap = compute_wap(book)
    assert (wap >= book["bid_price1"]).all()
    assert (wap <= book["ask_price1"]).all()


def test_wap_has_one_value_per_row():
    book = make_book()
    wap = compute_wap(book)
    assert isinstance(wap, pd.Series)
    assert len(wap) == 3


def test_wap_does_not_modify_the_book():
    book = make_book()
    original = book.copy()
    compute_wap(book)
    pd.testing.assert_frame_equal(book, original)


# --- Volatilité réalisée ---

def test_volatility_known_value():
    # Suite choisie pour obtenir une volatilité exacte de 0.05
    wap = pd.Series(np.exp([0.0, 0.03, -0.01]))
    assert realized_volatility(wap) == pytest.approx(0.05)


def test_volatility_of_constant_price_is_zero():
    wap = pd.Series([1.01, 1.01, 1.01, 1.01])
    assert realized_volatility(wap) == pytest.approx(0.0)


def test_volatility_does_not_depend_on_price_level():
    wap = pd.Series([1.00, 1.02, 0.99, 1.01])
    assert realized_volatility(100 * wap) == pytest.approx(realized_volatility(wap))


def test_volatility_uses_log_returns():
    wap = pd.Series([1.0, 2.0])
    assert realized_volatility(wap) == pytest.approx(math.log(2))


def test_repeating_last_price_does_not_change_volatility():
    wap = pd.Series([1.0, 1.01, 0.99])
    wap_repeated = pd.Series([1.0, 1.0, 1.01, 1.01, 1.01, 0.99])
    assert realized_volatility(wap_repeated) == pytest.approx(realized_volatility(wap))


def test_fewer_than_two_prices_gives_zero():
    empty = pd.Series([], dtype=float)
    single = pd.Series([1.01])
    assert realized_volatility(empty) == pytest.approx(0.0)
    assert realized_volatility(single) == pytest.approx(0.0)


def test_volatility_ignores_the_index():
    values = [1.00, 1.02, 0.99]
    wap_default = pd.Series(values)
    wap_custom_index = pd.Series(values, index=[7, 3, 9])
    assert realized_volatility(wap_custom_index) == pytest.approx(realized_volatility(wap_default))
