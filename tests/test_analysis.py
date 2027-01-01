"""Tests de src/analysis.py sur des données inventées."""

import numpy as np
import pandas as pd
import pytest

from src.analysis import (
    LEVELS,
    bootstrap_gap,
    measure_models,
    median_error,
    scores_by_level,
    scores_by_stock,
    share_too_low,
)


def make_predictions(n_time_ids=20):
    """Tableau de prévisions synthétiques avec deux actions et des erreurs relatives fixes."""
    time_ids = np.arange(1, n_time_ids + 1) * 10
    n_rows = 2 * n_time_ids
    target = np.arange(1, n_rows + 1) * 0.001
    return pd.DataFrame({
        "stock_id": [3] * n_time_ids + [31] * n_time_ids,
        "time_id": np.tile(time_ids, 2),
        "target": target,
        "naif": target * 1.5,
        "regression_lineaire": target * 1.2,
        "lightgbm": target * 0.9,
        "lstm_0": target * 1.1,
        "lstm_1": target * 1.3,
    })


# --- Mesures par modèle ---

def test_measure_models_exact_scores_and_lstm_average():
    scores = measure_models(make_predictions())
    assert list(scores.index) == ["naif", "regression_lineaire", "lightgbm", "lstm"]
    assert scores["naif"] == pytest.approx(0.5)
    assert scores["regression_lineaire"] == pytest.approx(0.2)
    assert scores["lightgbm"] == pytest.approx(0.1)
    # Moyenne des deux graines LSTM : (0.1 + 0.3) / 2 = 0.2.
    assert scores["lstm"] == pytest.approx(0.2)


def test_median_error_and_share_too_low():
    y_true = pd.Series([1.0, 2.0, 4.0, 10.0])
    y_pred = pd.Series([0.9, 2.0, 5.2, 15.0])
    # Erreurs relatives absolues : 0.1, 0.0, 0.3, 0.5 -> médiane (0.1 + 0.3) / 2 = 0.2.
    assert median_error(y_true, y_pred) == pytest.approx(0.2)
    # Une seule prévision strictement sous la cible (0.9 < 1.0) sur 4.
    assert share_too_low(y_true, y_pred) == pytest.approx(0.25)


# --- Découpage par action et par niveau ---

def test_scores_by_stock_isolates_each_stock():
    predictions = make_predictions()
    mask = predictions["stock_id"] == 31
    predictions.loc[mask, "naif"] = predictions.loc[mask, "target"] * 3

    scores = scores_by_stock(predictions)
    assert list(scores.index) == [3, 31]
    assert scores.loc[31, "naif"] == pytest.approx(2.0)
    assert scores.loc[3, "naif"] == pytest.approx(0.5)


def test_scores_by_level_order_and_top_quintile():
    predictions = make_predictions()
    top_20 = predictions["target"] > predictions["target"].quantile(0.8)
    predictions["naif"] = np.where(top_20, predictions["target"] * 2, predictions["target"])

    scores = scores_by_level(predictions)
    assert list(scores.index) == LEVELS
    assert scores.loc["très forte", "naif"] == pytest.approx(1.0)
    for level in LEVELS[:-1]:
        assert scores.loc[level, "naif"] == pytest.approx(0.0)


# --- Bootstrap de l'écart ---

def test_bootstrap_same_seed_gives_same_interval():
    predictions = make_predictions()
    rng = np.random.default_rng(0)
    predictions["naif"] = predictions["target"] * (1 + rng.uniform(0.1, 0.9, size=len(predictions)))
    first = bootstrap_gap(predictions, "naif", "lstm", seed=42, n_draws=50)
    second = bootstrap_gap(predictions, "naif", "lstm", seed=42, n_draws=50)
    assert first == second


def test_bootstrap_constant_errors_give_exact_gap_and_flip_sign():
    predictions = make_predictions()
    low, high = bootstrap_gap(predictions, "naif", "lstm", seed=0, n_draws=50)
    assert low == pytest.approx(0.3)
    assert high == pytest.approx(0.3)

    rev_low, rev_high = bootstrap_gap(predictions, "lstm", "naif", seed=0, n_draws=50)
    assert rev_low == pytest.approx(-0.3)
    assert rev_high == pytest.approx(-0.3)


def test_bootstrap_draws_whole_time_ids():
    # Deux actions aux erreurs fixes différentes, identiques à chaque time_id :
    # en tirant des time_id entiers, la composition ne change pas et l'écart reste constant.
    predictions = make_predictions()
    is_stock_3 = predictions["stock_id"] == 3
    predictions["naif"] = np.where(
        is_stock_3, predictions["target"] * 1.1, predictions["target"] * 1.7
    )
    low, high = bootstrap_gap(predictions, "naif", "lstm", seed=0, n_draws=50)
    assert low == pytest.approx(high)


def test_bootstrap_varying_errors_give_non_empty_interval():
    predictions = make_predictions()
    rng = np.random.default_rng(1)
    predictions["naif"] = predictions["target"] * (1 + rng.uniform(0.1, 0.9, size=len(predictions)))
    low, high = bootstrap_gap(predictions, "naif", "lstm", seed=0, n_draws=50)
    assert low < high
