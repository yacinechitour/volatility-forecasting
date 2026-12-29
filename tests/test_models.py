"""Tests de make_features (src/features.py) et de src/models.py sur des données inventées."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from src.evaluate import rmspe
from src.features import FEATURE_COLUMNS, make_features
from src.models import apply_floor, fit_lightgbm, fit_linear, predict_naive


def make_book():
    """Mini-carnet avec deux time_id (5 et 11) et cinq secondes chacun."""
    seconds = [0, 200, 350, 500, 599]
    # Volumes bid/ask égaux : le WAP vaut exactement le prix milieu p.
    p = np.concatenate([
        np.exp([0.0, 0.03, -0.01, 0.02, 0.02]),
        np.ones(5),
    ])
    return pd.DataFrame({
        "time_id": [5] * 5 + [11] * 5,
        "seconds_in_bucket": seconds * 2,
        "bid_price1": p * 0.99,
        "ask_price1": p * 1.01,
        "bid_size1": 10,
        "ask_size1": 10,
    })


def make_train():
    """Jeu d'entraînement synthétique de 50 lignes avec une relation linéaire exacte."""
    rng = np.random.default_rng(0)
    vol_600 = rng.uniform(0.001, 0.01, size=50)
    vol_300 = rng.uniform(0.001, 0.01, size=50)
    vol_150 = rng.uniform(0.001, 0.01, size=50)
    spread_mean = rng.uniform(0.001, 0.01, size=50)
    target = 0.001 + 0.5 * vol_600 + 0.3 * vol_150
    return pd.DataFrame({
        "vol_600": vol_600,
        "vol_300": vol_300,
        "vol_150": vol_150,
        "spread_mean": spread_mean,
        "target": target,
    })


# --- Variables (make_features) ---

def test_features_have_one_row_per_time_id():
    features = make_features(make_book())
    assert list(features["time_id"]) == [5, 11]
    assert set(features.columns) == {"time_id"} | set(FEATURE_COLUMNS)


def test_vol_600_uses_the_whole_window():
    features = make_features(make_book()).set_index("time_id")
    expected = np.sqrt(0.03**2 + 0.04**2 + 0.03**2)
    assert features.loc[5, "vol_600"] == pytest.approx(expected)


def test_vol_300_uses_only_the_last_300_seconds():
    # Lignes aux secondes 350, 500 et 599 : un seul écart de log-prix de 0.03.
    features = make_features(make_book()).set_index("time_id")
    assert features.loc[5, "vol_300"] == pytest.approx(0.03)


def test_vol_150_uses_only_the_last_150_seconds():
    # Lignes aux secondes 500 et 599 : le prix est identique, volatilité nulle.
    features = make_features(make_book()).set_index("time_id")
    assert features.loc[5, "vol_150"] == pytest.approx(0.0)


def test_constant_price_gives_zero_volatility():
    features = make_features(make_book()).set_index("time_id")
    for col in ["vol_600", "vol_300", "vol_150"]:
        assert features.loc[11, col] == pytest.approx(0.0)


def test_spread_is_relative():
    features = make_features(make_book()).set_index("time_id")
    expected = 1.01 / 0.99 - 1
    assert features.loc[5, "spread_mean"] == pytest.approx(expected)
    assert features.loc[11, "spread_mean"] == pytest.approx(expected)


# --- Modèle naïf ---

def test_naive_returns_vol_600():
    train = make_train()
    pred = predict_naive(train)
    assert np.asarray(pred) == pytest.approx(train["vol_600"].to_numpy())


# --- Régression linéaire ---

def test_linear_recovers_a_linear_relation():
    train = make_train()
    pred = fit_linear(train).predict(train[FEATURE_COLUMNS])
    assert pred == pytest.approx(train["target"].to_numpy())


def test_linear_beats_unweighted_on_train_rmspe():
    train = make_train()
    rng = np.random.default_rng(1)
    noise = 0.3 * rng.uniform(-1, 1, size=len(train))
    train["target"] = train["target"] * (1 + noise)

    weighted = fit_linear(train)
    unweighted = LinearRegression().fit(train[FEATURE_COLUMNS], train["target"])

    weighted_rmspe = rmspe(train["target"], weighted.predict(train[FEATURE_COLUMNS]))
    unweighted_rmspe = rmspe(train["target"], unweighted.predict(train[FEATURE_COLUMNS]))
    assert weighted_rmspe <= unweighted_rmspe + 1e-9


def test_linear_ignores_other_columns():
    train = make_train()
    train_extra = train.copy()
    train_extra["stock_id"] = 7
    train_extra["time_id"] = range(len(train))

    pred_base = fit_linear(train).predict(train[FEATURE_COLUMNS])
    pred_extra = fit_linear(train_extra).predict(train[FEATURE_COLUMNS])
    assert pred_extra == pytest.approx(pred_base)


# --- Plancher ---

def test_floor_raises_only_too_small_predictions():
    train = pd.DataFrame({"target": [0.003, 0.001, 0.002]})
    result = apply_floor([-0.5, 0.0, 0.001, 0.004], train)
    assert list(result) == pytest.approx([0.001, 0.001, 0.001, 0.004])


# --- LightGBM ---

def make_step_data(seed, n=600):
    """La cible saute de 0.002 à 0.006 selon vol_600 : une droite ne peut pas la suivre."""
    rng = np.random.default_rng(seed)
    data = pd.DataFrame(rng.uniform(0.001, 0.01, size=(n, 4)), columns=FEATURE_COLUMNS)
    data["target"] = np.where(data["vol_600"] > 0.005, 0.006, 0.002)
    return data


def test_lightgbm_learns_a_step_better_than_a_line():
    train, val = make_step_data(seed=0), make_step_data(seed=1)
    lightgbm = fit_lightgbm(train, val, num_leaves=7, seed=42)
    lightgbm_rmspe = rmspe(val["target"], lightgbm.predict(val[FEATURE_COLUMNS]))
    linear_rmspe = rmspe(val["target"], fit_linear(train).predict(val[FEATURE_COLUMNS]))
    assert lightgbm_rmspe < 0.1 < linear_rmspe


def test_lightgbm_same_seed_gives_same_predictions():
    train, val = make_step_data(seed=0), make_step_data(seed=1)
    first = fit_lightgbm(train, val, num_leaves=7, seed=42).predict(val[FEATURE_COLUMNS])
    second = fit_lightgbm(train, val, num_leaves=7, seed=42).predict(val[FEATURE_COLUMNS])
    assert list(first) == list(second)


def test_lightgbm_stops_before_the_maximum_number_of_trees():
    # Cible sans lien avec les variables : ajouter des arbres n'aide pas la validation.
    rng = np.random.default_rng(0)
    train, val = make_step_data(seed=0), make_step_data(seed=1)
    train["target"] = rng.uniform(0.002, 0.006, size=len(train))
    val["target"] = rng.uniform(0.002, 0.006, size=len(val))
    model = fit_lightgbm(train, val, num_leaves=7, seed=42)
    assert model.best_iteration_ < 100
