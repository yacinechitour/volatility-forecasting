"""Tests de src/lstm.py sur de petites données inventées."""

import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.evaluate import rmspe
from src.lstm import VolatilityLSTM, fit_lstm, fit_scaler, predict_lstm, rmspe_loss, scale, train_lstm


def make_data(n, seed):
    """Crée n séquences inventées dont la cible dépend des 10 derniers pas."""
    generator = torch.Generator().manual_seed(seed)
    x = torch.rand(n, 60, 2, generator=generator)
    y = 0.5 + x[:, -10:, 0].mean(dim=1)
    return x, y


def make_loader(x, y):
    """Découpe (x, y) en paquets mélangés de façon reproductible."""
    return DataLoader(
        TensorDataset(x, y),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(0),
    )


def make_model():
    """Construit un petit LSTM avec les mêmes poids de départ à chaque appel."""
    torch.manual_seed(0)
    return VolatilityLSTM(hidden_size=8)


# --- Normalisation ---

def test_scaler_uses_the_train_only():
    x_train, _ = make_data(40, seed=0)
    scaler = fit_scaler(x_train)
    scaled_train = scale(x_train, scaler)

    assert scaled_train.mean(dim=(0, 1)).tolist() == pytest.approx([0.0, 0.0], abs=1e-4)
    assert scaled_train.std(dim=(0, 1)).tolist() == pytest.approx([1.0, 1.0], abs=1e-4)

    # Le scaler du train ne recentre pas sur 0 un autre jeu de données.
    scaled_other = scale(x_train * 3, scaler)
    assert scaled_other.mean(dim=(0, 1)).tolist() != pytest.approx([0.0, 0.0], abs=1e-4)


# --- Réseau et perte ---

def test_model_gives_one_positive_value_per_sequence():
    x, _ = make_data(12, seed=0)
    model = make_model()
    with torch.no_grad():
        pred = model(x)
    assert pred.shape == (12,)
    assert (pred > 0).all()


def test_loss_matches_rmspe():
    y_pred = torch.tensor([1.3, 1.2])
    y_true = torch.tensor([1.0, 2.0])
    # PyTorch attend (prévu, vrai), alors que src.evaluate attend (vrai, prévu).
    assert rmspe_loss(y_pred, y_true).item() == pytest.approx(rmspe([1.0, 2.0], [1.3, 1.2]))


# --- Entraînement ---

def test_history_has_one_float_per_epoch():
    x_train, y_train = make_data(40, seed=0)
    x_val, y_val = make_data(20, seed=1)
    history = train_lstm(
        make_model(), make_loader(x_train, y_train), x_val, y_val, epochs=3, learning_rate=0.01
    )
    assert len(history) == 3
    assert all(isinstance(score, float) for score in history)


def test_training_reduces_the_error():
    x_train, y_train = make_data(200, seed=0)
    x_val, y_val = make_data(100, seed=1)
    model = make_model()

    with torch.no_grad():
        initial_rmspe = rmspe_loss(model(x_val), y_val).item()

    history = train_lstm(
        model, make_loader(x_train, y_train), x_val, y_val, epochs=8, learning_rate=0.01
    )
    assert history[-1] < 0.8 * initial_rmspe


def test_model_keeps_its_best_epoch():
    x_train, y_train = make_data(200, seed=0)
    x_val, y_val = make_data(100, seed=1)
    model = make_model()

    # Taux d'apprentissage trop grand : l'erreur rebondit, la dernière époque n'est pas la meilleure.
    history = train_lstm(
        model, make_loader(x_train, y_train), x_val, y_val, epochs=8, learning_rate=0.3
    )
    assert history[-1] > min(history)

    with torch.no_grad():
        final_rmspe = rmspe_loss(model(x_val), y_val).item()
    assert final_rmspe == pytest.approx(min(history), rel=1e-4)


def test_validation_data_is_not_used_for_learning():
    x_train, y_train = make_data(40, seed=0)
    x_val, y_val = make_data(20, seed=1)

    # Sur 1 seule époque, changer la cible de validation ne doit pas changer les poids.
    model_a = make_model()
    train_lstm(model_a, make_loader(x_train, y_train), x_val, y_val, epochs=1, learning_rate=0.01)

    model_b = make_model()
    train_lstm(model_b, make_loader(x_train, y_train), x_val, y_val * 2, epochs=1, learning_rate=0.01)

    for param_a, param_b in zip(model_a.parameters(), model_b.parameters()):
        assert torch.equal(param_a, param_b)


def test_same_seed_gives_same_history():
    x_train, y_train = make_data(40, seed=0)
    x_val, y_val = make_data(20, seed=1)

    first = train_lstm(
        make_model(), make_loader(x_train, y_train), x_val, y_val, epochs=3, learning_rate=0.01
    )
    second = train_lstm(
        make_model(), make_loader(x_train, y_train), x_val, y_val, epochs=3, learning_rate=0.01
    )
    assert first == second


def test_seed_controls_the_result():
    x_train, y_train = make_data(100, seed=0)
    x_val, y_val = make_data(20, seed=1)
    settings = {"hidden_size": 8, "epochs": 2, "batch_size": 32, "learning_rate": 0.01}

    def predict(seed):
        model, _ = fit_lstm(x_train, y_train, x_val, y_val, settings, seed)
        return predict_lstm(model, x_val)

    assert torch.equal(predict(0), predict(0))
    assert not torch.equal(predict(0), predict(1))
