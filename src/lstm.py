"""Petit LSTM : normalisation, réseau et boucle d'entraînement."""

import copy

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def fit_scaler(x_train):
    """Calcule la moyenne et l'écart-type de chaque variable, sur le train uniquement."""
    logs = torch.log(x_train + 1e-5)
    return logs.mean(dim=(0, 1)), logs.std(dim=(0, 1))


def scale(x, scaler):
    """Normalise des séquences avec la moyenne et l'écart-type du train.

    Le log resserre les valeurs très étalées ; 1e-5 évite log(0).
    """
    mean, std = scaler
    return (torch.log(x + 1e-5) - mean) / std


class VolatilityLSTM(nn.Module):
    """Lit une séquence pas à pas et prévoit une volatilité.

    Entrée : (nombre de séquences, 60 pas, 2 variables). Sortie : (nombre de séquences,).
    """

    def __init__(self, n_features=2, hidden_size=32):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, 1)

    def forward(self, x):
        memory, _ = self.lstm(x)
        last_memory = memory[:, -1]  # la mémoire après le dernier pas résume la séquence
        return torch.exp(self.output(last_memory)).squeeze(1)  # exp : toujours positif


def rmspe_loss(y_pred, y_true):
    """La RMSPE de src/evaluate.py, écrite avec PyTorch pour calculer les gradients."""
    return torch.sqrt(torch.mean(((y_true - y_pred) / y_true) ** 2))


def train_lstm(model, train_loader, x_val, y_val, epochs, learning_rate):
    """Entraîne le modèle et garde les poids de sa meilleure époque.

    Entrée : train_loader donne des paquets (x_batch, y_batch) déjà mélangés ;
             x_val et y_val sont les données de validation complètes.
    À chaque époque : apprendre sur tous les paquets, puis mesurer rmspe_loss
    sur la validation, sans apprendre.
    Sortie : la liste des RMSPE de validation, un nombre (float) par époque.
    À la fin, model contient les poids de l'époque où cette RMSPE est la plus basse.
    """
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

   
    history = []
    record = float("inf")
    for epoch in range(epochs):
        model.train()
        
        for x_batch, y_batch in train_loader:
        #partie 1
            optimizer.zero_grad()
            prevision = model(x_batch)
            loss = rmspe_loss(prevision, y_batch)
            loss.backward()
            optimizer.step()
            
        #partie 2
        model.eval()
        with torch.no_grad():
            y_pred = model(x_val)
            loss = rmspe_loss(y_pred, y_val)
            history.append(loss.item())
            if loss < record:
                record = loss
                best_cop = copy.deepcopy(model.state_dict())
        
    model.load_state_dict(best_cop)
    return history


def fit_lstm(x_train, y_train, x_val, y_val, settings, seed):
    """Crée et entraîne un LSTM. La graine fixe les poids de départ et l'ordre des paquets."""
    torch.manual_seed(seed)
    model = VolatilityLSTM(hidden_size=settings["hidden_size"])
    train_loader = DataLoader(
        TensorDataset(x_train, y_train), batch_size=settings["batch_size"], shuffle=True
    )
    history = train_lstm(
        model, train_loader, x_val, y_val, settings["epochs"], settings["learning_rate"]
    )
    return model, history


def predict_lstm(model, x):
    """Prévoit sans apprendre."""
    model.eval()
    with torch.no_grad():
        return model(x)
