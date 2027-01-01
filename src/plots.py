"""Graphiques des erreurs. Chaque fonction reçoit le tableau des prévisions.

Colonnes attendues : stock_id, time_id, target, puis une colonne par modèle.
"""

import matplotlib.pyplot as plt
import numpy as np

from src.evaluate import rmspe

# Une couleur fixe par modèle, la même dans tous les graphiques.
COLORS = {"naif": "#257de0", "regression_lineaire": "#f47230", "lightgbm": "#00b894", "lstm_0": "#f2a600"}
LABELS = {"naif": "Naïf", "regression_lineaire": "Régression linéaire", "lightgbm": "LightGBM",
          "lstm_0": "LSTM (graine 0)"}
GREY = "#c9c9c9"
TEXT = "#666666"


def clean_axes(ax):
    """Style commun : pas de cadre, grille discrète derrière les données."""
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(which="both", length=0, colors=TEXT)


def plot_rmspe_by_stock(predictions):
    """RMSPE de chaque modèle, action par action."""
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    groups = predictions.groupby("stock_id")
    positions = np.arange(groups.ngroups)
    width = 0.8 / len(COLORS)

    for i, model in enumerate(COLORS):
        scores = [rmspe(group["target"], group[model]) for _, group in groups]
        offset = (i - (len(COLORS) - 1) / 2) * width
        ax.bar(positions + offset, scores, width * 0.92, color=COLORS[model], label=LABELS[model])

    ax.set_xticks(positions, list(groups.groups))
    ax.set_xlabel("Action (stock_id)", color=TEXT)
    ax.set_title("RMSPE par action (plus bas = mieux)", loc="left")
    ax.legend(frameon=False)
    clean_axes(ax)
    return fig


def plot_error_distribution(predictions):
    """Répartition des erreurs relatives : à gauche de 0, la prévision est trop basse."""
    fig, axes = plt.subplots(
        len(COLORS), 1, figsize=(9, 2.7 * len(COLORS)), sharex=True, sharey=True, layout="constrained"
    )
    bins = np.arange(-1, 2.01, 0.1)

    for ax, model in zip(axes, COLORS):
        errors = predictions[model] / predictions["target"] - 1
        # Les erreurs au-delà de +200 % sont regroupées dans la dernière barre.
        ax.hist(errors.clip(upper=1.99), bins=bins, color=COLORS[model], rwidth=0.92)
        ax.axvline(0, color=TEXT, linewidth=1.5, linestyle="--")
        ax.set_title(
            f"{LABELS[model]} : {100 * (errors < 0).mean():.0f} % de prévisions trop basses, "
            f"{(errors > 1).sum()} erreurs de plus de +100 %",
            loc="left",
        )
        ax.set_ylabel("Nombre de cas", color=TEXT)
        clean_axes(ax)

    axes[-1].set_xticks([-1, -0.5, 0, 0.5, 1, 1.5, 2],
                        ["-100 %", "-50 %", "0 %", "+50 %", "+100 %", "+150 %", "+200 %\net plus"])
    axes[-1].set_xlabel("Erreur relative : prévision / vraie valeur - 1", color=TEXT)
    return fig


def plot_predicted_vs_true(predictions, highlighted_stock):
    """Prévision contre vraie valeur, avec une action mise en couleur."""
    fig, axes = plt.subplots(
        1, len(COLORS), figsize=(4 * len(COLORS), 4.8), sharex=True, sharey=True, layout="constrained"
    )
    is_highlighted = predictions["stock_id"] == highlighted_stock
    others, stock = predictions[~is_highlighted], predictions[is_highlighted]
    limits = [predictions["target"].min(), predictions["target"].max()]

    for ax, model in zip(axes, COLORS):
        ax.scatter(others["target"], others[model], s=6, color=GREY, label="Autres actions")
        ax.scatter(stock["target"], stock[model], s=10, color=COLORS[model],
                   label=f"Action {highlighted_stock}")
        ax.plot(limits, limits, color=TEXT, linewidth=1.5, linestyle="--", label="Prévision parfaite")
        ax.set(xscale="log", yscale="log")
        ax.set_xlabel("Vraie volatilité (échelle log)", color=TEXT)
        ax.set_title(LABELS[model], loc="left")
        ax.legend(frameon=False, loc="upper left", markerscale=2)
        clean_axes(ax)

    axes[0].set_ylabel("Volatilité prévue (échelle log)", color=TEXT)
    return fig
