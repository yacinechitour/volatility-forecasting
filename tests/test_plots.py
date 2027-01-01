"""Les graphiques se dessinent sans erreur sur des données inventées."""

import matplotlib

matplotlib.use("Agg")  # pas de fenêtre pendant les tests

import matplotlib.pyplot as plt
import pandas as pd

from src.plots import plot_error_distribution, plot_predicted_vs_true, plot_rmspe_by_stock


def test_plots_return_a_figure():
    predictions = pd.DataFrame({
        "stock_id": [3, 3, 31, 31],
        "time_id": [5, 11, 5, 11],
        "target": [0.002, 0.004, 0.001, 0.003],
        "naif": [0.003, 0.004, 0.005, 0.002],
        "regression_lineaire": [0.002, 0.003, 0.002, 0.002],
        "lightgbm": [0.002, 0.004, 0.002, 0.003],
        "lstm_0": [0.002, 0.005, 0.002, 0.004],
    })
    assert isinstance(plot_rmspe_by_stock(predictions), plt.Figure)
    assert isinstance(plot_error_distribution(predictions), plt.Figure)
    assert isinstance(plot_predicted_vs_true(predictions, highlighted_stock=31), plt.Figure)
    plt.close("all")
