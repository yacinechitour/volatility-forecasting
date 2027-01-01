"""Commande unique du projet : python main.py"""

from pathlib import Path

import pandas as pd
import torch

from src.analysis import (
    bootstrap_gap, measure_models, median_error, scores_by_level, scores_by_stock, share_too_low
)
from src.data import check_data, load_config
from src.evaluate import rmspe
from src.features import FEATURE_COLUMNS, build_dataset, build_sequences
from src.lstm import fit_lstm, fit_scaler, predict_lstm, scale
from src.models import apply_floor, fit_lightgbm, fit_linear, predict_naive
from src.plots import plot_predicted_vs_true, plot_rmspe_by_stock
from src.split import split_time_ids


def tune_lightgbm(train, val, config):
    """Essaie chaque num_leaves de la config et garde le meilleur sur la validation."""
    trials = []
    for num_leaves in config["lightgbm_num_leaves"]:
        model = fit_lightgbm(train, val, num_leaves, config["seed"])
        pred = apply_floor(model.predict(val[FEATURE_COLUMNS]), train)
        trials.append({
            "num_leaves": num_leaves,
            "nombre_arbres": model.best_iteration_,
            "rmspe_validation": rmspe(val["target"], pred),
            "model": model,
        })
    trials = pd.DataFrame(trials)
    best_model = trials.loc[trials["rmspe_validation"].idxmin(), "model"]
    return best_model, trials.drop(columns="model")


def train_lstms(x_train, y_train, x_val, y_val, settings):
    """Entraîne un LSTM par graine, sur des séquences et des cibles déjà normalisées."""
    lstms, histories = {}, {}
    for seed in settings["seeds"]:
        lstms[seed], histories[seed] = fit_lstm(x_train, y_train, x_val, y_val, settings, seed)
        print(f"LSTM graine {seed} : entraînement terminé")
    epochs = range(1, settings["epochs"] + 1)
    return lstms, pd.DataFrame(histories, index=epochs).rename_axis("epoque")


def save_table(table, path, index=False):
    """Enregistre un tableau dans results/ et l'affiche."""
    table.to_csv(path, index=index, float_format="%.4f")
    print(f"\n{path}\n{table.to_string(index=index, float_format='%.4f')}")


def main():
    config = load_config("configs/config.yaml")
    results_dir, processed_dir = Path(config["results_dir"]), Path(config["processed_dir"])
    results_dir.mkdir(exist_ok=True)
    processed_dir.mkdir(exist_ok=True)

    # 1. Vérifier les données
    report = check_data(config)
    (results_dir / "data_check.txt").write_text(report, encoding="utf-8")
    print(report)

    # 2. Calculer les variables et les séquences, puis découper par time_id
    data = build_dataset(config["raw_dir"], config["stocks"])
    sequences = torch.from_numpy(build_sequences(config["raw_dir"], data))
    train_ids, val_ids, test_ids = split_time_ids(
        data["time_id"], config["val_fraction"], config["test_fraction"], config["seed"]
    )

    def select(time_ids):
        """Garde les lignes et les séquences de ces time_id."""
        rows = data["time_id"].isin(time_ids).to_numpy()
        return data[rows], sequences[torch.tensor(rows)]

    train, x_train = select(train_ids)
    val, x_val = select(val_ids)
    print(f"Lignes : {len(train)} train, {len(val)} validation")

    # 3. Entraîner les modèles simples. LightGBM est réglé sur la validation.
    linear = fit_linear(train)
    lightgbm, trials = tune_lightgbm(train, val, config)
    save_table(trials, results_dir / "reglage_lightgbm.csv")

    # 4. Entraîner le LSTM. Normalisation calculée sur le train uniquement.
    scaler = fit_scaler(x_train)
    target_mean = train["target"].mean()

    def to_tensor(target):
        return torch.tensor((target / target_mean).to_numpy(), dtype=torch.float32)

    lstms, history = train_lstms(
        scale(x_train, scaler), to_tensor(train["target"]),
        scale(x_val, scaler), to_tensor(val["target"]), config["lstm"],
    )
    history.to_csv(results_dir / "lstm_historique.csv", float_format="%.4f")

    def predict_all(rows, x):
        """Prévisions de tous les modèles, avec le même plancher pour tous."""
        predictions = {
            "naif": predict_naive(rows),
            "regression_lineaire": linear.predict(rows[FEATURE_COLUMNS]),
            "lightgbm": lightgbm.predict(rows[FEATURE_COLUMNS]),
        }
        for seed, lstm in lstms.items():
            predictions[f"lstm_{seed}"] = predict_lstm(lstm, scale(x, scaler)).numpy() * target_mean
        predictions = {name: apply_floor(pred, train) for name, pred in predictions.items()}
        return rows[["stock_id", "time_id", "target"]].assign(**predictions)

    # 5. Évaluer. Tous les réglages sont figés : c'est le seul endroit où le test est utilisé.
    val_predictions = predict_all(val, x_val)
    test_predictions = predict_all(*select(test_ids))
    # Ces tableaux contiennent la cible de Kaggle : ils vont dans data/, ignoré par Git.
    val_predictions.to_csv(processed_dir / "predictions_validation.csv", index=False)
    test_predictions.to_csv(processed_dir / "predictions_test.csv", index=False)

    save_table(pd.DataFrame({
        "rmspe_validation": measure_models(val_predictions),
        "rmspe_test": measure_models(test_predictions),
        "erreur_mediane_test": measure_models(test_predictions, median_error),
        "part_trop_basse_test": measure_models(test_predictions, share_too_low),
    }).rename_axis("modele"), results_dir / "scores.csv", index=True)

    save_table(pd.DataFrame([{
        "graine": seed,
        "rmspe_validation": rmspe(val["target"], val_predictions[f"lstm_{seed}"]),
        "rmspe_test": rmspe(test_predictions["target"], test_predictions[f"lstm_{seed}"]),
    } for seed in lstms]), results_dir / "lstm_graines.csv")

    # 6. Analyser les erreurs sur le test
    save_table(scores_by_stock(test_predictions), results_dir / "erreurs_par_action.csv", index=True)
    save_table(scores_by_level(test_predictions), results_dir / "erreurs_par_niveau.csv", index=True)
    gaps = []
    for reference in ["regression_lineaire", "lightgbm"]:
        low, high = bootstrap_gap(test_predictions, reference, "lstm", config["seed"])
        gaps.append({"compare_au_lstm": reference, "ecart_bas": low, "ecart_haut": high})
    save_table(pd.DataFrame(gaps), results_dir / "ecarts_avec_lstm.csv")

    plot_rmspe_by_stock(test_predictions).savefig(results_dir / "rmspe_par_action.png", dpi=150)
    plot_predicted_vs_true(test_predictions, config["highlighted_stock"]).savefig(
        results_dir / "prevision_et_realite.png", dpi=150
    )


if __name__ == "__main__":
    main()
