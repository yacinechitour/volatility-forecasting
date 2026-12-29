"""Commande unique du projet : python main.py"""

from pathlib import Path

import pandas as pd

from src.data import check_data, load_config
from src.evaluate import rmspe
from src.features import FEATURE_COLUMNS, build_dataset
from src.models import apply_floor, fit_linear, predict_naive
from src.split import split_time_ids


def main():
    config = load_config("configs/config.yaml")
    results_dir = Path(config["results_dir"])
    results_dir.mkdir(exist_ok=True)

    # 1. Vérifier les données
    report = check_data(config)
    (results_dir / "data_check.txt").write_text(report, encoding="utf-8")
    print(report)

    # 2. Calculer les variables, puis découper par time_id
    data = build_dataset(config["raw_dir"], config["stocks"])
    train_ids, val_ids, _ = split_time_ids(
        data["time_id"], config["val_fraction"], config["test_fraction"], config["seed"]
    )  # le test est mis de côté jusqu'à l'étape finale
    train = data[data["time_id"].isin(train_ids)]
    val = data[data["time_id"].isin(val_ids)]
    print(f"Lignes : {len(train)} train, {len(val)} validation")

    # 3. Prévoir et mesurer l'erreur sur la validation
    predictions = {
        "naif": predict_naive(val),
        "regression_lineaire": fit_linear(train).predict(val[FEATURE_COLUMNS]),
    }
    # Même plancher pour tous : une volatilité ne peut pas être négative
    predictions = {name: apply_floor(pred, train) for name, pred in predictions.items()}

    # Prévisions détaillées pour les graphiques. Elles contiennent la cible de Kaggle :
    # elles vont donc dans data/, qui est ignoré par Git.
    processed_dir = Path(config["processed_dir"])
    processed_dir.mkdir(exist_ok=True)
    val[["stock_id", "time_id", "target"]].assign(**predictions).to_csv(
        processed_dir / "predictions_validation.csv", index=False
    )

    scores = pd.DataFrame(
        [{"modele": name, "rmspe_validation": rmspe(val["target"], pred)}
         for name, pred in predictions.items()]
    )
    scores.to_csv(results_dir / "scores_validation.csv", index=False, float_format="%.4f")
    print(scores.to_string(index=False, float_format="%.4f"))


if __name__ == "__main__":
    main()
