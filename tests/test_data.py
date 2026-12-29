"""Tests de src/data.py sur de petites données inventées (pas besoin de Kaggle)."""

import pandas as pd
import pytest

from src.data import check_data, draw_stocks, find_book_problems, load_config, read_stock_ids


def make_book():
    """Mini-carnet sans anomalie : 2 time_id, 2 mises à jour chacun."""
    return pd.DataFrame({
        "time_id": [5, 5, 11, 11],
        "seconds_in_bucket": [0, 3, 0, 599],
        "bid_price1": [1.00, 1.01, 1.00, 1.02],
        "ask_price1": [1.02, 1.03, 1.02, 1.04],
        "bid_price2": [0.99, 1.00, 0.99, 1.01],
        "ask_price2": [1.03, 1.04, 1.03, 1.05],
        "bid_size1": [10, 20, 30, 40],
        "ask_size1": [10, 20, 30, 40],
        "bid_size2": [10, 20, 30, 40],
        "ask_size2": [10, 20, 30, 40],
    })


def make_dataset(folder, book):
    """Écrit un mini-jeu de données (1 action) avec la même structure que Kaggle."""
    targets = pd.DataFrame({"stock_id": [0, 0], "time_id": [5, 11], "target": [0.001, 0.002]})
    targets.to_csv(folder / "train.csv", index=False)
    book_dir = folder / "book_train.parquet" / "stock_id=0"
    book_dir.mkdir(parents=True)
    book.to_parquet(book_dir / "part.parquet")
    return {"raw_dir": str(folder), "seed": 42, "n_stocks": 1, "stocks": [0]}


# --- Tirage des actions ---

def test_same_seed_gives_same_stocks():
    assert draw_stocks(range(100), n=10, seed=42) == draw_stocks(range(100), n=10, seed=42)


def test_order_of_ids_does_not_matter():
    assert draw_stocks([3, 1, 2, 0], n=2, seed=42) == draw_stocks([0, 1, 2, 3], n=2, seed=42)


def test_stocks_are_distinct_and_exist():
    ids = [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22]
    stocks = draw_stocks(ids, n=10, seed=42)
    assert len(set(stocks)) == 10
    assert set(stocks) <= set(ids)


def test_config_has_the_right_number_of_distinct_stocks():
    config = load_config("configs/config.yaml")
    assert len(config["stocks"]) == config["n_stocks"] == 10
    assert len(set(config["stocks"])) == 10


# --- Lecture ---

def test_missing_data_gives_a_clear_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        read_stock_ids(tmp_path)


# --- Anomalies du carnet ---

def test_clean_book_has_no_problem():
    assert sum(find_book_problems(make_book()).values()) == 0


@pytest.mark.parametrize("column, bad_value, problem", [
    ("bid_price1", None, "valeurs manquantes"),
    ("bid_price2", 0.0, "prix <= 0"),
    ("ask_size1", 0, "volumes <= 0"),
    ("ask_price1", 0.5, "ask < bid"),
    ("seconds_in_bucket", 600, "secondes hors 0-599"),
    ("seconds_in_bucket", 0, "doublons (time_id, seconde)"),
])
def test_problem_is_detected(column, bad_value, problem):
    book = make_book()
    book.loc[1, column] = bad_value
    assert find_book_problems(book)[problem] == 1


def test_time_id_not_starting_at_zero_is_detected():
    book = make_book()
    book.loc[0, "seconds_in_bucket"] = 2
    assert find_book_problems(book)["time_id sans seconde 0"] == 1


# --- Rapport complet ---

def test_report_on_clean_data(tmp_path):
    report = check_data(make_dataset(tmp_path, make_book()))
    assert "Aucune anomalie" in report


def test_report_signals_target_without_book(tmp_path):
    book = make_book()
    report = check_data(make_dataset(tmp_path, book[book["time_id"] == 5]))
    assert "cibles sans carnet : 1" in report
    assert "Aucune anomalie" not in report
