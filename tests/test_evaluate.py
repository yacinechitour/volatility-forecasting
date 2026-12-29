"""Tests de src/evaluate.py."""

import numpy as np
import pytest

from src.evaluate import rmspe


def test_perfect_prediction_gives_zero():
    assert rmspe([0.01, 0.02], [0.01, 0.02]) == pytest.approx(0.0)


def test_known_value():
    # Erreurs relatives de 30 % et 40 % : racine de (0.09 + 0.16) / 2
    assert rmspe([1.0, 2.0], [1.3, 1.2]) == pytest.approx(np.sqrt(0.125))


def test_error_is_relative_to_the_true_value():
    # Même écart de 1, mais il compte plus quand la vraie valeur est petite.
    assert rmspe([2.0], [3.0]) > rmspe([10.0], [11.0])
