"""Tests para `services._logistic_calibration`.

No tocamos SQLAlchemy/DB — la regresión es pura y se testea en aislamiento.
"""
import math
import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services._logistic_calibration import (  # noqa: E402
    LogisticModel,
    brier_score,
    log_loss,
    sigmoid,
    train_logistic,
)


# ---------------------------------------------------------------------------
# Sigmoid
# ---------------------------------------------------------------------------
def test_sigmoid_at_zero_is_half():
    assert math.isclose(sigmoid(0), 0.5)


def test_sigmoid_extremes_are_stable():
    assert sigmoid(1000) > 0.999
    assert sigmoid(-1000) < 0.001
    # No debería lanzar OverflowError en ningún caso.
    sigmoid(1e6)
    sigmoid(-1e6)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def test_train_recovers_positive_signal():
    """Genera datos sintéticos con dos features positivamente correlacionadas
    con y; los coeficientes deben ser positivos y la predicción razonable."""
    random.seed(0)
    X, y = [], []
    for _ in range(400):
        x1 = random.gauss(0, 1)
        x2 = random.gauss(0, 1)
        noise = random.gauss(0, 0.4)
        X.append([x1, x2])
        y.append(1 if x1 + x2 + noise > 0 else 0)
    model = train_logistic(X, y, ["x1", "x2"], max_iter=3000, learning_rate=0.1)
    assert model.coef[0] > 0
    assert model.coef[1] > 0
    assert model.predict_proba([1.0, 1.0]) > 0.75
    assert model.predict_proba([-1.0, -1.0]) < 0.25


def test_train_recovers_negative_signal():
    random.seed(0)
    X, y = [], []
    for _ in range(400):
        x = random.gauss(0, 1)
        noise = random.gauss(0, 0.4)
        X.append([x])
        y.append(1 if -x + noise > 0 else 0)
    model = train_logistic(X, y, ["x"], max_iter=3000)
    assert model.coef[0] < 0


def test_predict_proba_wrong_dim_raises():
    model = LogisticModel(coef=[1.0, 2.0], intercept=0.0,
                          feature_names=["a", "b"], n_samples_trained=1)
    with pytest.raises(ValueError):
        model.predict_proba([1.0])


def test_save_load_roundtrip(tmp_path):
    model = LogisticModel(coef=[0.5, -0.3], intercept=0.1,
                          feature_names=["a", "b"], n_samples_trained=100)
    p = tmp_path / "m.json"
    model.save(p)
    loaded = LogisticModel.load(p)
    assert loaded.coef == model.coef
    assert loaded.intercept == model.intercept
    assert loaded.feature_names == model.feature_names
    assert loaded.n_samples_trained == 100


def test_empty_input_raises():
    with pytest.raises(ValueError):
        train_logistic([], [], [])


def test_mismatched_x_y_lengths_raise():
    with pytest.raises(ValueError):
        train_logistic([[1.0], [2.0]], [1], ["a"])


def test_mismatched_feature_names_raise():
    with pytest.raises(ValueError):
        train_logistic([[1.0, 2.0]], [1], ["only_one"])


def test_constant_feature_does_not_break():
    """Una columna con varianza cero no debe causar división por cero."""
    random.seed(0)
    X = [[random.gauss(0, 1), 5.0] for _ in range(50)]
    y = [1 if x[0] > 0 else 0 for x in X]
    model = train_logistic(X, y, ["signal", "constant"], max_iter=1000)
    # Coef de la constante debería estar cerca de cero o al menos no NaN.
    assert math.isfinite(model.coef[1])
    assert math.isfinite(model.intercept)


def test_brier_zero_for_perfect_predictions():
    model = LogisticModel(coef=[100.0], intercept=0.0,
                          feature_names=["x"], n_samples_trained=1)
    X = [[1.0], [1.0], [-1.0], [-1.0]]
    y = [1, 1, 0, 0]
    bs = brier_score(model, X, y)
    assert bs < 1e-6


def test_log_loss_finite_at_extremes():
    """Aún con probabilidades cerca de 0 o 1, log-loss no debe ser inf."""
    model = LogisticModel(coef=[100.0], intercept=0.0,
                          feature_names=["x"], n_samples_trained=1)
    X = [[1.0], [-1.0]]
    y = [0, 1]  # predicciones equivocadas extremas
    ll = log_loss(model, X, y)
    assert math.isfinite(ll)
    assert ll > 0
