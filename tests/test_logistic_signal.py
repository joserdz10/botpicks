"""Tests del módulo logistic_signal.

Importamos `_features_from_payload` y `should_emit` directamente. Los
imports de DB están detrás de un lazy-load dentro de `train_from_db`, así
que estos tests no necesitan stubear nada.
"""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def test_features_from_payload_basic():
    from services.logistic_signal import FEATURE_NAMES, _features_from_payload

    payload = {
        "top_wallets_count": 8,
        "consensus_percentage": 80.0,
        "avg_price": 0.65,
        "traders": [
            {"wallet": "0x1", "size": 100.0, "estimated_roi": 15.0},
            {"wallet": "0x2", "size": 200.0, "estimated_roi": 25.0},
        ],
    }
    feats = _features_from_payload(payload)
    assert len(feats) == len(FEATURE_NAMES)
    # consensus_pct (index 1) debe ser 0.80
    assert feats[1] == pytest.approx(0.80)
    # implied_prob (index 4) debe ser 0.65
    assert feats[4] == pytest.approx(0.65)
    # Sin lookup → wallets_with_history_frac = 0
    assert feats[5] == 0.0
    # Sin lookup → history_avg_winrate = 0.5 (neutral)
    assert feats[6] == pytest.approx(0.5)


def test_features_with_history_lookup():
    from services.logistic_signal import _features_from_payload

    payload = {
        "top_wallets_count": 2,
        "consensus_percentage": 70,
        "avg_price": 0.65,
        "traders": [
            {"wallet": "0xA", "size": 100, "estimated_roi": 10},
            {"wallet": "0xB", "size": 100, "estimated_roi": 10},
        ],
    }
    lookup = lambda w: {"0xa": 0.7}.get(w.lower())
    feats = _features_from_payload(payload, historical_winrate_lookup=lookup)
    # Solo 1 de 2 wallets tiene historial → frac = 0.5
    assert feats[5] == pytest.approx(0.5)
    assert feats[6] == pytest.approx(0.7)


def test_features_empty_traders():
    from services.logistic_signal import _features_from_payload

    feats = _features_from_payload({"top_wallets_count": 0, "consensus_percentage": 0,
                                     "avg_price": 0.5, "traders": []})
    # n_traders se clampea a 1 → log10(2) ≈ 0.301
    assert feats[0] == pytest.approx(0.30103, abs=1e-4)
    assert feats[4] == pytest.approx(0.5)


def test_should_emit_off_by_default(monkeypatch):
    """Sin la env LOGISTIC_SIGNAL_ENABLED, should_emit siempre devuelve False."""
    from services.logistic_signal import should_emit

    monkeypatch.delenv("LOGISTIC_SIGNAL_ENABLED", raising=False)
    assert should_emit({"avg_price": 0.65, "traders": []}) is False


def test_should_emit_requires_model(monkeypatch, tmp_path):
    """Con la env activada pero sin modelo entrenado, no debe emitir."""
    from services import logistic_signal as ls

    monkeypatch.setenv("LOGISTIC_SIGNAL_ENABLED", "true")
    monkeypatch.setattr(ls, "DEFAULT_MODEL_PATH", tmp_path / "missing.json")
    ls._LOADED_MODEL = None
    ls._LOADED_PATH = None
    assert ls.should_emit({"avg_price": 0.65, "traders": []}) is False


def test_should_emit_with_model_and_edge(monkeypatch, tmp_path):
    """Con env on, modelo cargado y edge > threshold → emite."""
    from services import logistic_signal as ls
    from services._logistic_calibration import LogisticModel

    fake_model = LogisticModel(
        coef=[0.0] * len(ls.FEATURE_NAMES),
        intercept=1.3863,  # sigmoid(1.3863) ≈ 0.80
        feature_names=list(ls.FEATURE_NAMES),
        n_samples_trained=100,
    )
    model_path = tmp_path / "m.json"
    fake_model.save(model_path)

    monkeypatch.setenv("LOGISTIC_SIGNAL_ENABLED", "true")
    monkeypatch.setenv("LOGISTIC_EDGE_THRESHOLD", "0.03")
    monkeypatch.setattr(ls, "DEFAULT_MODEL_PATH", model_path)
    ls._LOADED_MODEL = None
    ls._LOADED_PATH = None

    # Mercado a 0.65 → edge ≈ 0.15 > 0.03 → emite.
    assert ls.should_emit({"avg_price": 0.65, "traders": []}) is True
    # Mercado a 0.79 → edge ≈ 0.01 < 0.03 → NO emite.
    assert ls.should_emit({"avg_price": 0.79, "traders": []}) is False
