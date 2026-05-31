"""Tests para el resolver corregido.

Bug original: si el max(outcomePrices) < 0.98, el mercado se descartaba como
"sin ganador" aunque estuviera cerrado/resolved. Eso enviaba muchos LOSS al
estado VOID e inflaba el win rate. Estos tests fijan el comportamiento nuevo.

Importamos desde el módulo puro `services._resolver_utils` para no arrastrar
SQLAlchemy en la suite de unit tests.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services._resolver_utils import pick_winning_outcome  # noqa: E402


def _market(prices, *, closed=False, uma_status="", archived=False):
    return {
        "outcomes": ["Yes", "No"],
        "outcomePrices": [str(p) for p in prices],
        "closed": closed,
        "archived": archived,
        "umaResolutionStatus": uma_status,
    }


def test_clean_99_winner_still_works():
    """Mercado claro y cerrado → devuelve ganador (sin regresión)."""
    assert pick_winning_outcome(_market([0.99, 0.01], closed=True)) == "Yes"


def test_lower_threshold_accepts_92_when_closed():
    """Mercado cerrado con 0.92 ya NO se descarta (era el bug)."""
    assert pick_winning_outcome(_market([0.92, 0.08], closed=True)) == "Yes"


def test_lower_threshold_accepts_85_when_resolved_via_uma():
    """umaResolutionStatus=resolved es autoridad suficiente."""
    assert pick_winning_outcome(_market([0.85, 0.15], uma_status="resolved")) == "Yes"


def test_open_market_still_requires_098():
    """Si el mercado NO está cerrado todavía, exigimos precio alto.
    Esto evita falsos positivos en mercados todavía vivos."""
    assert pick_winning_outcome(_market([0.85, 0.15], closed=False)) is None
    assert pick_winning_outcome(_market([0.98, 0.02], closed=False)) == "Yes"


def test_below_minimum_when_authoritative_is_none():
    """Mercado cerrado pero realmente sin ganador claro (precio < 0.80) → None."""
    assert pick_winning_outcome(_market([0.55, 0.45], closed=True)) is None


def test_archived_treated_as_authoritative():
    assert pick_winning_outcome(_market([0.88, 0.12], archived=True)) == "Yes"


def test_threshold_configurable_via_env(monkeypatch):
    """RESULT_TRACKER_MIN_WINNER_PRICE permite endurecer el filtro si hay dudas."""
    monkeypatch.setenv("RESULT_TRACKER_MIN_WINNER_PRICE", "0.92")
    assert pick_winning_outcome(_market([0.88, 0.12], closed=True)) is None
    assert pick_winning_outcome(_market([0.93, 0.07], closed=True)) == "Yes"


def test_outcomes_as_json_string():
    """Polymarket a veces devuelve listas como strings JSON; debe parsearlo."""
    market = {
        "outcomes": '["Yes","No"]',
        "outcomePrices": '["0.91","0.09"]',
        "closed": True,
        "umaResolutionStatus": "resolved",
    }
    assert pick_winning_outcome(market) == "Yes"


def test_mismatched_outcomes_and_prices_is_none():
    market = {
        "outcomes": ["Yes", "No"],
        "outcomePrices": ["0.99"],
        "closed": True,
    }
    assert pick_winning_outcome(market) is None
