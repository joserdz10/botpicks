"""Helpers puros para determinar el outcome ganador de un mercado Polymarket.

Aislados del resto del módulo `results_tracker` para poder testarlos sin
arrastrar SQLAlchemy ni ningún side effect de DB.
"""
from __future__ import annotations

import os
from typing import Any


# Cuando el mercado YA está autoritativamente cerrado, aceptamos un ganador
# con precio >= 0.80 (bajado desde 0.98 del bug original). Para mercados
# todavía vivos/proposed mantenemos 0.98 para evitar falsos positivos.
DEFAULT_MIN_WINNER_PRICE = 0.80
NON_AUTHORITATIVE_MIN_WINNER_PRICE = 0.98


def _safe_float(x: Any, default: float = -1.0) -> float:
    try:
        if x is None or x == "":
            return default
        return float(x)
    except (TypeError, ValueError):
        return default


def _parse_list(raw: Any) -> list:
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        import json
        try:
            v = json.loads(raw)
            return v if isinstance(v, list) else []
        except json.JSONDecodeError:
            return []
    return []


def is_market_authoritative(market: dict[str, Any]) -> bool:
    """True cuando Polymarket ya considera el mercado terminado.

    Esto es la señal primaria para confiar en outcomePrices aunque no estén
    exactamente en 1.00 / 0.00.
    """
    return (
        bool(market.get("closed"))
        or bool(market.get("archived"))
        or str(market.get("umaResolutionStatus") or "").lower() == "resolved"
    )


def min_winner_price_for(market: dict[str, Any]) -> float:
    """Umbral mínimo del precio del ganador, según si el mercado es autoritativo."""
    if is_market_authoritative(market):
        return _safe_float(
            os.getenv("RESULT_TRACKER_MIN_WINNER_PRICE"),
            DEFAULT_MIN_WINNER_PRICE,
        )
    return NON_AUTHORITATIVE_MIN_WINNER_PRICE


def pick_winning_outcome(market: dict[str, Any]) -> str | None:
    """Versión corregida del resolver. Devuelve el label del outcome ganador o None.

    Reglas:
      1. Necesita listas `outcomes` y `outcomePrices` de igual largo y no vacías.
      2. El precio máximo del libro tiene que estar por encima del umbral
         (0.80 si autoritativo, 0.98 si no).
      3. Devuelve el outcome correspondiente al precio máximo.
    """
    outcomes = _parse_list(market.get("outcomes"))
    prices = _parse_list(market.get("outcomePrices") or market.get("outcome_prices"))
    if not outcomes or len(outcomes) != len(prices):
        return None

    numeric_prices = [_safe_float(p) for p in prices]
    max_price = max(numeric_prices)
    if max_price < min_winner_price_for(market):
        return None
    return str(outcomes[numeric_prices.index(max_price)])
