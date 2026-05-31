"""Tests para el suavizado Beta-Binomial en wallet_performance.

Bug original: una wallet 2-0 (100 % win rate aparente) recibía la misma
confianza que una 20-7 (74 %), porque ambas se mostraban como '100' y '74'
con sample-size factor menor. El prior corrige el sesgo de muestras chicas.
"""
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from services._smoothing import smoothed_win_rate as _smoothed_win_rate  # noqa: E402


def test_zero_zero_is_neutral_50():
    """Sin información, el prior empuja al 50 %."""
    assert math.isclose(_smoothed_win_rate(0, 0), 50.0)


def test_two_zero_no_longer_100():
    """El bug clásico: 2-0 NO debe valer 100 % de winrate."""
    wr = _smoothed_win_rate(2, 0)
    # Con prior α=β=2: (2+2)/(2+2+2) = 4/6 ≈ 66.7
    assert 60 < wr < 70


def test_twenty_seven_keeps_most_signal():
    """Con muestra grande el suavizado casi no mueve la aguja."""
    raw = 20 / 27 * 100  # 74.07
    smoothed = _smoothed_win_rate(20, 7)
    # (20+2)/(27+4) = 22/31 ≈ 70.97
    assert raw > smoothed > 65
    # El suavizado nunca degrada por debajo del valor crudo en más del
    # equivalente a 4 picks ficticios.
    assert raw - smoothed < 5


def test_smoothing_is_monotonic_in_wins():
    """Más wins → mayor winrate suavizado (mismas losses)."""
    assert _smoothed_win_rate(5, 3) > _smoothed_win_rate(4, 3) > _smoothed_win_rate(3, 3)


def test_smoothing_is_monotonic_in_losses():
    """Más losses → menor winrate suavizado (mismos wins)."""
    assert _smoothed_win_rate(5, 1) > _smoothed_win_rate(5, 3) > _smoothed_win_rate(5, 6)


def test_extreme_streak_capped_by_prior():
    """100-0 (perfecto) no llega a 100 %; queda ~98 % por el prior."""
    wr = _smoothed_win_rate(100, 0)
    assert 95 < wr < 99
