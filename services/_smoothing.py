"""Smoothing helpers — puros, sin dependencias.

Vivos en módulo aparte para que se puedan importar (y testar) sin cargar
SQLAlchemy ni ningún módulo de DB.
"""

# Prior Beta-Binomial. α = β = 2 equivale a 4 picks ficticios al 50/50.
# Una wallet 2-0 ya no parece 100 %, y una 20-7 (74 %) se sigue viendo
# claramente mejor que una 2-0 (50 % → 66 % con prior, vs 74 % real).
DEFAULT_ALPHA = 2.0
DEFAULT_BETA = 2.0


def smoothed_win_rate(
    wins: int,
    losses: int,
    *,
    alpha: float = DEFAULT_ALPHA,
    beta: float = DEFAULT_BETA,
) -> float:
    """Win rate suavizado por prior Beta. Devuelve % (0..100).

    Ejemplos:
      smoothed_win_rate(0, 0)   → 50.0   (sin información)
      smoothed_win_rate(2, 0)   → 66.7   (era 100 antes)
      smoothed_win_rate(20, 7)  → 70.97  (era 74.07 antes)
      smoothed_win_rate(100, 0) → 98.0   (cap por prior)
    """
    closed = wins + losses
    return (wins + alpha) / (closed + alpha + beta) * 100.0
