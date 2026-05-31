"""Regresión logística calibrada — implementación pura en Python.

Diseño:
  - Sin numpy, sin scikit-learn. El bot upstream no gana dependencias nuevas
    de ML solo por esto.
  - Gradient descent batch con regularización L2.
  - Estandarización interna de features (mean / std) y des-estandarización al
    final, así el modelo final acepta features en su escala natural.
  - Serialización a JSON simple — los pesos viven en un archivo legible y
    versionable.

No es de alta dimensión: con 5-10 features y ~10⁴ samples corre en segundos
en Python puro. Para datasets más grandes hay que considerar agregar numpy.
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path


# ---------------------------------------------------------------------------
# Sigmoid numéricamente estable
# ---------------------------------------------------------------------------
def sigmoid(z: float) -> float:
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    # z negativo → evitar overflow de exp(-z) cuando z es muy negativo
    ez = math.exp(z)
    return ez / (1.0 + ez)


# ---------------------------------------------------------------------------
# Modelo
# ---------------------------------------------------------------------------
@dataclass
class LogisticModel:
    """Pesos finales en la escala NATURAL de las features de entrada."""

    coef: list             # list[float]
    intercept: float
    feature_names: list    # list[str]
    n_samples_trained: int

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "LogisticModel":
        return cls(
            coef=list(data["coef"]),
            intercept=float(data["intercept"]),
            feature_names=list(data["feature_names"]),
            n_samples_trained=int(data.get("n_samples_trained", 0)),
        )

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path) -> "LogisticModel":
        with open(path) as f:
            return cls.from_dict(json.load(f))

    def predict_proba(self, features) -> float:
        """features: lista en el mismo orden que feature_names."""
        if len(features) != len(self.coef):
            raise ValueError(
                f"features tienen {len(features)} elementos; el modelo espera {len(self.coef)}"
            )
        z = self.intercept + sum(c * f for c, f in zip(self.coef, features))
        return sigmoid(z)


# ---------------------------------------------------------------------------
# Entrenamiento
# ---------------------------------------------------------------------------
def train_logistic(
    X,
    y,
    feature_names,
    *,
    learning_rate: float = 0.1,
    l2_lambda: float = 1.0,
    max_iter: int = 2000,
    tolerance: float = 1e-6,
) -> LogisticModel:
    """Logistic regression con gradient descent batch + L2.

    Estandariza internamente (mean/std) y des-estandariza al final para que
    el modelo guardado acepte features en su escala natural.
    """
    if not X or not y:
        raise ValueError("training data vacío")
    if len(X) != len(y):
        raise ValueError(f"X tiene {len(X)} samples pero y tiene {len(y)}")
    n = len(X)
    d = len(X[0])
    if len(feature_names) != d:
        raise ValueError(
            f"feature_names ({len(feature_names)}) no coincide con dimensión de X ({d})"
        )
    # Verificar consistencia de dimensiones
    for i, xi in enumerate(X):
        if len(xi) != d:
            raise ValueError(f"X[{i}] tiene {len(xi)} features (esperaba {d})")

    # ---- Estandarizar features ----
    means = [sum(xi[j] for xi in X) / n for j in range(d)]
    stds = []
    for j in range(d):
        var = sum((xi[j] - means[j]) ** 2 for xi in X) / max(n - 1, 1)
        stds.append(math.sqrt(var) if var > 1e-12 else 1.0)
    Xs = [[(xi[j] - means[j]) / stds[j] for j in range(d)] for xi in X]

    coef = [0.0] * d
    intercept = 0.0
    prev_loss = float("inf")

    for _ in range(max_iter):
        loss = 0.0
        grad_coef = [0.0] * d
        grad_int = 0.0

        for xi, yi in zip(Xs, y):
            z = intercept + sum(coef[j] * xi[j] for j in range(d))
            p = sigmoid(z)
            # Cross-entropy con clipping para evitar log(0)
            eps = 1e-12
            loss += -(yi * math.log(p + eps) + (1 - yi) * math.log(1 - p + eps))
            err = p - yi
            grad_int += err
            for j in range(d):
                grad_coef[j] += err * xi[j]

        # Normalizar + L2 (intercept NO se regulariza por convención)
        loss = loss / n + 0.5 * l2_lambda * sum(c * c for c in coef) / n
        grad_int /= n
        for j in range(d):
            grad_coef[j] = grad_coef[j] / n + l2_lambda * coef[j] / n

        # Actualización
        intercept -= learning_rate * grad_int
        for j in range(d):
            coef[j] -= learning_rate * grad_coef[j]

        if abs(prev_loss - loss) < tolerance:
            break
        prev_loss = loss

    # ---- Des-estandarizar coeficientes ----
    # Si x_s = (x - μ)/σ y z = b + Σ w_s · x_s, entonces:
    #   z = b - Σ (w_s · μ/σ) + Σ (w_s/σ) · x
    # → coef_natural[j] = w_s[j]/σ[j]
    # → intercept_natural = b - Σ (w_s[j] · μ[j]/σ[j])
    natural_coef = [coef[j] / stds[j] for j in range(d)]
    natural_intercept = intercept - sum(coef[j] * means[j] / stds[j] for j in range(d))

    return LogisticModel(
        coef=natural_coef,
        intercept=natural_intercept,
        feature_names=list(feature_names),
        n_samples_trained=n,
    )


# ---------------------------------------------------------------------------
# Métricas (útiles para validar entrenamientos sin agregar deps)
# ---------------------------------------------------------------------------
def brier_score(model: LogisticModel, X, y) -> float:
    """Promedio de (p - y)² — proper scoring rule. 0 = perfecto, 0.25 = aleatorio."""
    n = len(X)
    if n == 0:
        return float("nan")
    total = 0.0
    for xi, yi in zip(X, y):
        p = model.predict_proba(xi)
        total += (p - yi) ** 2
    return total / n


def log_loss(model: LogisticModel, X, y) -> float:
    """Cross-entropy media. Menor = mejor."""
    n = len(X)
    if n == 0:
        return float("nan")
    eps = 1e-12
    total = 0.0
    for xi, yi in zip(X, y):
        p = model.predict_proba(xi)
        total += -(yi * math.log(p + eps) + (1 - yi) * math.log(1 - p + eps))
    return total / n
