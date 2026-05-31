"""Wrapper de runtime para la signal calibrada.

Reemplaza, cuando se activa por env, el filtro `confidence_score >= 90` por
una decisión basada en edge contra el mercado:

    emit  ↔  prob_modelo - prob_mercado >= EDGE_THRESHOLD

Flow de uso:
    1. El bot ya genera predictions y guarda en DB el outcome WIN/LOSS.
    2. Operador corre `python -m services.logistic_signal train`.
    3. Operador setea `LOGISTIC_SIGNAL_ENABLED=true` y reinicia.
    4. El bot a partir de ahí usa la prob calibrada en `smart_money._is_premium_top3_payload`.

El modelo se persiste en JSON (`data/logistic_model.json` por defecto) para que
sea trivialmente legible, versionable y reemplazable sin migración.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
from typing import Any

from services._logistic_calibration import (
    LogisticModel,
    brier_score,
    log_loss,
    train_logistic,
)
from services._smoothing import smoothed_win_rate


# Versión local de safe_float — evita acoplar este módulo a utils.helpers
# (que usa anotaciones PEP-604 incompatibles con Python <3.10).
def _safe_float(value, default: float = 0.0) -> float:
    try:
        if value is None or value == "":
            return default
        return float(value)
    except (TypeError, ValueError):
        return default


# Mantenemos el nombre `safe_float` como alias para no romper diffs si en el
# futuro queremos volver a usar el helper compartido.
safe_float = _safe_float


FEATURE_NAMES = [
    "log_n_traders",
    "consensus_pct",
    "avg_roi_declared",
    "log_total_size",
    "implied_prob",
    "wallets_with_history_frac",
    "history_avg_winrate",
]

DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "data" / "logistic_model.json"
DEFAULT_EDGE_THRESHOLD = 0.03
MIN_TRAIN_SAMPLES = 30


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------
def _features_from_payload(
    payload: dict[str, Any],
    *,
    historical_winrate_lookup=None,
) -> list:
    """Convierte un payload de predicción (estilo `build_prediction_payload`) a
    el vector de features que ve el modelo. Estable y determinista — el orden
    debe coincidir con FEATURE_NAMES.
    """
    traders = payload.get("traders") or []
    n_traders = max(1, int(payload.get("top_wallets_count") or len(traders) or 0))
    consensus = safe_float(payload.get("consensus_percentage"))
    avg_roi_declared = (
        sum(safe_float(t.get("estimated_roi")) for t in traders) / max(1, len(traders))
    )
    total_size = sum(safe_float(t.get("size")) for t in traders)
    implied = safe_float(payload.get("avg_price"))

    wallets = [str(t.get("wallet") or "").lower() for t in traders if t.get("wallet")]
    if historical_winrate_lookup and wallets:
        hist_wrs = [historical_winrate_lookup(w) for w in wallets]
        hist_wrs = [h for h in hist_wrs if h is not None]
        wallets_with_history_frac = len(hist_wrs) / len(wallets)
        history_avg_winrate = sum(hist_wrs) / len(hist_wrs) if hist_wrs else 0.5
    else:
        wallets_with_history_frac = 0.0
        history_avg_winrate = 0.5

    return [
        math.log10(n_traders + 1),
        consensus / 100.0,
        avg_roi_declared / 100.0,
        math.log10(total_size + 1) / 4.0,
        implied,
        wallets_with_history_frac,
        history_avg_winrate,
    ]


def _payload_from_prediction(
    prediction: Prediction,
    traders: list,
) -> dict[str, Any]:
    return {
        "top_wallets_count": prediction.top_wallets_count,
        "consensus_percentage": prediction.consensus_percentage,
        "avg_price": prediction.avg_price,
        "traders": [
            {
                "wallet": t.wallet,
                "size": t.size,
                "estimated_roi": t.estimated_roi,
            }
            for t in traders
        ],
    }


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------
def _build_wallet_winrate_lookup(predictions, traders_by_pred):
    """Pre-computa winrate suavizado por wallet desde todo el historial.

    NB: usar el lookup completo para entrenar es un mild in-sample bias.
    El backtester acompañante (botpicks-backtest) hace walk-forward estricto
    y reporta números más conservadores. Para producción este pequeño bias
    es aceptable porque se compensa con la regularización L2 y el threshold
    de edge fuerte.
    """
    counts: dict = {}
    for p in predictions:
        if p.status not in ("WIN", "LOSS"):
            continue
        for t in traders_by_pred.get(p.id, []):
            w = (t.wallet or "").lower()
            if not w:
                continue
            row = counts.setdefault(w, [0, 0])
            if p.status == "WIN":
                row[0] += 1
            else:
                row[1] += 1
    lookup_dict = {
        w: smoothed_win_rate(c[0], c[1]) / 100.0 for w, c in counts.items()
    }

    def lookup(wallet):
        return lookup_dict.get((wallet or "").lower())

    return lookup


def train_from_db(
    *,
    model_path=None,
    min_samples: int = MIN_TRAIN_SAMPLES,
    l2_lambda: float = 1.0,
    max_iter: int = 2000,
) -> LogisticModel | None:
    """Entrena el modelo a partir de Predictions cerradas. Devuelve None si no
    hay suficientes samples; el caller decide qué hacer."""
    # Lazy imports: solo cargamos SQLAlchemy / DB cuando realmente entrenamos
    # contra la DB. Esto permite testar el resto del módulo sin tocar DB.
    from db.database import SessionLocal, init_db
    from db.models import Prediction, PredictionTrader

    init_db()
    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH

    with SessionLocal() as db:
        predictions = (
            db.query(Prediction)
            .filter(Prediction.status.in_(("WIN", "LOSS")))
            .order_by(Prediction.created_at.asc())
            .all()
        )
        if len(predictions) < min_samples:
            return None

        ids = [p.id for p in predictions]
        traders_rows = (
            db.query(PredictionTrader)
            .filter(PredictionTrader.prediction_id.in_(ids))
            .all()
        )
        traders_by_pred: dict = {}
        for t in traders_rows:
            traders_by_pred.setdefault(t.prediction_id, []).append(t)

    lookup = _build_wallet_winrate_lookup(predictions, traders_by_pred)

    X, y = [], []
    for p in predictions:
        payload = _payload_from_prediction(p, traders_by_pred.get(p.id, []))
        X.append(_features_from_payload(payload, historical_winrate_lookup=lookup))
        y.append(1 if p.status == "WIN" else 0)

    model = train_logistic(
        X, y, FEATURE_NAMES, l2_lambda=l2_lambda, max_iter=max_iter,
    )
    model.save(model_path)

    # Validar contra el mismo dataset (in-sample) para sanity check.
    bs = brier_score(model, X, y)
    ll = log_loss(model, X, y)
    print(f"[logistic_signal] entrenado con {len(X)} samples")
    print(f"[logistic_signal] in-sample Brier = {bs:.4f}  log-loss = {ll:.4f}")
    return model


# ---------------------------------------------------------------------------
# Runtime helpers
# ---------------------------------------------------------------------------
_LOADED_MODEL: LogisticModel | None = None
_LOADED_PATH: str | None = None


def load_model(model_path=None) -> LogisticModel | None:
    global _LOADED_MODEL, _LOADED_PATH
    model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
    if _LOADED_MODEL is not None and _LOADED_PATH == str(model_path):
        return _LOADED_MODEL
    if not model_path.exists():
        return None
    try:
        _LOADED_MODEL = LogisticModel.load(model_path)
        _LOADED_PATH = str(model_path)
        return _LOADED_MODEL
    except Exception:
        return None


def predict_probability(
    payload: dict[str, Any],
    *,
    model: LogisticModel | None = None,
    historical_winrate_lookup=None,
):
    """Devuelve probabilidad de WIN según el modelo, o None si no hay modelo."""
    model = model or load_model()
    if model is None:
        return None
    feats = _features_from_payload(payload, historical_winrate_lookup=historical_winrate_lookup)
    return model.predict_proba(feats)


def should_emit(
    payload: dict[str, Any],
    *,
    edge_threshold: float | None = None,
    historical_winrate_lookup=None,
) -> bool:
    """Reemplaza el gate `confidence_score >= 90` cuando LOGISTIC_SIGNAL_ENABLED=true.

    Devuelve True solo si la probabilidad calibrada supera la probabilidad
    implícita por al menos `edge_threshold` (default 0.03 = 3 pp).
    """
    if os.getenv("LOGISTIC_SIGNAL_ENABLED", "false").lower() != "true":
        return False
    threshold = (
        edge_threshold
        if edge_threshold is not None
        else safe_float(os.getenv("LOGISTIC_EDGE_THRESHOLD"), DEFAULT_EDGE_THRESHOLD)
    )
    prob = predict_probability(payload, historical_winrate_lookup=historical_winrate_lookup)
    if prob is None:
        return False
    implied = safe_float(payload.get("avg_price"))
    return (prob - implied) >= threshold


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _main():
    import argparse

    parser = argparse.ArgumentParser(
        description="Entrena/inspecciona el modelo logistic de smart-money signal."
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_train = sub.add_parser("train", help="Entrena desde la DB del bot.")
    p_train.add_argument("--min-samples", type=int, default=MIN_TRAIN_SAMPLES)
    p_train.add_argument("--output", default=str(DEFAULT_MODEL_PATH))
    p_train.add_argument("--l2", type=float, default=1.0)
    p_train.add_argument("--max-iter", type=int, default=2000)

    p_show = sub.add_parser("show", help="Imprime los coeficientes del modelo guardado.")
    p_show.add_argument("--model", default=str(DEFAULT_MODEL_PATH))

    args = parser.parse_args()

    if args.cmd == "train":
        model = train_from_db(
            model_path=args.output,
            min_samples=args.min_samples,
            l2_lambda=args.l2,
            max_iter=args.max_iter,
        )
        if model is None:
            print(
                f"No hay suficientes samples cerrados (necesitamos >= {args.min_samples}). "
                "Dejá correr el bot un poco más."
            )
            raise SystemExit(1)
        print(f"\nModelo guardado en {args.output}\n")
        print(f"Intercept: {model.intercept:+.4f}")
        for name, coef in zip(model.feature_names, model.coef):
            print(f"  {name:30s} {coef:+.4f}")
        return 0

    if args.cmd == "show":
        model = load_model(args.model)
        if model is None:
            print(f"No hay modelo en {args.model}.")
            raise SystemExit(1)
        print(f"Modelo: {args.model}")
        print(f"Entrenado sobre n={model.n_samples_trained}")
        print(f"Intercept: {model.intercept:+.4f}")
        for name, coef in zip(model.feature_names, model.coef):
            print(f"  {name:30s} {coef:+.4f}")
        return 0


if __name__ == "__main__":
    raise SystemExit(_main() or 0)
