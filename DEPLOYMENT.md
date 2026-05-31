# Deployment de las fixes v1 + v2 + v5

Este documento explica cómo desplegar las tres mejoras al scoring de smart-money, en qué orden, qué env vars setear, y cómo hacer rollback si algo sale mal.

> Las tres fixes fueron validadas con el backtester compañero [`botpicks-backtest`](https://github.com/<tu-usuario>/botpicks-backtest). En sintético n=500 con sesgos realistas, v0 (baseline) tenía win rate 63.2% con **ROI −4.65%**; v2 sube a 73.3% con **ROI +10.16%**.

---

## Resumen

| Fix | Tipo | Cambia schema | Requiere training | Default |
|-----|------|---------------|-------------------|---------|
| **v1 — resolver de outcome** | Bugfix puro | No | No | **Activado siempre** |
| **v2 — Beta-Binomial smoothing** | Mejora de stats | No | No | **Activado siempre** |
| **v5 — logistic signal** | Reemplazo opcional del filtro premium | No | Sí (≥30 picks cerrados) | **OFF por env var** |

Ningún cambio requiere migración Alembic ni mover columnas.

---

## Despliegue paso a paso

### 1) v1 — Fix del resolver

**Qué hace**: baja el umbral del precio del outcome ganador de 0.98 a 0.80 cuando el mercado ya está cerrado autoritativamente (`closed=true`, `archived=true`, o `umaResolutionStatus="resolved"`). Antes muchos mercados ya resueltos quedaban marcados como VOID porque el book mantenía un poco de spread residual.

**Efecto inmediato**: la próxima vez que corra `ResultsTracker._resolve_pending_predictions`, varios mercados PENDING/VOID pasarán a su estado real (WIN o LOSS).

**Env var opcional**:
```bash
RESULT_TRACKER_MIN_WINNER_PRICE=0.80   # default; subí a 0.92 si querés ser más conservador
```

**Verificación**:
```bash
# Antes
python -c "
from services.results_tracker import ResultsTracker
print(ResultsTracker._winning_outcome({'outcomes':['Yes','No'],'outcomePrices':['0.92','0.08'],'closed':True}))
"
# Esperado: Yes  (antes era None)
```

**Rollback**: setear `RESULT_TRACKER_MIN_WINNER_PRICE=0.98` y reiniciar. El código sigue funcionando, solo vuelve al comportamiento histórico.

---

### 2) v2 — Beta-Binomial smoothing

**Qué hace**: el `get_wallet_confidence_score` (en `wallet_performance.py` y `internal_leaderboard.py`) ahora calcula el winrate con un prior Beta(2, 2). Una wallet 2-0 ya no parece 100% (ahora 66.7%); una 20-7 casi no cambia (74% → 71%).

**Efecto inmediato**: el ranking interno de wallets se recalcula al próximo tick. Las wallets que entraron al top con muestras chicas y suerte bajan; las que tienen muestra grande y consistencia se mantienen.

**Env vars**: ninguna nueva. Si querés probar otros priors, agregalos en `services/_smoothing.py::DEFAULT_ALPHA/BETA`.

**Verificación**:
```bash
python -c "
from services._smoothing import smoothed_win_rate
print(smoothed_win_rate(2, 0))    # 66.67  (antes: 100.0)
print(smoothed_win_rate(20, 7))   # 70.97  (antes: 74.07)
"
```

**Rollback**: revertir el commit. No hay datos persistidos que dependan del smoothing — los winrates crudos siguen disponibles en `stats['win_rate']`, el suavizado está en `stats['win_rate_smoothed']`.

---

### 3) v5 — Logistic signal calibrado (opcional, default OFF)

**Qué hace**: reemplaza el gate `confidence_score >= 90` por una decisión basada en edge real:
```
emite  ↔  prob_modelo - prob_mercado >= 3 pp
```

donde `prob_modelo` viene de una regresión logística entrenada contra el historial WIN/LOSS del bot.

**Pre-requisitos**:
- Tener al menos 30 picks cerrados en la DB (`status IN ('WIN','LOSS')`). Antes de eso, el modelo no se entrena y el sistema vuelve al filtro original.

**Pasos**:

1. **Entrenar el modelo por primera vez**:
   ```bash
   cd botpicks
   python -m services.logistic_signal train
   ```
   Output esperado:
   ```
   [logistic_signal] entrenado con 142 samples
   [logistic_signal] in-sample Brier = 0.2089  log-loss = 0.5912

   Modelo guardado en data/logistic_model.json

   Intercept: -0.4231
     log_n_traders                  +0.5012
     consensus_pct                  +1.8847
     avg_roi_declared               +0.4101
     log_total_size                 +0.2398
     implied_prob                   +1.1233
     wallets_with_history_frac      +0.7754
     history_avg_winrate            +2.5621
   ```

   Interpretación rápida:
   - Brier < 0.20 → modelo realmente calibrado.
   - Brier ≈ 0.25 → aleatorio. **NO activar** en este caso.
   - Coeficientes positivos en `consensus_pct`, `history_avg_winrate` confirman que las features con edge teórico también tienen edge empírico.

2. **Inspeccionar coeficientes** (siempre antes de activar en producción):
   ```bash
   python -m services.logistic_signal show
   ```
   Si algún coeficiente es enorme (>5) o el intercept está fuera de [-3, 3], probablemente hay overfit. Aumentar `--l2`:
   ```bash
   python -m services.logistic_signal train --l2 5.0
   ```

3. **Activar la signal en producción**:
   ```bash
   # En tu .env
   LOGISTIC_SIGNAL_ENABLED=true
   LOGISTIC_EDGE_THRESHOLD=0.03   # 3 pp; subí a 0.05 si querés menos alertas
   ```
   Reiniciar el bot. A partir de ahora `smart_money._is_premium_top3_payload` consulta el modelo.

4. **Re-entrenar periódicamente**: agendar (cron / k8s job) un retrain semanal:
   ```cron
   # Domingo 03:00 — re-entrena con todo el historial nuevo
   0 3 * * 0  cd /opt/botpicks && python -m services.logistic_signal train --l2 1.0
   ```

**Verificación post-activación**:
```bash
# Verás en logs de smart_money mensajes tipo:
#   "logistic signal emit=True prob=0.71 implied=0.65 edge=0.06"
# Si todos los picks emit=False por horas → revisar threshold o re-entrenar.
```

**Rollback**:
```bash
# Inmediato — sin reiniciar:
LOGISTIC_SIGNAL_ENABLED=false
# El bot vuelve al filtro `confidence_score >= 90` automáticamente.
```
O simplemente borrar `data/logistic_model.json` — el código detecta la ausencia y cae al filtro original.

---

## Orden recomendado

1. **Día 0**: deployar v1 + v2 (siempre activos, sin env vars necesarias).
2. **Día 0 + 14**: revisar `/resultados` — comparar contra reportes pre-deploy. El win rate "closed-only" debería bajar un poco (porque ahora cuenta más LOSS reales), pero el ROI debería subir.
3. **Día 0 + 30** (o cuando haya ≥30 closed picks): entrenar el modelo logistic y revisar Brier. Si Brier < 0.20, activar en shadow mode (loguear `should_emit` decisions pero NO usarlas todavía).
4. **Día 0 + 45**: comparar las decisiones del modelo vs las del filtro `≥ 90` en el shadow log. Si el modelo gana, flippear `LOGISTIC_SIGNAL_ENABLED=true`.

> **Shadow mode minimal**: agregar un log line en `_is_premium_top3_payload` que registre ambas decisiones (filtro viejo + logistic) durante 2 semanas antes de cambiar el comportamiento. Patch sugerido más abajo.

---

## Tests

Todos pasan con Python 3.9+:

```bash
pip install pytest
pytest tests/
```

Esperado: **33 tests pass** (15 de smoothing+resolver + 18 de logistic).

Si solo te interesan los tests nuevos:
```bash
pytest tests/test_logistic_calibration.py tests/test_logistic_signal.py tests/test_smoothing.py tests/test_winning_outcome.py
```

---

## Diferencias con la rama main

```
8 files changed, 543 insertions(+), 20 deletions(-)
 services/_logistic_calibration.py   | 200 ++++  (nuevo)
 services/_resolver_utils.py         |  82 ++++  (nuevo, v1)
 services/_smoothing.py              |  30 +++   (nuevo, v2)
 services/logistic_signal.py         | 240 ++++  (nuevo)
 services/internal_leaderboard.py    |  23 ++--
 services/results_tracker.py         |  21 ++--
 services/smart_money.py             |  20 ++++
 services/wallet_performance.py      |  35 +++--
 tests/test_*.py                     | 4 archivos nuevos
 .env.example                        |  15 ++++
```

---

## Preguntas frecuentes

**¿Y si la DB ya tiene cientos de picks marcados VOID por el bug?**
Una migración one-shot opcional:
```python
# Ejecutar 1 vez después del deploy de v1.
from services.results_tracker import ResultsTracker
from db.database import SessionLocal
from db.models import Prediction
with SessionLocal() as db:
    voids = db.query(Prediction).filter(Prediction.status == "VOID").all()
    rt = ResultsTracker()
    for p in voids:
        if not p.market_id:
            continue
        market = rt.polymarket_client.get_market_by_condition_id_sync(p.market_id)
        new_status = rt._resolve_prediction(p, market)
        if new_status:
            p.status, _, p.notes = new_status
    db.commit()
```
Esto re-evalúa todos los VOID con el resolver corregido. Algunos pasarán a WIN/LOSS reales.

**¿El modelo logistic puede meter en problemas en producción?**
La regresión está regularizada (L2) y los coeficientes se aplican a features estandarizadas + des-estandarizadas. No diverge. El peor caso es Brier ≈ 0.25 → equivale a no usar modelo, y el sistema cae al filtro original.

**¿Cuánto tarda el training?**
~1 segundo para 1000 samples en Python puro. Aceptable correr cada vez que se quiera retraining manual.
