import asyncio
import logging
from datetime import datetime
from typing import Any

from sqlalchemy import func

from db.database import SessionLocal, init_db
from db.models import Prediction, PredictionTrader
from services.market_interpreter import OVER_UNDER
from services.polymarket import PolymarketClient
from utils.helpers import parse_json_value, safe_float

logger = logging.getLogger(__name__)

SPORT_ORDER = ["mlb", "lmb", "nba", "nfl", "soccer", "fifa_world_cup", "tennis"]
SPORT_LABELS = {
    "mlb": "MLB",
    "lmb": "LMB",
    "nba": "NBA",
    "nfl": "NFL",
    "soccer": "Soccer",
    "fifa_world_cup": "FIFA World Cup",
    "fifa": "FIFA World Cup",
    "tennis": "Tennis",
}


class ResultsTracker:
    """Persiste picks informativos y actualiza resultados cuando Polymarket resuelve mercados."""

    def __init__(self, polymarket_client: PolymarketClient | None = None) -> None:
        init_db()
        self.polymarket_client = polymarket_client or PolymarketClient()

    async def save_prediction(self, prediction_data: dict[str, Any]) -> int | None:
        return await asyncio.to_thread(self._save_prediction_sync, prediction_data)

    def _save_prediction_sync(self, prediction_data: dict[str, Any]) -> int | None:
        if not prediction_data or not prediction_data.get("pick_side"):
            return None

        try:
            with SessionLocal() as db:
                today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
                existing = (
                    db.query(Prediction)
                    .filter(Prediction.market_id == str(prediction_data.get("market_id") or ""))
                    .filter(Prediction.pick_side == (prediction_data.get("pick_side") or ""))
                    .filter(Prediction.created_at >= today_start)
                    .first()
                )
                if existing:
                    existing.consensus_percentage = safe_float(prediction_data.get("consensus_percentage"))
                    existing.smart_money_score = safe_float(prediction_data.get("smart_money_score"))
                    existing.top_wallets_count = int(prediction_data.get("top_wallets_count") or 0)
                    existing.avg_price = prediction_data.get("avg_price")
                    existing.market_type = prediction_data.get("market_type") or "UNKNOWN"
                    existing.total_line = prediction_data.get("total_line")
                    existing.pick_direction = prediction_data.get("pick_direction")
                    existing.notes = prediction_data.get("notes")
                    self._replace_prediction_traders(db, existing, prediction_data.get("traders") or [])
                    db.commit()
                    self._save_internal_trader_picks(existing.id, prediction_data)
                    self._refresh_wallet_stats()
                    return existing.id

                prediction = Prediction(
                    sport=prediction_data.get("sport"),
                    game_name=prediction_data.get("game_name") or "Mercado sin nombre",
                    market_id=str(prediction_data.get("market_id") or ""),
                    event_id=str(prediction_data.get("event_id") or ""),
                    pick_side=prediction_data.get("pick_side") or "",
                    pick_label=prediction_data.get("pick_label") or prediction_data.get("pick_side") or "",
                    dominant_outcome=prediction_data.get("dominant_outcome")
                    or prediction_data.get("pick_side")
                    or "",
                    market_type=prediction_data.get("market_type") or "UNKNOWN",
                    total_line=prediction_data.get("total_line"),
                    pick_direction=prediction_data.get("pick_direction"),
                    consensus_percentage=safe_float(prediction_data.get("consensus_percentage")),
                    smart_money_score=safe_float(prediction_data.get("smart_money_score")),
                    top_wallets_count=int(prediction_data.get("top_wallets_count") or 0),
                    avg_price=prediction_data.get("avg_price"),
                    status="PENDING",
                    notes=prediction_data.get("notes"),
                )
                db.add(prediction)
                db.commit()
                db.refresh(prediction)
                self._replace_prediction_traders(db, prediction, prediction_data.get("traders") or [])
                db.commit()
                self._save_internal_trader_picks(prediction.id, prediction_data)
                self._refresh_wallet_stats()
                return prediction.id
        except Exception:
            logger.exception("No se pudo guardar prediction")
            return None

    async def save_top3_predictions(self, opportunities: list[dict[str, Any]]) -> list[int]:
        ids = []
        for opportunity in opportunities:
            prediction_payload = dict(opportunity)
            prediction_payload["source"] = "TOP_3_DAILY"
            prediction_id = await self.save_prediction(prediction_payload)
            if prediction_id:
                ids.append(prediction_id)
        return ids

    async def get_trader_results_summary(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_trader_results_summary_sync)

    def _get_trader_results_summary_sync(self) -> dict[str, Any]:
        with SessionLocal() as db:
            rows = (
                db.query(PredictionTrader, Prediction)
                .join(Prediction, PredictionTrader.prediction_id == Prediction.id)
                .order_by(Prediction.created_at.desc())
                .all()
            )

        grouped: dict[str, dict[str, Any]] = {}
        seen_trader_signals: set[tuple[str, str, str, str]] = set()
        seen_cost_rows: set[tuple[str, str, str, str, str, float, float]] = set()
        for trader_row, prediction in rows:
            wallet_key = trader_row.wallet or trader_row.trader_name or "desconocido"
            item = grouped.setdefault(
                wallet_key,
                {
                    "trader_name": trader_row.trader_name or "Sin nombre",
                    "wallet": trader_row.wallet,
                    "signals": 0,
                    "wins": 0,
                    "losses": 0,
                    "pending": 0,
                    "voids": 0,
                    "estimated_cost": 0.0,
                    "last_picks": [],
                },
            )
            date_key = prediction.created_at.date().isoformat() if prediction.created_at else ""
            signal_key = (wallet_key, prediction.market_id or "", prediction.pick_side or "", date_key)
            is_new_signal_for_trader = signal_key not in seen_trader_signals
            if is_new_signal_for_trader:
                seen_trader_signals.add(signal_key)
                item["signals"] += 1
                if prediction.status == "WIN":
                    item["wins"] += 1
                elif prediction.status == "LOSS":
                    item["losses"] += 1
                elif prediction.status == "PENDING":
                    item["pending"] += 1
                elif prediction.status == "VOID":
                    item["voids"] += 1

            cost_key = (
                wallet_key,
                prediction.market_id or "",
                prediction.pick_side or "",
                date_key,
                trader_row.pick_side or "",
                round(safe_float(trader_row.size), 2),
                round(safe_float(trader_row.avg_price), 4),
            )
            if cost_key not in seen_cost_rows:
                seen_cost_rows.add(cost_key)
                item["estimated_cost"] += safe_float(trader_row.estimated_cost)

            if is_new_signal_for_trader and len(item["last_picks"]) < 3:
                item["last_picks"].append(
                    {
                        "status": prediction.status,
                        "pick_label": prediction.pick_label,
                        "game_name": prediction.game_name,
                        "sport": prediction.sport,
                    }
                )

        traders = sorted(
            grouped.values(),
            key=lambda item: (item["wins"], item["signals"], item["estimated_cost"]),
            reverse=True,
        )
        return {"traders": traders}

    async def update_prediction_results(self) -> int:
        return await asyncio.to_thread(self._update_prediction_results_sync)

    def _update_prediction_results_sync(self) -> int:
        updated = 0
        with SessionLocal() as db:
            pending_predictions = (
                db.query(Prediction).filter(Prediction.status == "PENDING").order_by(Prediction.created_at.asc()).all()
            )

            for prediction in pending_predictions:
                if not prediction.market_id:
                    continue

                market = self.polymarket_client.get_market_by_id_sync(prediction.market_id)
                result = self._resolve_prediction(prediction, market)
                if not result:
                    continue

                status, final_result, notes = result
                prediction.status = status
                prediction.final_result = final_result
                prediction.notes = notes
                prediction.resolved_at = datetime.utcnow()
                prediction.profit_loss_estimated = self._estimated_profit_loss(
                    status=status,
                    avg_price=prediction.avg_price,
                )
                self._update_internal_trader_picks_for_market(prediction.market_id, market)
                updated += 1

            db.commit()
        self._refresh_wallet_stats()
        self._refresh_internal_leaderboard()
        return updated

    async def get_results_summary(self) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_results_summary_sync)

    def _get_results_summary_sync(self) -> dict[str, Any]:
        with SessionLocal() as db:
            predictions = db.query(Prediction).order_by(Prediction.created_at.desc()).all()
        predictions = self._dedupe_predictions(predictions)
        return self._build_summary(predictions)

    async def get_results_by_sport(self, sport: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_results_by_sport_sync, sport.lower())

    async def get_results_by_market_type(self, sport: str, market_type: str) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_results_by_market_type_sync, sport.lower(), market_type)

    def _get_results_by_sport_sync(self, sport: str) -> dict[str, Any]:
        with SessionLocal() as db:
            predictions = (
                db.query(Prediction)
                .filter(func.lower(Prediction.sport) == sport.lower())
                .order_by(Prediction.created_at.desc())
                .all()
            )
        predictions = self._dedupe_predictions(predictions)
        summary = self._build_summary(predictions)
        summary["sport"] = sport
        summary["last_closed"] = [
            self._prediction_to_dict(prediction)
            for prediction in predictions
            if prediction.status in {"WIN", "LOSS", "VOID"}
        ][:10]
        summary["recent_predictions"] = [
            self._prediction_to_dict(prediction)
            for prediction in predictions
        ][:10]
        return summary

    def _get_results_by_market_type_sync(self, sport: str, market_type: str) -> dict[str, Any]:
        with SessionLocal() as db:
            predictions = (
                db.query(Prediction)
                .filter(func.lower(Prediction.sport) == sport.lower())
                .filter(Prediction.market_type == market_type)
                .order_by(Prediction.created_at.desc())
                .all()
            )
        predictions = self._dedupe_predictions(predictions)
        summary = self._build_summary(predictions)
        summary["sport"] = sport
        summary["market_type"] = market_type
        summary["recent_predictions"] = [self._prediction_to_dict(prediction) for prediction in predictions][:10]
        return summary

    def format_results_summary(self, summary: dict[str, Any]) -> str:
        lines = [
            "📊 RESULTADOS GENERALES",
            "",
            "Actualización: al consultar este reporte y automáticamente a las 12:00 AM hora de México.",
            "",
            f"Total picks cerrados: {summary['closed_total']}",
            "",
            f"✅ Aciertos: {summary['wins']}",
            f"❌ Pérdidas: {summary['losses']}",
            "",
            f"Win Rate: {self._format_percent(summary['win_rate'], signed=False)}",
            f"ROI estimado: {self._format_percent(summary['roi_estimated'], signed=True)}",
            "",
            f"Pendientes: {summary['pending']}",
        ]
        if summary["voids"]:
            lines.append(f"Void: {summary['voids']}")

        lines.extend(["", "Señales sugeridas en tracking:"])
        if not summary["recent_predictions"]:
            lines.append("No hay señales guardadas. Pulsa 🔥 Top 3 del día o analiza un juego.")
        else:
            for prediction in summary["recent_predictions"][:10]:
                lines.append(self._format_prediction_line(prediction, include_sport=True))

        lines.extend(["", "Por deporte:"])
        for sport in SPORT_ORDER:
            data = summary["by_sport"].get(sport, {"wins": 0, "losses": 0})
            lines.append(f"{SPORT_LABELS[sport]}: {data['wins']} aciertos / {data['losses']} pérdidas")

        return "\n".join(lines)

    def format_results_by_sport(self, summary: dict[str, Any]) -> str:
        sport_label = SPORT_LABELS.get(summary["sport"], summary["sport"].upper())
        lines = [
            f"📊 RESULTADOS {sport_label}",
            "",
            "Picks en tracking:",
        ]

        if not summary["recent_predictions"]:
            lines.append("Todavía no hay picks guardados para este deporte.")
        else:
            for prediction in summary["recent_predictions"]:
                lines.append(self._format_prediction_line(prediction))

        lines.extend(
            [
                "",
                "Resumen:",
                f"Aciertos: {summary['wins']}",
                f"Pérdidas: {summary['losses']}",
                f"Win Rate: {self._format_percent(summary['win_rate'], signed=False)}",
                f"ROI estimado: {self._format_percent(summary['roi_estimated'], signed=True)}",
                f"Pendientes: {summary['pending']}",
            ]
        )
        return "\n".join(lines)

    def format_results_by_market_type(self, summary: dict[str, Any]) -> str:
        sport_label = SPORT_LABELS.get(summary["sport"], summary["sport"].upper())
        market_label = "OVER / UNDER" if summary.get("market_type") == OVER_UNDER else summary.get("market_type")
        lines = [
            f"📊 RESULTADOS {sport_label} {market_label}",
            "",
        ]
        if not summary["recent_predictions"]:
            lines.append("Todavía no hay picks guardados para este mercado.")
        else:
            for prediction in summary["recent_predictions"]:
                lines.append(self._format_prediction_line(prediction))

        lines.extend(
            [
                "",
                "Resumen:",
                f"Aciertos: {summary['wins']}",
                f"Pérdidas: {summary['losses']}",
                f"Win Rate: {self._format_percent(summary['win_rate'], signed=False)}",
                f"ROI estimado: {self._format_percent(summary['roi_estimated'], signed=True)}",
                f"Pendientes: {summary['pending']}",
            ]
        )
        return "\n".join(lines)

    def format_trader_results_summary(self, summary: dict[str, Any]) -> str:
        traders = summary.get("traders") or []
        lines = [
            "🧠 RESULTADOS POR TRADER",
            "",
            "Muestra las wallets/traders que respaldaron señales guardadas por el bot.",
        ]

        if not traders:
            lines.extend(
                [
                    "",
                    "Todavía no hay traders guardados.",
                    "Genera un Top 3 o analiza juegos para empezar el histórico.",
                ]
            )
            return "\n".join(lines)

        for index, trader in enumerate(traders[:10], start=1):
            closed = trader["wins"] + trader["losses"]
            win_rate = (trader["wins"] / closed * 100) if closed else None
            wallet = self._short_wallet(trader.get("wallet"))
            lines.extend(
                [
                    "",
                    f"{index}. {trader['trader_name']} ({wallet})",
                    f"Señales donde apareció: {trader['signals']}",
                    f"✅ Aciertos: {trader['wins']} | ❌ Pérdidas: {trader['losses']} | ⏳ Pendientes: {trader['pending']}",
                    f"Win Rate en señales cerradas: {self._format_percent(win_rate, signed=False)}",
                    f"Capital estimado visto: ${trader['estimated_cost']:,.2f}",
                ]
            )

        return "\n".join(lines)

    @staticmethod
    def _build_summary(predictions: list[Prediction]) -> dict[str, Any]:
        wins = [prediction for prediction in predictions if prediction.status == "WIN"]
        losses = [prediction for prediction in predictions if prediction.status == "LOSS"]
        voids = [prediction for prediction in predictions if prediction.status == "VOID"]
        pending = [prediction for prediction in predictions if prediction.status == "PENDING"]
        closed = wins + losses

        roi_values = [
            prediction.profit_loss_estimated
            for prediction in closed
            if prediction.profit_loss_estimated is not None
        ]
        roi_estimated = (sum(roi_values) / len(roi_values) * 100) if roi_values else None
        win_rate = (len(wins) / len(closed) * 100) if closed else None

        by_sport = {
            sport: {"wins": 0, "losses": 0, "pending": 0, "voids": 0}
            for sport in SPORT_ORDER
        }
        for prediction in predictions:
            sport = (prediction.sport or "").lower()
            if sport not in by_sport:
                by_sport[sport] = {"wins": 0, "losses": 0, "pending": 0, "voids": 0}
            if prediction.status == "WIN":
                by_sport[sport]["wins"] += 1
            elif prediction.status == "LOSS":
                by_sport[sport]["losses"] += 1
            elif prediction.status == "PENDING":
                by_sport[sport]["pending"] += 1
            elif prediction.status == "VOID":
                by_sport[sport]["voids"] += 1

        today_start = datetime.utcnow().replace(hour=0, minute=0, second=0, microsecond=0)
        today_predictions = [
            ResultsTracker._prediction_to_dict(prediction)
            for prediction in predictions
            if prediction.created_at >= today_start
        ]
        recent_predictions = [
            ResultsTracker._prediction_to_dict(prediction)
            for prediction in predictions
        ][:10]

        return {
            "closed_total": len(closed),
            "wins": len(wins),
            "losses": len(losses),
            "voids": len(voids),
            "pending": len(pending),
            "win_rate": win_rate,
            "roi_estimated": roi_estimated,
            "by_sport": by_sport,
            "today_predictions": today_predictions,
            "recent_predictions": recent_predictions,
        }

    @staticmethod
    def _dedupe_predictions(predictions: list[Prediction]) -> list[Prediction]:
        seen: set[tuple[str, str, str]] = set()
        unique_predictions: list[Prediction] = []
        for prediction in predictions:
            date_key = prediction.created_at.date().isoformat() if prediction.created_at else ""
            key = (prediction.market_id or "", prediction.pick_side or "", date_key)
            if key in seen:
                continue
            seen.add(key)
            unique_predictions.append(prediction)
        return unique_predictions

    @staticmethod
    def _prediction_to_dict(prediction: Prediction) -> dict[str, Any]:
        return {
            "id": prediction.id,
            "sport": prediction.sport,
            "game_name": prediction.game_name,
            "pick_label": prediction.pick_label,
            "status": prediction.status,
            "smart_money_score": prediction.smart_money_score,
            "consensus_percentage": prediction.consensus_percentage,
            "market_type": prediction.market_type,
            "total_line": prediction.total_line,
            "pick_direction": prediction.pick_direction,
            "final_result": prediction.final_result,
            "resolved_at": prediction.resolved_at,
        }

    @staticmethod
    def _format_prediction_line(prediction: dict[str, Any], include_sport: bool = False) -> str:
        status_labels = {
            "PENDING": "⏳ Pendiente",
            "WIN": "✅ Ganó",
            "LOSS": "❌ Perdió",
            "VOID": "⚪ Void",
        }
        status = status_labels.get(prediction["status"], prediction["status"])
        sport = f" | {SPORT_LABELS.get((prediction.get('sport') or '').lower(), prediction.get('sport') or '')}" if include_sport else ""
        score = prediction.get("smart_money_score")
        score_text = f" | Score {score:.1f}/10" if isinstance(score, (int, float)) else ""
        result_text = f" | Resultado: {prediction['final_result']}" if prediction.get("final_result") else ""
        return f"{status}{sport}: {prediction['pick_label']}{score_text}{result_text}"

    @staticmethod
    def _replace_prediction_traders(
        db,
        prediction: Prediction,
        traders: list[dict[str, Any]],
    ) -> None:
        db.query(PredictionTrader).filter(PredictionTrader.prediction_id == prediction.id).delete()
        for trader in traders:
            db.add(
                PredictionTrader(
                    prediction_id=prediction.id,
                    sport=prediction.sport,
                    game_name=prediction.game_name,
                    trader_name=trader.get("trader_name"),
                    wallet=trader.get("wallet"),
                    pick_side=trader.get("pick_side") or "",
                    pick_label=trader.get("pick_label") or trader.get("pick_side") or "",
                    market_type=trader.get("market_type") or prediction.market_type or "UNKNOWN",
                    avg_price=trader.get("avg_price"),
                    size=safe_float(trader.get("size")),
                    estimated_cost=safe_float(trader.get("estimated_cost")),
                    estimated_roi=safe_float(trader.get("estimated_roi")),
                )
            )

    def _resolve_prediction(
        self,
        prediction: Prediction,
        market: dict[str, Any] | None,
    ) -> tuple[str, str | None, str | None] | None:
        if not market:
            return None

        resolution_status = str(market.get("umaResolutionStatus") or "").lower()
        if any(word in resolution_status for word in ["cancel", "invalid"]):
            return ("VOID", None, "Mercado cancelado o inválido en Polymarket.")

        winner = self._winning_outcome(market)
        is_final_or_proposed = (
            bool(market.get("closed"))
            or bool(market.get("archived"))
            or resolution_status in {"proposed", "resolved"}
        )

        if not is_final_or_proposed:
            return None

        if not winner:
            if not market.get("closed") and not market.get("archived"):
                return None
            return ("VOID", None, "Mercado cerrado sin resultado claro.")

        pick = self._normalize_outcome(prediction.pick_side)
        winner_normalized = self._normalize_outcome(winner)
        status = "WIN" if pick == winner_normalized else "LOSS"
        notes = None
        if resolution_status == "proposed" and not market.get("closed"):
            notes = "Resultado propuesto por Polymarket; puede cambiar hasta resolución final."
        return (status, winner, notes)

    @staticmethod
    def _winning_outcome(market: dict[str, Any]) -> str | None:
        """Wrapper sobre `services._resolver_utils.pick_winning_outcome`.

        La lógica está en un módulo puro (sin SQLAlchemy) para poder testarla
        en aislamiento. El umbral por defecto es 0.80 cuando el mercado ya
        está cerrado/resolved, 0.98 cuando todavía no — antes era 0.98 fijo
        y descartaba muchos cierres legítimos como VOID.

        Configurable vía env: RESULT_TRACKER_MIN_WINNER_PRICE.
        """
        from services._resolver_utils import pick_winning_outcome
        return pick_winning_outcome(market)

    @staticmethod
    def _estimated_profit_loss(status: str, avg_price: float | None) -> float | None:
        if status == "VOID":
            return 0.0
        if avg_price is None or avg_price <= 0:
            return None
        if status == "WIN":
            return (1 - avg_price) / avg_price
        if status == "LOSS":
            return -1.0
        return None

    @staticmethod
    def _refresh_wallet_stats() -> None:
        try:
            from services.wallet_performance import WalletPerformanceService

            WalletPerformanceService()._update_wallet_sport_stats_sync()
        except Exception:
            logger.exception("No se pudieron actualizar estadísticas internas de wallets")

    @staticmethod
    def _save_internal_trader_picks(prediction_id: int, prediction_data: dict[str, Any]) -> None:
        try:
            from services.internal_leaderboard import InternalLeaderboardService

            signal_data = dict(prediction_data)
            signal_data["prediction_id"] = prediction_id
            InternalLeaderboardService()._save_trader_picks_from_signal_sync(
                signal_data,
                source=signal_data.get("source") or "SMART_MONEY_REPORT",
                source_signal_id=prediction_id,
            )
        except Exception:
            logger.exception("No se pudieron guardar TraderPick internos")

    @staticmethod
    def _update_internal_trader_picks_for_market(market_id: str | None, market: dict[str, Any] | None) -> None:
        if not market_id or not market:
            return
        try:
            from services.internal_leaderboard import InternalLeaderboardService

            InternalLeaderboardService()._update_trader_pick_result_sync(
                market_id=str(market_id),
                market=market,
            )
        except Exception:
            logger.exception("No se pudieron actualizar resultados por trader")

    @staticmethod
    def _refresh_internal_leaderboard() -> None:
        try:
            from services.internal_leaderboard import InternalLeaderboardService

            InternalLeaderboardService()._rebuild_internal_leaderboard_sync()
        except Exception:
            logger.exception("No se pudo reconstruir Mi Leaderboard")

    @staticmethod
    def _normalize_outcome(value: str | None) -> str:
        return (value or "").strip().lower()

    @staticmethod
    def _format_percent(value: float | None, signed: bool = False) -> str:
        if value is None:
            return "N/D"
        sign = "+" if signed and value > 0 else ""
        return f"{sign}{value:.1f}%"

    @staticmethod
    def _short_wallet(wallet: str | None) -> str:
        if not wallet:
            return "wallet desconocida"
        if len(wallet) <= 12:
            return wallet
        return f"{wallet[:6]}...{wallet[-4:]}"
