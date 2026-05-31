from __future__ import annotations

import os
import re
from collections import defaultdict
from datetime import datetime, timezone
from math import log10
from typing import Any

from services.bankroll import calculate_suggested_stake, format_mxn_amount
from services.market_interpreter import OVER_UNDER, UNKNOWN, MarketInterpreter
from services.odds_utils import (
    american_odds_to_implied_probability,
    format_american_odds,
    is_odds_in_target_range,
    probability_to_american_odds,
)
from services.wallet_performance import WalletPerformanceService
from utils.helpers import clamp, format_percent, safe_float, short_wallet


SUPPORTED_SPORTS = ["mlb", "lmb", "nba", "nfl", "soccer", "fifa_world_cup", "tennis"]
SUPPORTED_MARKET_QUERIES = [
    ("nba", "winner"),
    ("nfl", "winner"),
    ("mlb", "winner"),
    ("mlb", "over_under"),
    ("lmb", "winner"),
    ("lmb", "over_under"),
    ("soccer", "winner"),
    ("fifa_world_cup", "winner"),
    ("tennis", "winner"),
]
SPORT_LABELS = {
    "mlb": "MLB",
    "lmb": "LMB",
    "nba": "NBA",
    "nfl": "NFL",
    "soccer": "Soccer",
    "fifa_world_cup": "FIFA World Cup",
    "tennis": "Tennis",
}


class SmartMoneyEngine:
    """Calcula consenso, confianza ponderada y un Smart Money Score de 0 a 10."""

    def __init__(self, wallet_performance: WalletPerformanceService | None = None) -> None:
        self.wallet_performance = wallet_performance or WalletPerformanceService()

    def build_report(
        self,
        game: dict[str, Any],
        active_positions: list[dict[str, Any]],
    ) -> dict[str, Any]:
        market_question = self._market_question(game)
        sport_key = game.get("sport_key")
        market_type = game.get("market_type") or MarketInterpreter.detect_market_type(
            game.get("raw_market") or market_question,
            sport_key=sport_key,
        )
        total_line = game.get("total_line") or MarketInterpreter.extract_total_line(market_question)
        normalized_positions = [
            self._normalize_position(
                position,
                market_question=market_question,
                sport_key=sport_key,
                market_type=market_type,
                wallet_performance=self.wallet_performance,
            )
            for position in active_positions
        ]
        normalized_positions = [position for position in normalized_positions if position["size"] > 0]

        if not normalized_positions:
            return {
                "game": game,
                "positions": [],
                "consensus_side": "N/A",
                "consensus_display": "Sin señal",
                "market_question": market_question,
                "market_type": market_type,
                "total_line": total_line,
                "bullish_percentage": 0.0,
                "bearish_percentage": 0.0,
                "smart_money_score": 0.0,
                "weighted_confidence": 0.0,
                "generated_at": datetime.now(timezone.utc).isoformat(),
            }

        weighted_by_outcome: dict[str, float] = defaultdict(float)
        value_by_outcome: dict[str, float] = defaultdict(float)
        for position in normalized_positions:
            weight = self._position_weight(position)
            weighted_by_outcome[position["outcome"]] += weight
            value_by_outcome[position["outcome"]] += position["current_value"]

        total_weight = sum(weighted_by_outcome.values()) or 1.0
        consensus_side, consensus_weight = max(weighted_by_outcome.items(), key=lambda item: item[1])
        bullish_percentage = consensus_weight / total_weight * 100
        bearish_percentage = max(0.0, 100.0 - bullish_percentage)
        weighted_confidence = self._weighted_confidence(normalized_positions, bullish_percentage)
        smart_money_score = self._score(
            positions=normalized_positions,
            bullish_percentage=bullish_percentage,
            weighted_confidence=weighted_confidence,
            game=game,
        )

        return {
            "game": game,
            "positions": sorted(
                normalized_positions,
                key=lambda item: (item["rank_sort"], item["current_value"]),
                reverse=False,
            ),
            "consensus_side": consensus_side,
            "consensus_display": self._describe_outcome(consensus_side, market_question, sport_key, market_type),
            "market_question": market_question,
            "market_type": market_type,
            "total_line": total_line,
            "bullish_percentage": bullish_percentage,
            "bearish_percentage": bearish_percentage,
            "value_by_outcome": dict(value_by_outcome),
            "smart_money_score": smart_money_score,
            "weighted_confidence": weighted_confidence,
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }

    def format_telegram_report(self, report: dict[str, Any]) -> str:
        game = report["game"]
        positions = report["positions"]
        market_question = report.get("market_question") or self._market_question(game)

        if not positions:
            return (
                "🔥 REPORTE SMART MONEY\n\n"
                f"🏟 Juego / mercado:\n{game.get('title', 'Mercado seleccionado')}\n\n"
                f"🎯 Mercado exacto:\n{market_question}\n\n"
                "📌 Lectura rápida:\n"
                "No detecté wallets del leaderboard top con posiciones abiertas en este mercado.\n\n"
                "📊 Consenso:\nTodavía no hay una señal clara de Smart Money.\n\n"
                "🔥 Smart Money Score:\n0.0/10\n\n"
                "⚠️ Solo información. No es recomendación de apuesta ni garantía."
            )

        if report.get("market_type") == OVER_UNDER:
            return self.format_over_under_report(report)

        consensus_display = report.get("consensus_display") or report["consensus_side"]
        signal_label = self._signal_label(report["smart_money_score"])
        lines = [
            "🔥 REPORTE SMART MONEY",
            "",
            "🏟 Juego / mercado:",
            game.get("title") or "Mercado seleccionado",
            "",
            "🎯 Mercado exacto:",
            market_question,
            "",
            "📌 Lectura rápida:",
            f"✅ Señal principal detectada: {consensus_display}",
            "Interpretación: los traders top encontrados están comprando más shares de ese resultado.",
            f"Fuerza de la señal: {signal_label}",
            (
                f"Consenso detectado: {report['bullish_percentage']:.0f}% en "
                f"{consensus_display} y {report['bearish_percentage']:.0f}% en otros lados."
            ),
            "",
            "🧠 ¿Qué están tomando los traders top?",
        ]

        for index, position in enumerate(positions[:10], start=1):
            wallet_label = position["user_name"] or short_wallet(position["wallet"])
            lines.extend(
                [
                    "",
                    f"{index}. Trader: {wallet_label}",
                    f"Wallet: {short_wallet(position['wallet'])}",
                    f"Compró shares de: {position['outcome_display']}",
                    f"En simple: {position['outcome_explanation']}",
                    f"ROI estimado: {format_percent(position['estimated_roi'])}",
                    f"Precio Polymarket: {self._format_price(position['avg_price'])} por share",
                    f"Momio americano estimado: {self._format_american_odds(position['avg_price'])}",
                    f"Cantidad comprada estimada: {self._format_number(position['size'])} shares",
                    f"Dinero estimado invertido: {self._format_usd(position['estimated_cost'])}",
                    f"Pago potencial si gana: {self._format_usd(position['potential_payout'])}",
                ]
            )

        lines.extend(
            [
                "",
                "📊 Conclusión:",
                f"Los traders top detectados están mayormente del lado de: {consensus_display}",
                "Eso significa que, según los datos públicos, ahí está concentrada la señal.",
                "",
                "🔥 Smart Money Score:",
                f"{report['smart_money_score']:.1f}/10",
                f"Confianza ponderada: {report['weighted_confidence']:.0f}%",
                "",
                "⚠️ Solo información.",
                "No es recomendación de apuesta ni garantía de resultado.",
            ]
        )
        return "\n".join(lines)

    def format_over_under_report(self, report: dict[str, Any]) -> str:
        game = report["game"]
        positions = report["positions"]
        consensus_display = report.get("consensus_display") or report.get("consensus_side")
        sport_label = SPORT_LABELS.get(game.get("sport_key"), str(game.get("sport_key") or "").upper())
        avg_price = self._weighted_avg_price(
            [position for position in positions if position.get("outcome") == report.get("consensus_side")]
        )
        lines = [
            "📈 OVER / UNDER SMART MONEY",
            "",
            f"Deporte: {sport_label}",
            f"Juego: {game.get('title') or 'Mercado seleccionado'}",
            f"Mercado: Total carreras {report.get('total_line') or 'N/D'}",
            "",
            "Smart Money dominante:",
            str(consensus_display),
            "",
            "Consenso:",
            f"{report['bullish_percentage']:.0f}%",
            "",
            "Top wallets activas:",
            str(len({position.get("wallet") for position in positions if position.get("wallet")})),
            "",
            "Precio promedio:",
            self._format_price(avg_price or 0),
            "",
            "Score:",
            f"{report['smart_money_score']:.1f}/10",
            "",
            "Razón:",
            self._reason_for_opportunity(
                report,
                len({position.get("wallet") for position in positions if position.get("wallet")}),
            ),
            "",
            "⚠️ Información estadística. No garantiza resultados.",
        ]
        return "\n".join(lines)

    async def get_top_3_daily_opportunities(
        self,
        polymarket_client,
        leaderboard_service,
        wallet_tracker,
    ) -> list[dict[str, Any]]:
        top_traders = await leaderboard_service.get_top_traders(
            category="SPORTS",
            time_period="MONTH",
            order_by="PNL",
            limit=25,
        )
        if not top_traders:
            return []

        opportunities: list[dict[str, Any]] = []
        for sport_key, market_filter in SUPPORTED_MARKET_QUERIES:
            try:
                games = await polymarket_client.get_sport_events(
                    sport_key=sport_key,
                    only_today=True,
                    market_filter=market_filter,
                )
            except Exception:
                continue

            for game in games:
                condition_id = game.get("condition_id")
                if not condition_id:
                    continue

                active_positions = await wallet_tracker.detect_top_trader_positions(
                    condition_id=condition_id,
                    top_traders=top_traders,
                    fallback_wallet_scan=False,
                )
                if not active_positions:
                    continue

                report = self.build_report(game=game, active_positions=active_positions)
                if not report["positions"]:
                    continue

                payload = self.build_prediction_payload(report)
                if self._is_premium_top3_payload(payload):
                    opportunities.append(payload)

        opportunities.sort(key=lambda item: item.get("confidence_score", 0), reverse=True)
        return opportunities[:3]

    def build_prediction_payload(self, report: dict[str, Any]) -> dict[str, Any]:
        game = report["game"]
        consensus_side = report.get("consensus_side") or ""
        positions = report.get("positions") or []
        consensus_positions = [
            position for position in positions if position.get("outcome") == consensus_side
        ]
        avg_price = self._weighted_avg_price(consensus_positions)
        top_wallets_count = len({position.get("wallet") for position in positions if position.get("wallet")})
        confidence_score = self._confidence_score(report)
        american_odds = probability_to_american_odds(avg_price)
        implied_probability = american_odds_to_implied_probability(american_odds)
        bankroll_mxn = safe_float(os.getenv("USER_BANKROLL_MXN"), 2000.0)
        suggested_stake_mxn = calculate_suggested_stake(bankroll_mxn, confidence_score)
        winning_traders_count = self._winning_traders_count(consensus_positions)

        payload = {
            "sport": game.get("sport_key"),
            "sport_label": self._sport_label_for_payload(game, report),
            "game_name": game.get("title") or "Mercado sin nombre",
            "market_id": game.get("market_id") or game.get("condition_id"),
            "event_id": game.get("event_id"),
            "condition_id": game.get("condition_id"),
            "market_question": report.get("market_question") or game.get("question"),
            "pick_side": consensus_side,
            "pick_label": report.get("consensus_display") or consensus_side,
            "dominant_outcome": consensus_side,
            "market_type": report.get("market_type") or game.get("market_type") or UNKNOWN,
            "total_line": report.get("total_line") or game.get("total_line"),
            "pick_direction": MarketInterpreter.extract_over_under_direction(
                consensus_side,
                report.get("market_question") or game.get("question"),
            ),
            "consensus_percentage": safe_float(report.get("bullish_percentage")),
            "smart_money_score": safe_float(report.get("smart_money_score")),
            "confidence_score": confidence_score,
            "top_wallets_count": top_wallets_count,
            "winning_traders_count": winning_traders_count,
            "top_wallet_name": self._top_wallet_name(positions),
            "avg_price": avg_price,
            "american_odds": american_odds,
            "implied_probability": implied_probability,
            "bankroll_mxn": bankroll_mxn,
            "suggested_stake_mxn": suggested_stake_mxn,
            "notes": self._reason_for_opportunity(report, top_wallets_count),
            "traders": self._traders_payload(report),
        }
        return payload

    @staticmethod
    def _sport_label_for_payload(game: dict[str, Any], report: dict[str, Any]) -> str:
        label = SPORT_LABELS.get(game.get("sport_key"), str(game.get("sport_key") or "").upper())
        if (report.get("market_type") or game.get("market_type")) == OVER_UNDER:
            return f"{label} Over/Under"
        return label

    def format_top3_report(self, opportunities: list[dict[str, Any]]) -> str:
        if not opportunities:
            return (
                "Por ahora no encontré suficientes señales smart money para generar "
                "el Top 3 del día."
            )

        lines = ["🔥 TOP 3 SMART MONEY DEL DÍA"]
        for index, opportunity in enumerate(opportunities[:3], start=1):
            lines.extend(
                [
                    "",
                    f"#{index}",
                    f"Deporte: {opportunity['sport_label']}",
                    f"Juego: {opportunity['game_name']}",
                    f"Pick dominante: {opportunity['pick_label']}",
                    f"Consenso smart money: {opportunity['consensus_percentage']:.0f}%",
                    f"Top wallets activas: {opportunity['top_wallets_count']}",
                    f"Score: {opportunity['smart_money_score']:.1f}/10",
                    f"Razón: {opportunity['notes']}",
                ]
            )

        lines.extend(
            [
                "",
                "⚠️ Información estadística. No garantiza resultados.",
                "Apuesta con responsabilidad.",
            ]
        )
        return "\n".join(lines)

    def format_top3_report(self, opportunities: list[dict[str, Any]]) -> str:
        if not opportunities:
            return (
                "No encontré señales que cumplan el filtro premium de hoy: "
                "score >= 90 y momio entre -220 y -180."
            )

        lines = ["🔥 TOP 3 SMART MONEY DEL DÍA"]
        for index, opportunity in enumerate(opportunities[:3], start=1):
            implied_probability = safe_float(opportunity.get("implied_probability")) * 100
            lines.extend(
                [
                    "",
                    f"#{index}",
                    f"Deporte: {opportunity['sport_label']}",
                    f"Juego: {opportunity['game_name']}",
                    f"Pick: {opportunity['pick_label']}",
                    f"Momio estimado: {format_american_odds(opportunity.get('american_odds'))}",
                    f"Probabilidad implícita: {implied_probability:.1f}%",
                    f"Smart Money Confidence: {opportunity['confidence_score']:.0f}/100",
                    f"Consenso: {opportunity['consensus_percentage']:.0f}%",
                    f"Traders ganadores detectados: {opportunity.get('winning_traders_count', 0)}",
                    "",
                    f"Bankroll configurado: {format_mxn_amount(opportunity.get('bankroll_mxn'))}",
                    f"Monto sugerido: {format_mxn_amount(opportunity.get('suggested_stake_mxn'))}",
                    "",
                    "Razón:",
                    "Cumple rango de momio, consenso alto y traders con historial positivo.",
                ]
            )

        lines.extend(
            [
                "",
                "⚠️ Información estadística. No garantiza resultados.",
            ]
        )
        return "\n".join(lines)

    @staticmethod
    def _confidence_score(report: dict[str, Any]) -> float:
        return clamp(safe_float(report.get("smart_money_score")) * 10.0, 0.0, 100.0)

    @staticmethod
    def _is_premium_top3_payload(payload: dict[str, Any]) -> bool:
        # Si el signal logistic calibrado está habilitado y hay modelo
        # entrenado, usar edge vs mercado como gate. Si no, fallback al
        # filtro histórico (score >= 90 + momio en rango).
        if os.getenv("LOGISTIC_SIGNAL_ENABLED", "false").lower() == "true":
            try:
                from services.logistic_signal import should_emit as _logistic_should_emit
                if _logistic_should_emit(payload):
                    return True
                # Si el modelo existe pero no aprueba, lo respetamos —
                # NO caemos al filtro viejo (sería contradictorio).
                from services.logistic_signal import load_model
                if load_model() is not None:
                    return False
                # Si no hay modelo entrenado todavía, sí caemos al filtro original
                # para no quedarnos sin alertas durante el período de bootstrap.
            except Exception:  # pragma: no cover — solo logging, no romper UX
                pass

        min_score = safe_float(os.getenv("MIN_ALERT_CONFIDENCE_SCORE"), 90.0)
        return (
            safe_float(payload.get("confidence_score")) >= min_score
            and is_odds_in_target_range(payload.get("american_odds"))
        )

    @staticmethod
    def _winning_traders_count(positions: list[dict[str, Any]]) -> int:
        return len(
            {
                position.get("wallet")
                for position in positions
                if position.get("wallet") and safe_float(position.get("wallet_confidence"), 1.0) > 1.0
            }
        )

    @classmethod
    def _normalize_position(
        cls,
        position: dict[str, Any],
        market_question: str,
        sport_key: str | None,
        market_type: str,
        wallet_performance: WalletPerformanceService,
    ) -> dict[str, Any]:
        rank = position.get("rank")
        try:
            rank_sort = int(rank)
        except (TypeError, ValueError):
            rank_sort = 999

        avg_price = safe_float(position.get("avgPrice"))
        size = safe_float(position.get("size"))
        current_value = safe_float(position.get("currentValue"))
        if not current_value:
            current_value = size * safe_float(position.get("currPrice") or position.get("curPrice") or avg_price)

        outcome = str(position.get("outcome") or "Desconocido")
        wallet = str(position.get("proxyWallet", "")).lower()
        wallet_confidence = wallet_performance.get_wallet_confidence_score(wallet, sport_key, market_type)

        return {
            "wallet": wallet,
            "user_name": position.get("userName") or position.get("name"),
            "rank": rank,
            "rank_sort": rank_sort,
            "outcome": outcome,
            "outcome_display": cls._describe_outcome(outcome, market_question, sport_key, market_type),
            "outcome_explanation": cls._explain_outcome(outcome, market_question, sport_key, market_type),
            "outcome_index": position.get("outcomeIndex"),
            "avg_price": avg_price,
            "size": size,
            "current_value": current_value,
            "estimated_cost": size * avg_price,
            "potential_payout": size,
            "cash_pnl": safe_float(position.get("cashPnl")),
            "total_pnl": safe_float(position.get("totalPnl")),
            "estimated_roi": safe_float(position.get("estimatedRoi")),
            "wallet_confidence": wallet_confidence,
        }

    @staticmethod
    def _position_weight(position: dict[str, Any]) -> float:
        roi_boost = 1.0 + clamp(position["estimated_roi"], -50.0, 100.0) / 100.0
        history_boost = safe_float(position.get("wallet_confidence"), 1.0)
        value = position["current_value"] or position["size"] * max(position["avg_price"], 0.01)
        return max(value, 0.01) * max(roi_boost, 0.25) * max(history_boost, 0.5)

    @staticmethod
    def _weighted_avg_price(positions: list[dict[str, Any]]) -> float | None:
        if not positions:
            return None
        total_size = sum(position["size"] for position in positions)
        if total_size <= 0:
            return None
        return sum(position["avg_price"] * position["size"] for position in positions) / total_size

    @staticmethod
    def _reason_for_opportunity(report: dict[str, Any], top_wallets_count: int) -> str:
        consensus = safe_float(report.get("bullish_percentage"))
        score = safe_float(report.get("smart_money_score"))
        if consensus >= 75 and top_wallets_count >= 5:
            return "fuerte consenso de traders top y volumen relevante."
        if top_wallets_count >= 3:
            return "varias wallets top están posicionadas en la misma dirección."
        if score >= 7:
            return "concentración relevante de smart money."
        return "señal detectada por posiciones de traders top, todavía con fuerza limitada."

    @staticmethod
    def _traders_payload(report: dict[str, Any]) -> list[dict[str, Any]]:
        traders = []
        for position in report.get("positions") or []:
            traders.append(
                {
                    "trader_name": position.get("user_name"),
                    "wallet": position.get("wallet"),
                    "pick_side": position.get("outcome"),
                    "pick_label": position.get("outcome_display") or position.get("outcome"),
                    "market_type": report.get("market_type") or UNKNOWN,
                    "avg_price": position.get("avg_price"),
                    "size": position.get("size"),
                    "estimated_cost": position.get("estimated_cost"),
                    "estimated_roi": position.get("estimated_roi"),
                }
            )
        return traders

    @staticmethod
    def _top_wallet_name(positions: list[dict[str, Any]]) -> str:
        if not positions:
            return "N/D"
        top_position = max(positions, key=lambda item: safe_float(item.get("current_value")))
        return top_position.get("user_name") or short_wallet(top_position.get("wallet"))

    @staticmethod
    def _weighted_confidence(positions: list[dict[str, Any]], bullish_percentage: float) -> float:
        total_value = sum(position["current_value"] for position in positions)
        max_value = max((position["current_value"] for position in positions), default=0.0)
        concentration_penalty = (max_value / total_value) if total_value else 1.0
        diversity_factor = clamp(1.0 - concentration_penalty, 0.15, 1.0)
        active_factor = clamp(len(positions) / 8.0, 0.25, 1.0)
        return clamp(bullish_percentage * diversity_factor * (0.75 + active_factor / 4), 0, 100)

    @staticmethod
    def _score(
        positions: list[dict[str, Any]],
        bullish_percentage: float,
        weighted_confidence: float,
        game: dict[str, Any],
    ) -> float:
        trader_factor = clamp(len(positions) / 10.0, 0.0, 1.0) * 2.0
        avg_roi = sum(max(position["estimated_roi"], 0.0) for position in positions) / len(positions)
        roi_factor = clamp(avg_roi / 50.0, 0.0, 1.0) * 2.0
        consensus_factor = clamp((bullish_percentage - 50.0) / 50.0, 0.0, 1.0) * 2.5
        confidence_factor = clamp(weighted_confidence / 100.0, 0.0, 1.0) * 2.0
        history_factor = clamp(
            sum(safe_float(position.get("wallet_confidence"), 1.0) for position in positions) / len(positions) / 1.75,
            0.0,
            1.0,
        ) * 1.0

        total_size = sum(position["size"] for position in positions)
        size_factor = clamp(log10(total_size + 1.0) / 4.0, 0.0, 1.0) * 1.0
        liquidity_factor = clamp(log10(safe_float(game.get("liquidity")) + 1.0) / 5.0, 0.0, 1.0) * 0.75
        volume_factor = clamp(log10(safe_float(game.get("volume")) + 1.0) / 5.0, 0.0, 1.0) * 0.75

        return clamp(
            trader_factor
            + roi_factor
            + consensus_factor
            + confidence_factor
            + history_factor
            + size_factor
            + liquidity_factor
            + volume_factor,
            0,
            10,
        )

    @staticmethod
    def _signal_label(score: float) -> str:
        if score >= 7:
            return "fuerte"
        if score >= 4:
            return "moderada"
        return "débil"

    @staticmethod
    def _market_question(game: dict[str, Any]) -> str:
        question = (
            game.get("question")
            or game.get("market_title")
            or game.get("title")
            or "Mercado seleccionado"
        )
        return MarketInterpreter.translate_binary_question(str(question))

    @staticmethod
    def _translate_market_question(question: str) -> str:
        return MarketInterpreter.translate_binary_question(question)

    @staticmethod
    def _describe_outcome(
        outcome: str,
        market_question: str,
        sport_key: str | None = None,
        market_type: str | None = None,
    ) -> str:
        return MarketInterpreter.humanize_outcome(outcome, market_question, sport_key=sport_key, market_type=market_type)

    @staticmethod
    def _explain_outcome(
        outcome: str,
        market_question: str,
        sport_key: str | None = None,
        market_type: str | None = None,
    ) -> str:
        label = MarketInterpreter.humanize_outcome(outcome, market_question, sport_key=sport_key, market_type=market_type)
        return f"cree que {label}"

    @staticmethod
    def _plain_binary_label(outcome: str, market_question: str) -> str | None:
        return MarketInterpreter.plain_binary_label(outcome, market_question)

    @staticmethod
    def _format_price(price: float) -> str:
        return f"${price:.2f} ({price * 100:.0f}%)"

    @staticmethod
    def _format_number(value: float) -> str:
        return f"{value:,.2f}"

    @staticmethod
    def _format_usd(value: float) -> str:
        return f"${value:,.2f}"

    @staticmethod
    def _format_american_odds(price: float) -> str:
        if price <= 0 or price >= 1:
            return "N/D"
        if price == 0.5:
            return "+100"
        if price < 0.5:
            odds = round(((1 - price) / price) * 100)
            return f"+{odds}"
        odds = round((price / (1 - price)) * 100)
        return f"-{odds}"


async def get_top_3_daily_opportunities() -> list[dict[str, Any]]:
    from services.leaderboard import LeaderboardService
    from services.polymarket import PolymarketClient
    from services.wallet_tracker import WalletTracker

    engine = SmartMoneyEngine()
    return await engine.get_top_3_daily_opportunities(
        polymarket_client=PolymarketClient(),
        leaderboard_service=LeaderboardService(),
        wallet_tracker=WalletTracker(),
    )
