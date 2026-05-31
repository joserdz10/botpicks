import asyncio
import os
from datetime import datetime
from typing import Any

from sqlalchemy import func

from db.database import SessionLocal, init_db
from db.models import Prediction, PredictionTrader, WalletSportStats
from services._smoothing import smoothed_win_rate as _smoothed_win_rate
from utils.helpers import clamp, safe_float


class WalletPerformanceService:
    """Builds the bot's own wallet ranking by sport and market type."""

    def __init__(self) -> None:
        init_db()

    async def update_wallet_sport_stats(self) -> None:
        await asyncio.to_thread(self._update_wallet_sport_stats_sync)

    def _update_wallet_sport_stats_sync(self) -> None:
        with SessionLocal() as db:
            pairs = (
                db.query(
                    PredictionTrader.wallet,
                    PredictionTrader.trader_name,
                    PredictionTrader.sport,
                    PredictionTrader.market_type,
                )
                .filter(PredictionTrader.wallet.isnot(None))
                .group_by(
                    PredictionTrader.wallet,
                    PredictionTrader.trader_name,
                    PredictionTrader.sport,
                    PredictionTrader.market_type,
                )
                .all()
            )

            for wallet, username, sport, market_type in pairs:
                stats = self._calculate_stats_sync(
                    wallet_address=wallet,
                    sport=sport or "unknown",
                    market_type=market_type or "UNKNOWN",
                )
                record = (
                    db.query(WalletSportStats)
                    .filter(func.lower(WalletSportStats.wallet_address) == wallet.lower())
                    .filter(WalletSportStats.sport == (sport or "unknown"))
                    .filter(WalletSportStats.market_type == (market_type or "UNKNOWN"))
                    .first()
                )
                if not record:
                    record = WalletSportStats(
                        wallet_address=wallet,
                        sport=sport or "unknown",
                        market_type=market_type or "UNKNOWN",
                        created_at=datetime.utcnow(),
                    )
                    db.add(record)

                record.username = username
                record.total_picks = stats["total_picks"]
                record.wins = stats["wins"]
                record.losses = stats["losses"]
                record.voids = stats["voids"]
                record.win_rate = stats["win_rate"]
                record.roi_estimated = stats["roi_estimated"]
                record.avg_smart_money_score = stats["avg_smart_money_score"]
                record.last_pick_at = stats["last_pick_at"]
                record.updated_at = datetime.utcnow()

            db.commit()

    async def update_wallet_stats_after_market_resolution(self) -> None:
        await self.update_wallet_sport_stats()

    async def calculate_wallet_accuracy(
        self,
        wallet_address: str,
        sport: str,
        market_type: str = "UNKNOWN",
    ) -> float:
        return await asyncio.to_thread(self._calculate_wallet_accuracy_sync, wallet_address, sport, market_type)

    def _calculate_wallet_accuracy_sync(self, wallet_address: str, sport: str, market_type: str = "UNKNOWN") -> float:
        return self._calculate_stats_sync(wallet_address, sport, market_type)["win_rate"]

    async def calculate_wallet_roi(
        self,
        wallet_address: str,
        sport: str,
        market_type: str = "UNKNOWN",
    ) -> float:
        return await asyncio.to_thread(self._calculate_wallet_roi_sync, wallet_address, sport, market_type)

    def _calculate_wallet_roi_sync(self, wallet_address: str, sport: str, market_type: str = "UNKNOWN") -> float:
        return self._calculate_stats_sync(wallet_address, sport, market_type)["roi_estimated"]

    async def get_top_wallets_by_sport(
        self,
        sport: str,
        market_type: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._get_top_wallets_by_sport_sync, sport, market_type, limit)

    def _get_top_wallets_by_sport_sync(
        self,
        sport: str,
        market_type: str | None = None,
        limit: int = 10,
    ) -> list[dict[str, Any]]:
        with SessionLocal() as db:
            query = db.query(WalletSportStats).filter(func.lower(WalletSportStats.sport) == sport.lower())
            if market_type:
                query = query.filter(WalletSportStats.market_type == market_type)
            rows = (
                query.order_by(
                    WalletSportStats.win_rate.desc(),
                    WalletSportStats.roi_estimated.desc(),
                    WalletSportStats.total_picks.desc(),
                )
                .limit(limit)
                .all()
            )
            return [
                {
                    "wallet_address": row.wallet_address,
                    "username": row.username,
                    "sport": row.sport,
                    "market_type": row.market_type,
                    "total_picks": row.total_picks,
                    "wins": row.wins,
                    "losses": row.losses,
                    "voids": row.voids,
                    "win_rate": row.win_rate,
                    "roi_estimated": row.roi_estimated,
                    "avg_smart_money_score": row.avg_smart_money_score,
                }
                for row in rows
            ]

    def get_wallet_confidence_score(
        self,
        wallet_address: str | None,
        sport: str | None,
        market_type: str = "UNKNOWN",
    ) -> float:
        if not wallet_address or not sport:
            return 1.0
        try:
            from services.internal_leaderboard import InternalLeaderboardService

            internal_score = InternalLeaderboardService()._get_internal_confidence_score_sync(
                wallet_address=wallet_address,
                sport=sport,
                market_type=market_type,
            )
            if internal_score != 1.0:
                return internal_score
        except Exception:
            pass
        with SessionLocal() as db:
            record = (
                db.query(WalletSportStats)
                .filter(func.lower(WalletSportStats.wallet_address) == wallet_address.lower())
                .filter(func.lower(WalletSportStats.sport) == sport.lower())
                .filter(WalletSportStats.market_type == market_type)
                .first()
            )
            if not record:
                record = (
                    db.query(WalletSportStats)
                    .filter(func.lower(WalletSportStats.wallet_address) == wallet_address.lower())
                    .filter(func.lower(WalletSportStats.sport) == sport.lower())
                    .first()
                )
            if not record:
                return 1.0

            # Calcular wins/losses desde los stats persistidos para reaplicar el
            # suavizado en caliente. (No modificamos la tabla — agregar columna
            # `win_rate_smoothed` sería más limpio pero requiere migración.)
            wins = int(record.wins or 0)
            losses = int(record.losses or 0)
            closed = wins + losses

            # Con prior Beta(2,2), el peor caso (0-0) ya da 50 % y no 0 %.
            # Bajamos el umbral de min picks porque el suavizado nos protege.
            if closed < 1 and record.total_picks < 1:
                return 1.0

            smoothed_wr = _smoothed_win_rate(wins, losses)
            win_component = clamp(smoothed_wr / 100.0, 0.0, 1.0)
            roi_component = clamp((record.roi_estimated + 100.0) / 200.0, 0.0, 1.0)
            experience_component = clamp(record.total_picks / 25.0, 0.2, 1.0)
            confidence = (
                0.75
                + (win_component * 0.45)
                + (roi_component * 0.25)
                + (experience_component * 0.15)
            )
            return clamp(confidence, 0.75, 1.75)

    def _calculate_stats_sync(
        self,
        wallet_address: str,
        sport: str,
        market_type: str = "UNKNOWN",
    ) -> dict[str, Any]:
        with SessionLocal() as db:
            rows = (
                db.query(PredictionTrader, Prediction)
                .join(Prediction, PredictionTrader.prediction_id == Prediction.id)
                .filter(func.lower(PredictionTrader.wallet) == wallet_address.lower())
                .filter(func.lower(PredictionTrader.sport) == sport.lower())
                .filter(PredictionTrader.market_type == market_type)
                .order_by(Prediction.created_at.desc())
                .all()
            )

        seen: set[tuple[str, str, str]] = set()
        wins = losses = voids = total_closed = total_all = 0
        roi_values: list[float] = []
        scores: list[float] = []
        last_pick_at = None

        for _, prediction in rows:
            date_key = prediction.created_at.date().isoformat() if prediction.created_at else ""
            key = (prediction.market_id or "", prediction.pick_side or "", date_key)
            if key in seen:
                continue
            seen.add(key)
            total_all += 1

            if not last_pick_at or prediction.created_at > last_pick_at:
                last_pick_at = prediction.created_at
            scores.append(safe_float(prediction.smart_money_score))

            if prediction.status == "WIN":
                wins += 1
                total_closed += 1
                if prediction.profit_loss_estimated is not None:
                    roi_values.append(prediction.profit_loss_estimated)
            elif prediction.status == "LOSS":
                losses += 1
                total_closed += 1
                if prediction.profit_loss_estimated is not None:
                    roi_values.append(prediction.profit_loss_estimated)
            elif prediction.status == "VOID":
                voids += 1

        closed = wins + losses
        raw_win_rate = (wins / closed * 100.0) if closed else 0.0
        smoothed_win_rate = _smoothed_win_rate(wins, losses)
        return {
            "total_picks": total_all,
            "wins": wins,
            "losses": losses,
            "voids": voids,
            # `win_rate` queda como el crudo por compatibilidad con consumidores
            # (UI / leaderboards) que lo muestran al usuario tal cual.
            "win_rate": raw_win_rate,
            # Nuevo: win rate Beta-Binomial — el que debe usarse para CUALQUIER
            # decisión interna (confidence score, ranking, gates).
            "win_rate_smoothed": smoothed_win_rate,
            "roi_estimated": (sum(roi_values) / len(roi_values) * 100.0) if roi_values else 0.0,
            "avg_smart_money_score": (sum(scores) / len(scores)) if scores else 0.0,
            "last_pick_at": last_pick_at,
        }
