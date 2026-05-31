import asyncio
import hashlib
import os
from datetime import datetime
from typing import Any

from sqlalchemy import func, or_

from db.database import SessionLocal, init_db
from db.models import InternalTraderLeaderboard, Prediction, PredictionTrader, TraderPick
from services.market_interpreter import OVER_UNDER, UNKNOWN
from utils.helpers import parse_json_value, safe_float, short_wallet

STATUS_PENDING = "PENDING"
STATUS_WIN = "WIN"
STATUS_LOSS = "LOSS"
STATUS_VOID = "VOID"

ALL_SCOPE = "ALL"

SPORT_LABELS = {
    "mlb": "MLB",
    "lmb": "LMB",
    "nba": "NBA",
    "nfl": "NFL",
    "soccer": "Soccer",
    "fifa_world_cup": "FIFA World Cup",
    "tennis": "Tennis",
    ALL_SCOPE: "General",
}

MARKET_LABELS = {
    "WINNER": "Winner",
    "OVER_UNDER": "Over / Under",
    "SPREAD": "Spread",
    "HANDICAP": "Handicap",
    "PROP": "Prop",
    "UNKNOWN": "Unknown",
    ALL_SCOPE: "Todos",
}


class InternalLeaderboardService:
    """Builds the bot's own trader leaderboard from signals saved by the bot."""

    def __init__(self) -> None:
        init_db()

    async def save_trader_pick(self, pick_data: dict[str, Any]) -> int | None:
        return await asyncio.to_thread(self._save_trader_pick_sync, pick_data)

    def _save_trader_pick_sync(self, pick_data: dict[str, Any]) -> int | None:
        wallet = (pick_data.get("wallet_address") or pick_data.get("wallet") or "").lower().strip()
        pick_side = str(pick_data.get("pick_side") or "").strip()
        if not wallet or not pick_side:
            return None

        source_signal_id = str(pick_data.get("source_signal_id") or self._fallback_signal_id(pick_data))
        market_id = str(pick_data.get("market_id") or "")
        condition_id = str(pick_data.get("condition_id") or "")

        with SessionLocal() as db:
            existing = (
                db.query(TraderPick)
                .filter(func.lower(TraderPick.wallet_address) == wallet.lower())
                .filter(TraderPick.pick_side == pick_side)
                .filter(TraderPick.source_signal_id == source_signal_id)
                .filter(
                    or_(
                        TraderPick.market_id == market_id,
                        TraderPick.condition_id == condition_id,
                    )
                )
                .first()
            )
            if existing:
                existing.username = pick_data.get("username") or existing.username
                existing.entry_price = self._nullable_float(pick_data.get("entry_price"), existing.entry_price)
                existing.entry_amount = safe_float(pick_data.get("entry_amount"), existing.entry_amount)
                existing.smart_money_score = safe_float(
                    pick_data.get("smart_money_score"),
                    existing.smart_money_score,
                )
                existing.consensus_percentage = safe_float(
                    pick_data.get("consensus_percentage"),
                    existing.consensus_percentage,
                )
                existing.raw_payload = pick_data.get("raw_payload") or existing.raw_payload
                if pick_data.get("status") and existing.status == STATUS_PENDING:
                    existing.status = pick_data.get("status")
                    existing.final_result = pick_data.get("final_result")
                    existing.won = pick_data.get("won")
                    existing.resolved_at = pick_data.get("resolved_at")
                db.commit()
                self._update_internal_leaderboard_for_wallet_sync(wallet)
                return existing.id

            row = TraderPick(
                wallet_address=wallet,
                username=pick_data.get("username"),
                sport=pick_data.get("sport"),
                league=pick_data.get("league"),
                market_type=pick_data.get("market_type") or UNKNOWN,
                game_name=pick_data.get("game_name") or "Mercado sin nombre",
                market_id=market_id,
                event_id=str(pick_data.get("event_id") or ""),
                condition_id=condition_id,
                market_question=pick_data.get("market_question"),
                pick_side=pick_side,
                pick_label=pick_data.get("pick_label") or pick_side,
                humanized_pick=pick_data.get("humanized_pick") or pick_data.get("pick_label") or pick_side,
                entry_price=self._nullable_float(pick_data.get("entry_price")),
                entry_amount=safe_float(pick_data.get("entry_amount")),
                entry_timestamp=pick_data.get("entry_timestamp"),
                source=pick_data.get("source") or "SMART_MONEY_SIGNAL",
                source_signal_id=source_signal_id,
                status=pick_data.get("status") or STATUS_PENDING,
                final_result=pick_data.get("final_result"),
                won=pick_data.get("won"),
                resolved_at=pick_data.get("resolved_at"),
                smart_money_score=safe_float(pick_data.get("smart_money_score")),
                consensus_percentage=safe_float(pick_data.get("consensus_percentage")),
                raw_payload=pick_data.get("raw_payload") or pick_data,
            )
            db.add(row)
            db.commit()
            db.refresh(row)
            self._update_internal_leaderboard_for_wallet_sync(wallet)
            return row.id

    async def save_trader_picks_from_signal(
        self,
        signal_data: dict[str, Any],
        source: str = "SMART_MONEY_SIGNAL",
        source_signal_id: str | int | None = None,
    ) -> list[int]:
        return await asyncio.to_thread(
            self._save_trader_picks_from_signal_sync,
            signal_data,
            source,
            source_signal_id,
        )

    def _save_trader_picks_from_signal_sync(
        self,
        signal_data: dict[str, Any],
        source: str = "SMART_MONEY_SIGNAL",
        source_signal_id: str | int | None = None,
    ) -> list[int]:
        ids: list[int] = []
        traders = signal_data.get("traders") or []
        if not traders:
            return ids

        signal_id = str(
            source_signal_id
            or signal_data.get("source_signal_id")
            or signal_data.get("prediction_id")
            or signal_data.get("market_id")
            or signal_data.get("condition_id")
            or self._fallback_signal_id(signal_data)
        )
        for trader in traders:
            wallet = trader.get("wallet") or trader.get("wallet_address")
            if not wallet:
                continue
            pick_data = {
                "wallet_address": wallet,
                "username": trader.get("trader_name") or trader.get("username"),
                "sport": signal_data.get("sport"),
                "league": signal_data.get("league") or signal_data.get("sport_label"),
                "market_type": trader.get("market_type") or signal_data.get("market_type") or UNKNOWN,
                "game_name": signal_data.get("game_name"),
                "market_id": signal_data.get("market_id"),
                "event_id": signal_data.get("event_id"),
                "condition_id": signal_data.get("condition_id"),
                "market_question": signal_data.get("market_question"),
                "pick_side": trader.get("pick_side") or signal_data.get("pick_side"),
                "pick_label": trader.get("pick_label") or signal_data.get("pick_label"),
                "humanized_pick": trader.get("pick_label") or signal_data.get("pick_label"),
                "entry_price": trader.get("avg_price") or signal_data.get("avg_price"),
                "entry_amount": trader.get("estimated_cost") or trader.get("entry_amount") or 0.0,
                "entry_timestamp": trader.get("entry_timestamp"),
                "source": source,
                "source_signal_id": signal_id,
                "smart_money_score": signal_data.get("smart_money_score"),
                "consensus_percentage": signal_data.get("consensus_percentage"),
                "raw_payload": {
                    "signal": signal_data,
                    "trader": trader,
                },
            }
            saved_id = self._save_trader_pick_sync(pick_data)
            if saved_id:
                ids.append(saved_id)
        return ids

    async def backfill_from_prediction_traders(self) -> int:
        return await asyncio.to_thread(self._backfill_from_prediction_traders_sync)

    def _backfill_from_prediction_traders_sync(self) -> int:
        with SessionLocal() as db:
            rows = (
                db.query(PredictionTrader, Prediction)
                .join(Prediction, PredictionTrader.prediction_id == Prediction.id)
                .order_by(Prediction.created_at.asc())
                .all()
            )

        saved = 0
        for trader, prediction in rows:
            if not trader.wallet:
                continue
            status = STATUS_PENDING
            won = None
            if prediction.status == STATUS_VOID:
                status = STATUS_VOID
            elif prediction.status in {STATUS_WIN, STATUS_LOSS} and prediction.final_result:
                status = STATUS_WIN if self._same_outcome(trader.pick_side, prediction.final_result) else STATUS_LOSS
                won = status == STATUS_WIN
            pick_id = self._save_trader_pick_sync(
                {
                    "wallet_address": trader.wallet,
                    "username": trader.trader_name,
                    "sport": prediction.sport,
                    "league": prediction.sport,
                    "market_type": trader.market_type or prediction.market_type or UNKNOWN,
                    "game_name": prediction.game_name,
                    "market_id": prediction.market_id,
                    "event_id": prediction.event_id,
                    "condition_id": None,
                    "market_question": None,
                    "pick_side": trader.pick_side,
                    "pick_label": trader.pick_label,
                    "humanized_pick": trader.pick_label,
                    "entry_price": trader.avg_price or prediction.avg_price,
                    "entry_amount": trader.estimated_cost,
                    "entry_timestamp": trader.created_at,
                    "source": "BACKFILL_PREDICTION_TRADER",
                    "source_signal_id": prediction.id,
                    "status": status,
                    "final_result": prediction.final_result,
                    "won": won,
                    "resolved_at": prediction.resolved_at,
                    "smart_money_score": prediction.smart_money_score,
                    "consensus_percentage": prediction.consensus_percentage,
                    "raw_payload": {
                        "prediction_id": prediction.id,
                        "prediction_trader_id": trader.id,
                    },
                }
            )
            if pick_id:
                saved += 1
        self._rebuild_internal_leaderboard_sync()
        return saved

    async def update_trader_pick_result(
        self,
        trader_pick_id: int | None = None,
        market_id: str | None = None,
        market: dict[str, Any] | None = None,
        final_result: str | None = None,
        status: str | None = None,
    ) -> int:
        return await asyncio.to_thread(
            self._update_trader_pick_result_sync,
            trader_pick_id,
            market_id,
            market,
            final_result,
            status,
        )

    def _update_trader_pick_result_sync(
        self,
        trader_pick_id: int | None = None,
        market_id: str | None = None,
        market: dict[str, Any] | None = None,
        final_result: str | None = None,
        status: str | None = None,
    ) -> int:
        resolved_status = status
        winner = final_result
        notes_status = None
        if market:
            resolution = self._resolve_market(market)
            if not resolution:
                return 0
            notes_status, winner = resolution
            resolved_status = notes_status

        if not resolved_status:
            return 0

        updated_wallets: set[str] = set()
        with SessionLocal() as db:
            query = db.query(TraderPick).filter(TraderPick.status == STATUS_PENDING)
            if trader_pick_id:
                query = query.filter(TraderPick.id == trader_pick_id)
            elif market_id:
                query = query.filter(TraderPick.market_id == str(market_id))
            else:
                return 0

            rows = query.all()
            for row in rows:
                row.resolved_at = datetime.utcnow()
                row.final_result = winner
                if resolved_status == STATUS_VOID:
                    row.status = STATUS_VOID
                    row.won = None
                else:
                    row.status = STATUS_WIN if self._same_outcome(row.pick_side, winner) else STATUS_LOSS
                    row.won = row.status == STATUS_WIN
                updated_wallets.add(row.wallet_address)
            db.commit()

        for wallet in updated_wallets:
            self._update_internal_leaderboard_for_wallet_sync(wallet)
        return len(updated_wallets)

    async def rebuild_internal_leaderboard(self) -> None:
        await asyncio.to_thread(self._rebuild_internal_leaderboard_sync)

    def _rebuild_internal_leaderboard_sync(self) -> None:
        with SessionLocal() as db:
            wallets = [row[0] for row in db.query(TraderPick.wallet_address).distinct().all() if row[0]]
        for wallet in wallets:
            self._update_internal_leaderboard_for_wallet_sync(wallet)

    async def update_internal_leaderboard_for_wallet(self, wallet_address: str) -> None:
        await asyncio.to_thread(self._update_internal_leaderboard_for_wallet_sync, wallet_address)

    def _update_internal_leaderboard_for_wallet_sync(self, wallet_address: str) -> None:
        wallet = (wallet_address or "").lower()
        if not wallet:
            return

        with SessionLocal() as db:
            picks = (
                db.query(TraderPick)
                .filter(func.lower(TraderPick.wallet_address) == wallet)
                .order_by(TraderPick.created_at.asc())
                .all()
            )
            if not picks:
                return

            sports = sorted({pick.sport or "unknown" for pick in picks})
            market_types = sorted({pick.market_type or UNKNOWN for pick in picks})
            scopes: list[tuple[str, str]] = [(ALL_SCOPE, ALL_SCOPE)]
            scopes.extend((sport, ALL_SCOPE) for sport in sports)
            scopes.extend((ALL_SCOPE, market_type) for market_type in market_types)
            scopes.extend((sport, market_type) for sport in sports for market_type in market_types)

            for sport, market_type in scopes:
                scoped = [
                    pick
                    for pick in picks
                    if (sport == ALL_SCOPE or (pick.sport or "unknown") == sport)
                    and (market_type == ALL_SCOPE or (pick.market_type or UNKNOWN) == market_type)
                ]
                if not scoped:
                    continue

                stats = self._calculate_stats_from_picks(scoped)
                row = (
                    db.query(InternalTraderLeaderboard)
                    .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                    .filter(InternalTraderLeaderboard.sport == sport)
                    .filter(InternalTraderLeaderboard.market_type == market_type)
                    .first()
                )
                if not row:
                    row = InternalTraderLeaderboard(
                        wallet_address=wallet,
                        sport=sport,
                        market_type=market_type,
                        created_at=datetime.utcnow(),
                    )
                    db.add(row)

                row.username = stats["username"]
                row.total_picks = stats["total_picks"]
                row.wins = stats["wins"]
                row.losses = stats["losses"]
                row.voids = stats["voids"]
                row.win_rate = stats["win_rate"]
                row.roi_estimated = stats["roi_estimated"]
                row.avg_entry_price = stats["avg_entry_price"]
                row.avg_smart_money_score = stats["avg_smart_money_score"]
                row.avg_consensus_percentage = stats["avg_consensus_percentage"]
                row.current_streak = stats["current_streak"]
                row.best_streak = stats["best_streak"]
                row.worst_streak = stats["worst_streak"]
                row.last_pick_at = stats["last_pick_at"]
                row.last_win_at = stats["last_win_at"]
                row.last_loss_at = stats["last_loss_at"]
                row.active = True
                row.updated_at = datetime.utcnow()

            db.commit()

    async def get_top_internal_traders(
        self,
        sport: str | None = None,
        market_type: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        return await asyncio.to_thread(self._get_top_internal_traders_sync, sport, market_type, limit)

    def _get_top_internal_traders_sync(
        self,
        sport: str | None = None,
        market_type: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        self._rebuild_internal_leaderboard_sync()
        sport_scope = sport or ALL_SCOPE
        market_scope = market_type or ALL_SCOPE
        with SessionLocal() as db:
            rows = (
                db.query(InternalTraderLeaderboard)
                .filter(InternalTraderLeaderboard.sport == sport_scope)
                .filter(InternalTraderLeaderboard.market_type == market_scope)
                .filter(InternalTraderLeaderboard.active.is_(True))
                .all()
            )

        ranked = [self._with_latest_pick(self._row_to_dict(row)) for row in rows if row.wins + row.losses >= 2]
        promising = [self._with_latest_pick(self._row_to_dict(row)) for row in rows if row.wins + row.losses == 1]
        ranked.sort(key=self._ranking_sort_key, reverse=True)
        promising.sort(key=self._ranking_sort_key, reverse=True)
        return {
            "sport": sport_scope,
            "market_type": market_scope,
            "top": ranked[:limit],
            "promising": promising[:5],
        }

    async def get_top_traders_by_sport(self, sport: str, limit: int = 10) -> dict[str, Any]:
        return await self.get_top_internal_traders(sport=sport, limit=limit)

    async def get_top_traders_by_market_type(self, market_type: str, limit: int = 10) -> dict[str, Any]:
        return await self.get_top_internal_traders(market_type=market_type, limit=limit)

    async def get_trader_profile(self, wallet_address: str) -> dict[str, Any] | None:
        return await asyncio.to_thread(self._get_trader_profile_sync, wallet_address)

    def _get_trader_profile_sync(self, wallet_address: str) -> dict[str, Any] | None:
        wallet = (wallet_address or "").lower().strip()
        if not wallet:
            return None
        self._update_internal_leaderboard_for_wallet_sync(wallet)
        with SessionLocal() as db:
            general = (
                db.query(InternalTraderLeaderboard)
                .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                .filter(InternalTraderLeaderboard.sport == ALL_SCOPE)
                .filter(InternalTraderLeaderboard.market_type == ALL_SCOPE)
                .first()
            )
            if not general:
                return None
            by_sport = (
                db.query(InternalTraderLeaderboard)
                .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                .filter(InternalTraderLeaderboard.sport != ALL_SCOPE)
                .filter(InternalTraderLeaderboard.market_type == ALL_SCOPE)
                .order_by(InternalTraderLeaderboard.wins.desc(), InternalTraderLeaderboard.total_picks.desc())
                .all()
            )
            by_market = (
                db.query(InternalTraderLeaderboard)
                .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                .filter(InternalTraderLeaderboard.sport == ALL_SCOPE)
                .filter(InternalTraderLeaderboard.market_type != ALL_SCOPE)
                .order_by(InternalTraderLeaderboard.wins.desc(), InternalTraderLeaderboard.total_picks.desc())
                .all()
            )
            recent = (
                db.query(TraderPick)
                .filter(func.lower(TraderPick.wallet_address) == wallet)
                .order_by(TraderPick.created_at.desc())
                .limit(8)
                .all()
            )

        return {
            "general": self._row_to_dict(general),
            "by_sport": [self._row_to_dict(row) for row in by_sport],
            "by_market": [self._row_to_dict(row) for row in by_market],
            "recent_picks": [self._pick_to_dict(row) for row in recent],
        }

    async def get_trader_recent_picks(self, wallet_address: str, limit: int = 10) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._get_trader_recent_picks_sync, wallet_address, limit)

    def _get_trader_recent_picks_sync(self, wallet_address: str, limit: int = 10) -> list[dict[str, Any]]:
        with SessionLocal() as db:
            rows = (
                db.query(TraderPick)
                .filter(func.lower(TraderPick.wallet_address) == wallet_address.lower())
                .order_by(TraderPick.created_at.desc())
                .limit(limit)
                .all()
            )
        return [self._pick_to_dict(row) for row in rows]

    async def calculate_trader_win_rate(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> float:
        return await asyncio.to_thread(self._calculate_trader_win_rate_sync, wallet_address, sport, market_type)

    def _calculate_trader_win_rate_sync(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> float:
        stats = self._calculate_wallet_scope_stats(wallet_address, sport, market_type)
        return stats["win_rate"]

    async def calculate_trader_roi(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> float:
        return await asyncio.to_thread(self._calculate_trader_roi_sync, wallet_address, sport, market_type)

    def _calculate_trader_roi_sync(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> float:
        stats = self._calculate_wallet_scope_stats(wallet_address, sport, market_type)
        return stats["roi_estimated"]

    async def calculate_trader_streaks(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> dict[str, int]:
        return await asyncio.to_thread(self._calculate_trader_streaks_sync, wallet_address, sport, market_type)

    def _calculate_trader_streaks_sync(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> dict[str, int]:
        stats = self._calculate_wallet_scope_stats(wallet_address, sport, market_type)
        return {
            "current_streak": stats["current_streak"],
            "best_streak": stats["best_streak"],
            "worst_streak": stats["worst_streak"],
        }

    async def get_winning_traders_watchlist(self) -> list[dict[str, Any]]:
        return await asyncio.to_thread(self._get_winning_traders_watchlist_sync)

    def _get_winning_traders_watchlist_sync(self) -> list[dict[str, Any]]:
        self._rebuild_internal_leaderboard_sync()
        min_picks = int(os.getenv("WINNING_TRADER_MIN_PICKS", "2"))
        min_win_rate = safe_float(os.getenv("WINNING_TRADER_MIN_WIN_RATE"), 65.0)
        require_positive_roi = os.getenv("WINNING_TRADER_REQUIRE_POSITIVE_ROI", "true").lower() == "true"

        with SessionLocal() as db:
            rows = (
                db.query(InternalTraderLeaderboard)
                .filter(InternalTraderLeaderboard.sport == ALL_SCOPE)
                .filter(InternalTraderLeaderboard.market_type == ALL_SCOPE)
                .filter(InternalTraderLeaderboard.active.is_(True))
                .all()
            )

        watchlist = []
        for row in rows:
            closed = row.wins + row.losses
            if closed < min_picks:
                continue
            if row.win_rate < min_win_rate:
                continue
            if require_positive_roi and row.roi_estimated <= 0:
                continue
            if row.current_streak < -2:
                continue
            watchlist.append(self._row_to_dict(row))
        watchlist.sort(key=self._ranking_sort_key, reverse=True)
        return watchlist

    async def get_internal_confidence_score(
        self,
        wallet_address: str | None,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> float:
        return await asyncio.to_thread(self._get_internal_confidence_score_sync, wallet_address, sport, market_type)

    def _get_internal_confidence_score_sync(
        self,
        wallet_address: str | None,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> float:
        if not wallet_address:
            return 1.0
        wallet = wallet_address.lower()
        sport_scope = sport or ALL_SCOPE
        market_scope = market_type or ALL_SCOPE
        with SessionLocal() as db:
            record = (
                db.query(InternalTraderLeaderboard)
                .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                .filter(InternalTraderLeaderboard.sport == sport_scope)
                .filter(InternalTraderLeaderboard.market_type == market_scope)
                .first()
            )
            if not record and sport:
                record = (
                    db.query(InternalTraderLeaderboard)
                    .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                    .filter(InternalTraderLeaderboard.sport == sport_scope)
                    .filter(InternalTraderLeaderboard.market_type == ALL_SCOPE)
                    .first()
                )
            if not record:
                record = (
                    db.query(InternalTraderLeaderboard)
                    .filter(func.lower(InternalTraderLeaderboard.wallet_address) == wallet)
                    .filter(InternalTraderLeaderboard.sport == ALL_SCOPE)
                    .filter(InternalTraderLeaderboard.market_type == ALL_SCOPE)
                    .first()
                )
        if not record:
            return 1.0
        closed = record.wins + record.losses
        # Con prior Beta(2,2) ya no hace falta el early-return cuando closed=0:
        # 0-0 → 0.5 (neutral) y el confidence base se queda en ~0.97, no en 1.0.
        # Mantenemos el early-return solo si el record realmente no tiene actividad
        # (defensa contra wallets recién insertadas).
        if closed <= 0 and (record.total_picks or 0) <= 0:
            return 1.0

        # Beta-Binomial smoothing — el mismo que aplica WalletPerformanceService.
        # Reimportamos para no acoplar módulos circularmente.
        from services.wallet_performance import _smoothed_win_rate

        smoothed_wr = _smoothed_win_rate(record.wins, record.losses)
        sample = self._sample_confidence(max(closed, 0))
        win_component = max(0.0, min(smoothed_wr / 100.0, 1.0))
        roi_component = max(0.0, min((record.roi_estimated + 50.0) / 150.0, 1.0))
        streak_component = 0.1 if record.current_streak > 0 else -0.1 if record.current_streak < -1 else 0.0
        confidence = (
            0.75
            + (win_component * 0.45 * sample)
            + (roi_component * 0.25 * sample)
            + streak_component
        )
        return max(0.65, min(confidence, 1.85))

    def format_leaderboard(self, data: dict[str, Any]) -> str:
        sport = data.get("sport") or ALL_SCOPE
        market_type = data.get("market_type") or ALL_SCOPE
        top = data.get("top") or []
        promising = data.get("promising") or []
        title = self._leaderboard_title(sport, market_type)

        if not top and not promising:
            return "Aún no tengo suficiente historial interno para generar este ranking."

        lines = [
            title,
            "",
            "Top traders según señales guardadas por el bot:",
        ]
        if top:
            for index, trader in enumerate(top, start=1):
                lines.extend(
                    [
                        "",
                        f"{index}. {trader['username'] or short_wallet(trader['wallet_address'])}",
                        f"Wallet: {short_wallet(trader['wallet_address'])}",
                        f"Récord: {trader['wins']}-{trader['losses']}",
                        f"Win Rate: {trader['win_rate']:.1f}%",
                        f"ROI estimado: {trader['roi_estimated']:+.1f}%",
                        f"Racha: {self._format_streak(trader['current_streak'])}",
                    ]
                )
                if trader.get("last_pick_label"):
                    lines.append(f"Último pick: {trader['last_pick_label']}")
        else:
            lines.append("")
            lines.append("Todavía no hay traders con mínimo 2 picks cerrados.")

        if promising:
            lines.extend(["", "Traders prometedores:"])
            for trader in promising[:5]:
                lines.append(
                    f"- {trader['username'] or short_wallet(trader['wallet_address'])}: "
                    f"{trader['wins']}-{trader['losses']} | Win Rate {trader['win_rate']:.1f}%"
                )

        lines.extend(
            [
                "",
                "Filtros disponibles:",
                "/traders_mlb",
                "/traders_lmb",
                "/traders_mlb_ou",
                "/traders_lmb_ou",
                "/traders_soccer",
                "/traders_fifa",
            ]
        )
        return "\n".join(lines)

    def format_trader_profile(self, profile: dict[str, Any] | None) -> str:
        if not profile:
            return "No encontré historial interno para esa wallet."

        general = profile["general"]
        lines = [
            "👤 PERFIL DEL TRADER",
            "",
            "Wallet:",
            short_wallet(general["wallet_address"]),
            "",
            "Username:",
            general["username"] or "Sin nombre",
            "",
            "Récord general:",
            f"{general['wins']}-{general['losses']}",
            "",
            "Win Rate:",
            f"{general['win_rate']:.1f}%",
            "",
            "ROI estimado:",
            f"{general['roi_estimated']:+.1f}%",
            "",
            "Por deporte:",
        ]
        by_sport = [row for row in profile.get("by_sport") or [] if row["wins"] + row["losses"] > 0]
        if not by_sport:
            lines.append("Sin deportes cerrados todavía.")
        else:
            for row in by_sport[:8]:
                label = SPORT_LABELS.get(row["sport"], row["sport"].upper())
                lines.append(f"{label}: {row['wins']}-{row['losses']}")

        lines.extend(["", "Por mercado:"])
        by_market = [row for row in profile.get("by_market") or [] if row["wins"] + row["losses"] > 0]
        if not by_market:
            lines.append("Sin mercados cerrados todavía.")
        else:
            for row in by_market[:8]:
                label = MARKET_LABELS.get(row["market_type"], row["market_type"])
                lines.append(f"{label}: {row['wins']}-{row['losses']}")

        lines.extend(["", "Últimos picks:"])
        recent = profile.get("recent_picks") or []
        if not recent:
            lines.append("Todavía no hay picks guardados.")
        else:
            for pick in recent[:6]:
                lines.append(self._format_pick_line(pick))

        return "\n".join(lines)

    def _calculate_wallet_scope_stats(
        self,
        wallet_address: str,
        sport: str | None = None,
        market_type: str | None = None,
    ) -> dict[str, Any]:
        wallet = wallet_address.lower()
        with SessionLocal() as db:
            query = db.query(TraderPick).filter(func.lower(TraderPick.wallet_address) == wallet)
            if sport:
                query = query.filter(func.lower(TraderPick.sport) == sport.lower())
            if market_type:
                query = query.filter(TraderPick.market_type == market_type)
            rows = query.order_by(TraderPick.created_at.asc()).all()
        return self._calculate_stats_from_picks(rows)

    @staticmethod
    def _calculate_stats_from_picks(picks: list[TraderPick]) -> dict[str, Any]:
        wins = [pick for pick in picks if pick.status == STATUS_WIN]
        losses = [pick for pick in picks if pick.status == STATUS_LOSS]
        voids = [pick for pick in picks if pick.status == STATUS_VOID]
        closed = wins + losses
        entry_prices = [pick.entry_price for pick in picks if pick.entry_price is not None]
        roi_values = [
            InternalLeaderboardService._pick_roi(pick)
            for pick in closed
            if InternalLeaderboardService._pick_roi(pick) is not None
        ]
        scores = [safe_float(pick.smart_money_score) for pick in picks]
        consensus = [safe_float(pick.consensus_percentage) for pick in picks]
        streaks = InternalLeaderboardService._calculate_streak_values(picks)
        last_pick = max((pick.created_at for pick in picks if pick.created_at), default=None)
        last_win = max((pick.resolved_at or pick.created_at for pick in wins), default=None)
        last_loss = max((pick.resolved_at or pick.created_at for pick in losses), default=None)
        latest_named = max(picks, key=lambda pick: pick.created_at or datetime.min)

        return {
            "username": latest_named.username,
            "total_picks": len(picks),
            "wins": len(wins),
            "losses": len(losses),
            "voids": len(voids),
            "win_rate": (len(wins) / len(closed) * 100.0) if closed else 0.0,
            "roi_estimated": (sum(roi_values) / len(roi_values) * 100.0) if roi_values else 0.0,
            "avg_entry_price": (sum(entry_prices) / len(entry_prices)) if entry_prices else 0.0,
            "avg_smart_money_score": (sum(scores) / len(scores)) if scores else 0.0,
            "avg_consensus_percentage": (sum(consensus) / len(consensus)) if consensus else 0.0,
            "current_streak": streaks["current_streak"],
            "best_streak": streaks["best_streak"],
            "worst_streak": streaks["worst_streak"],
            "last_pick_at": last_pick,
            "last_win_at": last_win,
            "last_loss_at": last_loss,
        }

    @staticmethod
    def _calculate_streak_values(picks: list[TraderPick]) -> dict[str, int]:
        closed = [
            pick
            for pick in picks
            if pick.status in {STATUS_WIN, STATUS_LOSS}
        ]
        closed.sort(key=lambda pick: pick.resolved_at or pick.created_at or datetime.min)
        best_win = 0
        worst_loss = 0
        current_win = 0
        current_loss = 0
        current_streak = 0

        for pick in closed:
            if pick.status == STATUS_WIN:
                current_win += 1
                current_loss = 0
                best_win = max(best_win, current_win)
                current_streak = current_win
            else:
                current_loss += 1
                current_win = 0
                worst_loss = max(worst_loss, current_loss)
                current_streak = -current_loss
        return {
            "current_streak": current_streak,
            "best_streak": best_win,
            "worst_streak": -worst_loss,
        }

    @staticmethod
    def _pick_roi(pick: TraderPick) -> float | None:
        if pick.status == STATUS_VOID:
            return 0.0
        if pick.entry_price is None or pick.entry_price <= 0:
            return None
        if pick.status == STATUS_WIN:
            return (1.0 - pick.entry_price) / pick.entry_price
        if pick.status == STATUS_LOSS:
            return -1.0
        return None

    @staticmethod
    def _resolve_market(market: dict[str, Any]) -> tuple[str, str | None] | None:
        resolution_status = str(market.get("umaResolutionStatus") or "").lower()
        if any(word in resolution_status for word in ["cancel", "invalid"]):
            return (STATUS_VOID, None)

        is_final_or_proposed = (
            bool(market.get("closed"))
            or bool(market.get("archived"))
            or resolution_status in {"proposed", "resolved"}
        )
        if not is_final_or_proposed:
            return None

        winner = InternalLeaderboardService._winning_outcome(market)
        if not winner:
            if not market.get("closed") and not market.get("archived"):
                return None
            return (STATUS_VOID, None)
        return (STATUS_WIN, winner)

    @staticmethod
    def _winning_outcome(market: dict[str, Any]) -> str | None:
        outcomes = parse_json_value(market.get("outcomes"), fallback=[])
        prices = parse_json_value(market.get("outcomePrices"), fallback=[])
        if not isinstance(outcomes, list) or not isinstance(prices, list):
            return None
        if len(outcomes) != len(prices) or not outcomes:
            return None
        numeric_prices = [safe_float(price, default=-1.0) for price in prices]
        max_price = max(numeric_prices)
        if max_price < 0.98:
            return None
        return str(outcomes[numeric_prices.index(max_price)])

    @staticmethod
    def _same_outcome(left: str | None, right: str | None) -> bool:
        return str(left or "").strip().lower() == str(right or "").strip().lower()

    @staticmethod
    def _row_to_dict(row: InternalTraderLeaderboard) -> dict[str, Any]:
        return {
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
            "avg_entry_price": row.avg_entry_price,
            "avg_smart_money_score": row.avg_smart_money_score,
            "avg_consensus_percentage": row.avg_consensus_percentage,
            "current_streak": row.current_streak,
            "best_streak": row.best_streak,
            "worst_streak": row.worst_streak,
            "last_pick_at": row.last_pick_at,
            "last_win_at": row.last_win_at,
            "last_loss_at": row.last_loss_at,
            "sample_confidence": InternalLeaderboardService._sample_confidence(row.wins + row.losses),
        }

    def _with_latest_pick(self, row: dict[str, Any]) -> dict[str, Any]:
        with SessionLocal() as db:
            query = db.query(TraderPick).filter(
                func.lower(TraderPick.wallet_address) == row["wallet_address"].lower()
            )
            if row["sport"] != ALL_SCOPE:
                query = query.filter(TraderPick.sport == row["sport"])
            if row["market_type"] != ALL_SCOPE:
                query = query.filter(TraderPick.market_type == row["market_type"])
            pick = query.order_by(TraderPick.created_at.desc()).first()
        if pick:
            row["last_pick_label"] = f"{pick.humanized_pick or pick.pick_label} {pick.game_name}"
        return row

    @staticmethod
    def _pick_to_dict(row: TraderPick) -> dict[str, Any]:
        return {
            "id": row.id,
            "created_at": row.created_at,
            "resolved_at": row.resolved_at,
            "wallet_address": row.wallet_address,
            "username": row.username,
            "sport": row.sport,
            "market_type": row.market_type,
            "game_name": row.game_name,
            "market_id": row.market_id,
            "pick_side": row.pick_side,
            "pick_label": row.pick_label,
            "humanized_pick": row.humanized_pick,
            "entry_price": row.entry_price,
            "entry_amount": row.entry_amount,
            "status": row.status,
            "final_result": row.final_result,
            "smart_money_score": row.smart_money_score,
            "consensus_percentage": row.consensus_percentage,
        }

    @staticmethod
    def _ranking_sort_key(row: dict[str, Any]) -> tuple[float, float, int, int, float]:
        closed = row["wins"] + row["losses"]
        confidence = InternalLeaderboardService._sample_confidence(closed)
        adjusted_win_rate = row["win_rate"] * confidence
        adjusted_roi = row["roi_estimated"] * confidence
        return (
            adjusted_win_rate,
            adjusted_roi,
            row["wins"],
            closed,
            row["avg_smart_money_score"],
        )

    @staticmethod
    def _sample_confidence(closed_picks: int) -> float:
        if closed_picks <= 0:
            return 0.0
        if closed_picks == 1:
            return 0.25
        if closed_picks <= 5:
            return 0.55
        if closed_picks <= 20:
            return 0.80
        return 1.0

    @staticmethod
    def _leaderboard_title(sport: str, market_type: str) -> str:
        if sport == "mlb" and market_type == OVER_UNDER:
            return "📈 TOP TRADERS MLB OVER / UNDER"
        if sport == "lmb" and market_type == OVER_UNDER:
            return "📈 TOP TRADERS LMB OVER / UNDER"
        if sport != ALL_SCOPE:
            return f"🏆 TOP TRADERS {SPORT_LABELS.get(sport, sport.upper())}"
        if market_type != ALL_SCOPE:
            return f"🏆 TOP TRADERS {MARKET_LABELS.get(market_type, market_type)}"
        return "🏆 MI LEADERBOARD SMART MONEY"

    @staticmethod
    def _format_streak(value: int) -> str:
        if value > 0:
            return f"W{value}"
        if value < 0:
            return f"L{abs(value)}"
        return "N/D"

    @staticmethod
    def _format_pick_line(pick: dict[str, Any]) -> str:
        status = {
            STATUS_PENDING: "⏳",
            STATUS_WIN: "✅",
            STATUS_LOSS: "❌",
            STATUS_VOID: "⚪",
        }.get(pick.get("status"), "•")
        label = pick.get("humanized_pick") or pick.get("pick_label") or pick.get("pick_side")
        return f"{status} {label} | {pick.get('game_name') or 'Mercado'}"

    @staticmethod
    def _fallback_signal_id(data: dict[str, Any]) -> str:
        raw = "|".join(
            str(data.get(key) or "")
            for key in ["wallet_address", "market_id", "condition_id", "pick_side", "game_name"]
        )
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]

    @staticmethod
    def _nullable_float(value: Any, default: float | None = None) -> float | None:
        if value is None or value == "":
            return default
        return safe_float(value)
