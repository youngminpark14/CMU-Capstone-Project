"""The book a backtest order meets: what the paper executor fills against in backtests."""

from __future__ import annotations

from datetime import datetime, timedelta
from decimal import ROUND_FLOOR
from typing import Literal

from pmfa.config import Config
from pmfa.records.base import ONE, ZERO, Record, UtcTime
from pmfa.records.market import BookLevel, Candle, OrderBook
from pmfa.world.snapshot.store import SnapshotStore

Granularity = Literal["minute", "hour", "none"]


class ExecutionBook(Record):
    """The book an order would meet, the candle it came from, and how fine that candle was."""

    book: OrderBook
    """Dated ``known_at``."""
    candle: Candle | None = None
    granularity: Granularity = "none"
    """``minute``: one-minute candle; ``hour``: hourly fallback; ``none``: empty book."""
    arrival: UtcTime
    """``as_of`` plus the configured latency: when the order reaches the exchange."""
    known_at: UtcTime
    """When all the book shows had happened: candle end, window end, or ``arrival`` if closed."""

    @property
    def coarse(self) -> bool:
        return self.granularity == "hour"


def execution_book(
    store: SnapshotStore, ticker: str, as_of: datetime, config: Config
) -> ExecutionBook:
    """The book an order sent at ``as_of`` meets."""
    arrival = as_of + timedelta(seconds=config.execution.backtest_latency_seconds)
    market = store.get_market(ticker)
    if arrival >= market.close_time:
        return _empty(ticker, arrival, known_at=arrival)
    granularity: Granularity = "minute"
    candle = store.first_candle(ticker, 1, after=arrival, until=arrival + timedelta(minutes=1))
    if candle is None:
        granularity = "hour"
        searched = arrival + timedelta(hours=1)
        candle = store.first_candle(ticker, 60, after=arrival, until=searched)
        if candle is None:
            return _empty(ticker, arrival, known_at=searched)
    found = _empty(ticker, arrival, known_at=candle.end_ts).model_copy(
        update={"candle": candle, "granularity": granularity}
    )
    size = (candle.volume * config.execution.backtest_volume_share).to_integral_value(
        rounding=ROUND_FLOOR
    )
    if size <= 0:
        return found
    yes_bids, no_bids = [], []
    if candle.yes_bid is not None and candle.yes_bid.low > ZERO:
        yes_bids.append(BookLevel(price=candle.yes_bid.low, contracts=size))
    if candle.yes_ask is not None and candle.yes_ask.high < ONE:
        no_bids.append(BookLevel(price=ONE - candle.yes_ask.high, contracts=size))
    book = found.book.model_copy(update={"yes_bids": yes_bids, "no_bids": no_bids})
    return found.model_copy(update={"book": book})


def _empty(ticker: str, arrival: datetime, *, known_at: datetime) -> ExecutionBook:
    return ExecutionBook(
        book=OrderBook(ticker=ticker, as_of=known_at), arrival=arrival, known_at=known_at
    )


__all__ = ["ExecutionBook", "Granularity", "execution_book"]
