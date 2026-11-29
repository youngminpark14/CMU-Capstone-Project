"""The paper executor: simulated immediate-or-cancel limit orders against a book."""

from __future__ import annotations

import math
from collections.abc import Callable
from datetime import datetime
from decimal import ROUND_DOWN, Decimal

from pmfa.config import Config
from pmfa.decision import exact_fee, round_up_cent
from pmfa.errors import ExchangeError, NotFound
from pmfa.execution import portfolio
from pmfa.execution.portfolio import Account
from pmfa.ports import Clock, Exchange, StateStore
from pmfa.records.base import ZERO, stable_id
from pmfa.records.decision import Fill, OrderIntent, OrderResult, OrderStatus
from pmfa.records.market import Balance, OrderBook, Position, Series, Side

BookSource = Callable[[str], OrderBook]
"""Market ticker -> an order book as of now."""


class PaperExecutor:
    """The ``Executor`` port with simulated fills."""

    simulated: bool = True

    def __init__(
        self,
        store: StateStore,
        clock: Clock,
        config: Config,
        exchange: Exchange,
        books: BookSource,
        *,
        bankroll: Decimal | None = None,
        fill_books: BookSource | None = None,
    ) -> None:
        self.store = store
        self.clock = clock
        self.config = config
        self.exchange = exchange
        self.books = books
        self.fill_books = fill_books if fill_books is not None else books
        self.bankroll = Decimal(
            bankroll if bankroll is not None else config.execution.notional_bankroll
        )
        self._series_of_market: dict[str, Series] = {}
        self._event_of_market: dict[str, str] = {}

    # -- the Executor port

    def balance(self) -> Balance:
        """Cash and equity at cost as of the clock's time: a fill counts only from its own time."""
        acct = self.account(as_of=self.clock.now())
        return Balance(cash=acct.cash, equity=acct.equity)

    def positions(self, event_ticker: str | None = None) -> list[Position]:
        """Holdings as of the clock's time: a fill counts only from its own time."""
        acct = self.account(as_of=self.clock.now())
        return portfolio.positions(acct, self._event_of, event_ticker=event_ticker)

    def execution_book(self, ticker: str) -> OrderBook:
        """The book the pipeline decides with at execution, from ``books``."""
        return self.books(ticker)

    def place(self, intent: OrderIntent) -> OrderResult:
        """Fill ``intent`` against the fill book, record it, and mark equity."""
        existing = self.find_order(intent)
        if existing is not None:
            return existing

        now = self.clock.now()
        order_id = stable_id("paper-order", intent.client_order_id)
        base = {
            "order_id": order_id,
            "client_order_id": intent.client_order_id,
            "episode_id": intent.episode_id,
            "market_ticker": intent.market_ticker,
            "side": intent.side,
            "requested_contracts": intent.contracts,
            "limit_price": intent.limit_price,
            "placed_at": now,
        }
        halt = self.store.get_halt()
        if halt.halted:
            return OrderResult(**base, status=OrderStatus.REJECTED, error=f"halted: {halt.reason}")
        if intent.contracts <= 0:
            result = OrderResult(
                **base, status=OrderStatus.REJECTED, error="an order needs at least one contract"
            )
            self.store.save_order(result)
            return result

        book = self.fill_books(intent.market_ticker)
        outcome = max(now, book.as_of)
        fills = self._walk(intent, order_id, book, outcome)
        filled = sum((f.contracts for f in fills), ZERO)
        if filled == 0:
            status = OrderStatus.UNFILLED
        elif filled < intent.contracts:
            status = OrderStatus.PARTIALLY_FILLED
        else:
            status = OrderStatus.FILLED
        result = OrderResult(
            **base,
            status=status,
            fills=fills,
            outcome_at=outcome if outcome > now else None,
        )
        self.store.save_order(result)
        self.mark(outcome)
        return result

    def find_order(self, intent: OrderIntent) -> OrderResult | None:
        """The stored order with ``intent``'s client order id, if there is one."""
        for existing in self.store.list_orders():
            if existing.client_order_id == intent.client_order_id:
                return existing
        return None

    def cancel_all(self) -> int:
        """Nothing rests on a paper account, so nothing is cancelled."""
        return 0

    # -- beyond the port

    def settle(self, market_ticker: str, result: Side, at: datetime) -> None:
        """Record a market's settlement and mark equity."""
        self.store.record_settlement(market_ticker, result, at)
        self.mark(max(at, self.clock.now()))

    def account(self, as_of: datetime | None = None) -> Account:
        """The paper account rebuilt from the stored fills and settlements."""
        return portfolio.account(
            self.store.list_fills(),
            self.store.list_settlements(),
            bankroll=self.bankroll,
            as_of=as_of,
        )

    def mark(self, at: datetime | None = None) -> Decimal:
        """Record an equity point (at ``at``, else now) and return its equity."""
        now = self.clock.now()
        when = at if at is not None else now
        equity = self._record_point(when)
        for t, _ in self.store.equity_series():
            if t > when and t > now:
                self._record_point(t)
        return equity

    # -- internals

    def _record_point(self, at: datetime) -> Decimal:
        """Write the equity point at ``at``, valuing the account as of ``at``, and return it."""
        equity = portfolio.marked_equity(self.account(as_of=at), self._bid)
        self.store.record_equity(at, equity)
        return equity

    def _bid(self, market_ticker: str, side: Side) -> Decimal | None:
        """The best bid for ``side`` now, or ``None`` when there is none or it cannot be read."""
        try:
            book = self.books(market_ticker)
        except (ExchangeError, NotFound):
            return None
        prices = [lvl.price for lvl in book.bids(side) if lvl.contracts > 0]
        return max(prices) if prices else None

    def _walk(
        self, intent: OrderIntent, order_id: str, book: OrderBook, at: datetime
    ) -> list[Fill]:
        """Take whole contracts from ``book`` up to the limit, stamped ``at``."""
        series = self._series(intent.market_ticker)
        remaining = intent.contracts
        taken: list[tuple[Decimal, int]] = []
        for level in sorted(book.asks(intent.side), key=lambda lvl: lvl.price):
            if remaining <= 0 or level.price > intent.limit_price:
                break
            take = min(remaining, math.floor(level.contracts))
            if take <= 0:
                continue
            taken.append((level.price, take))
            remaining -= take
        fees = _order_fees(taken, series)
        return [
            Fill(
                fill_id=stable_id("paper-fill", order_id, i),
                order_id=order_id,
                market_ticker=intent.market_ticker,
                side=intent.side,
                contracts=Decimal(take),
                price=price,
                fee=fee,
                filled_at=at,
                simulated=True,
            )
            for i, ((price, take), fee) in enumerate(zip(taken, fees, strict=True))
        ]

    def _series(self, market_ticker: str) -> Series:
        if market_ticker not in self._series_of_market:
            event = self.exchange.get_event(self._event_of(market_ticker))
            self._series_of_market[market_ticker] = self.exchange.get_series(event.series_ticker)
        return self._series_of_market[market_ticker]

    def _event_of(self, market_ticker: str) -> str:
        if market_ticker not in self._event_of_market:
            self._event_of_market[market_ticker] = self.exchange.get_market(
                market_ticker
            ).event_ticker
        return self._event_of_market[market_ticker]


def _order_fees(taken: list[tuple[Decimal, int]], series: Series) -> list[Decimal]:
    """Taker fees for the fills of one order."""
    if not taken:
        return []
    exact = [
        exact_fee(take, price, series.fee_type, series.fee_multiplier, taker=True)
        for price, take in taken
    ]
    total = round_up_cent(sum(exact, Decimal("0")))
    fees = [fee.quantize(Decimal("0.0001"), rounding=ROUND_DOWN) for fee in exact]
    fees[-1] += total - sum(fees, Decimal("0"))
    return fees


__all__ = ["BookSource", "PaperExecutor"]
