"""Recording: wraps a world's ports and captures what an episode reads."""

from __future__ import annotations

import dataclasses
import json
import threading
from datetime import datetime
from decimal import Decimal
from pathlib import Path
from typing import Any, Literal

from pmfa.config import Config
from pmfa.errors import NotFound, PmfaError
from pmfa.models.cassette import Cassette
from pmfa.ports import Evidence, Exchange, Executor, Knowledge, StateStore, World
from pmfa.records.decision import OrderIntent, OrderResult, ReviewCard
from pmfa.records.episode import EpisodeRecord
from pmfa.records.evidence import (
    Document,
    EventHit,
    LedgerHit,
    Origin,
    Passage,
    RetrievedPassage,
    ScheduledEvent,
    Trigger,
)
from pmfa.records.forecast import Forecast
from pmfa.records.market import (
    Balance,
    Candle,
    Event,
    Market,
    OrderBook,
    Position,
    Series,
    Side,
)
from pmfa.records.roles import RejectionBrief
from pmfa.world.recorded import (
    RecordedEquityPoint,
    RecordedKnowledgeCall,
    RecordedRejection,
    RecordedSettlement,
    RecordedWorldFile,
    knowledge_arguments,
    save_recorded_world,
)

# --------------------------------------------------------------------------- the ports


class _RecordingExchange:
    """The ``Exchange`` port, passing every read through and remembering the answer."""

    def __init__(self, recording: Recording, inner: Exchange) -> None:
        self._r = recording
        self._inner = inner

    def get_series(self, series_ticker: str) -> Series:
        series = self._inner.get_series(series_ticker)
        self._r._add_series(series)
        return series

    def list_events(self, series_ticker: str, *, include_closed: bool = False) -> list[Event]:
        events = self._inner.list_events(series_ticker, include_closed=include_closed)
        for event in events:
            self._r._add_event(event)
        return events

    def get_event(self, event_ticker: str) -> Event:
        event = self._inner.get_event(event_ticker)
        self._r._add_event(event)
        return event

    def get_market(self, ticker: str) -> Market:
        market = self._inner.get_market(ticker)
        if market.event_ticker not in self._r._events:
            self._r._add_event(self._inner.get_event(market.event_ticker))
        return market

    def get_order_book(self, ticker: str) -> OrderBook:
        book = self._inner.get_order_book(ticker)
        with self._r._lock:
            self._r._books.setdefault(ticker, book)
        return book

    def get_candles(
        self, ticker: str, *, start: datetime, end: datetime, interval_minutes: int
    ) -> list[Candle]:
        candles = self._inner.get_candles(
            ticker, start=start, end=end, interval_minutes=interval_minutes
        )
        with self._r._lock:
            held = self._r._candles.setdefault(ticker, {})
            for c in candles:
                held.setdefault((c.interval_minutes, c.end_ts), c)
        return candles

    def liquidity_dollars(self, ticker: str, side: Side) -> Decimal:
        dollars = self._inner.liquidity_dollars(ticker, side)
        with self._r._lock:
            self._r._liquidity.setdefault(ticker, {}).setdefault(side, dollars)
        return dollars

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordingExecutor:
    """The ``Executor`` port: orders pass through; the books orders meet are remembered."""

    def __init__(self, recording: Recording, inner: Executor) -> None:
        self._r = recording
        self._inner = inner
        self.simulated = inner.simulated

    def balance(self) -> Balance:
        return self._inner.balance()

    def positions(self, event_ticker: str | None = None) -> list[Position]:
        return self._inner.positions(event_ticker)

    def execution_book(self, ticker: str) -> OrderBook:
        book = self._inner.execution_book(ticker)
        with self._r._lock:
            self._r._execution_books.setdefault(ticker, book)
        return book

    def place(self, intent: OrderIntent) -> OrderResult:
        fill_books = getattr(self._inner, "fill_books", None)
        if callable(fill_books):
            try:
                book = fill_books(intent.market_ticker)
            except PmfaError:
                pass
            else:
                with self._r._lock:
                    self._r._fill_books.setdefault(intent.market_ticker, book)
        return self._inner.place(intent)

    def find_order(self, intent: OrderIntent) -> OrderResult | None:
        return self._inner.find_order(intent)

    def cancel_all(self) -> int:
        return self._inner.cancel_all()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordingEvidence:
    """The ``Evidence`` port, remembering every document and calendar entry returned."""

    def __init__(self, recording: Recording, inner: Evidence) -> None:
        self._r = recording
        self._inner = inner

    def documents(
        self, *, as_of: datetime, published_after: datetime | None = None
    ) -> list[Document]:
        docs = self._inner.documents(as_of=as_of, published_after=published_after)
        for doc in docs:
            self._r._add_document(doc)
        return docs

    def get_document(self, doc_id: str, *, as_of: datetime) -> Document:
        doc = self._inner.get_document(doc_id, as_of=as_of)
        self._r._add_document(doc)
        return doc

    def scheduled_events(self, *, start: datetime, end: datetime) -> list[ScheduledEvent]:
        entries = self._inner.scheduled_events(start=start, end=end)
        with self._r._lock:
            for s in entries:
                self._r._scheduled.setdefault(s.scheduled_event_id, s)
        return entries

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordingKnowledge:
    """The ``Knowledge`` port, recording each call's arguments and results in order."""

    def __init__(self, recording: Recording, inner: Knowledge) -> None:
        self._r = recording
        self._inner = inner

    def _record(self, method: str, results: list[Any], **arguments: Any) -> None:
        call = RecordedKnowledgeCall(
            method=method,  # type: ignore[arg-type]
            arguments=knowledge_arguments(method, **arguments),
            results=[r.model_dump(mode="json") for r in results],
        )
        with self._r._lock:
            self._r._knowledge.append(call)

    def search_events(self, query: str, *, as_of: datetime, k: int = 5) -> list[EventHit]:
        hits = self._inner.search_events(query, as_of=as_of, k=k)
        self._record("search_events", hits, query=query, as_of=as_of, k=k)
        return hits

    def search_evidence(
        self,
        queries: list[str],
        *,
        as_of: datetime,
        category: str,
        k: int = 8,
        published_after: datetime | None = None,
    ) -> list[RetrievedPassage]:
        hits = self._inner.search_evidence(
            queries, as_of=as_of, category=category, k=k, published_after=published_after
        )
        self._record(
            "search_evidence",
            hits,
            queries=list(queries),
            as_of=as_of,
            category=category,
            k=k,
            published_after=published_after,
        )
        return hits

    def search_ledger(
        self, query: str, *, as_of: datetime, category: str, k: int = 5
    ) -> list[LedgerHit]:
        hits = self._inner.search_ledger(query, as_of=as_of, category=category, k=k)
        self._record("search_ledger", hits, query=query, as_of=as_of, category=category, k=k)
        return hits

    def get_passages(self, passage_ids: list[str], *, as_of: datetime) -> list[Passage]:
        passages = self._inner.get_passages(passage_ids, as_of=as_of)
        self._record("get_passages", passages, passage_ids=list(passage_ids), as_of=as_of)
        return passages

    def origins(self, passages: list[Passage], *, category: str) -> list[Origin]:
        found = self._inner.origins(passages, category=category)
        self._record("origins", found, passages=list(passages), category=category)
        return found

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class _RecordingStore:
    """The ``StateStore`` port, passing everything through."""

    def __init__(self, recording: Recording, inner: StateStore) -> None:
        self._r = recording
        self._inner = inner

    def _prior(self, event_ticker: str) -> None:
        with self._r._lock:
            if event_ticker not in self._r._rejections:
                self._r._rejections[event_ticker] = self._inner.get_rejections(event_ticker)
            if event_ticker not in self._r._forecast_times:
                self._r._forecast_times[event_ticker] = self._inner.last_forecast_time(event_ticker)

    def get_rejections(self, event_ticker: str) -> list[RejectionBrief]:
        self._prior(event_ticker)
        return self._inner.get_rejections(event_ticker)

    def record_rejection(self, episode_id: str, event_ticker: str, claim: str, reason: str) -> None:
        self._prior(event_ticker)
        self._inner.record_rejection(episode_id, event_ticker, claim, reason)

    def last_forecast_time(self, event_ticker: str) -> datetime | None:
        self._prior(event_ticker)
        return self._inner.last_forecast_time(event_ticker)

    def save_forecast(self, forecast: Forecast) -> None:
        self._prior(forecast.event_ticker)
        self._inner.save_forecast(forecast)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


# --------------------------------------------------------------------------- the recording


def _known_part(order: OrderResult, now: datetime) -> OrderResult:
    """``order`` with only the fills dated at or before ``now``."""
    known = [f for f in order.fills if f.filled_at <= now]
    return order if len(known) == len(order.fills) else order.model_copy(update={"fills": known})


def config_overrides(config: Config) -> dict[str, Any]:
    """``config`` as its differences from the defaults, as plain JSON by section and field."""
    default = Config().model_dump(mode="json")
    current = config.model_dump(mode="json")
    overrides: dict[str, Any] = {}
    for section, fields in current.items():
        changed = {k: v for k, v in fields.items() if default[section].get(k) != v}
        if changed:
            overrides[section] = changed
    return overrides


class Recording:
    """Wraps a world so that everything an episode reads is captured."""

    def __init__(self, world: World) -> None:
        self.inner = world
        self._lock = threading.RLock()
        self._series: dict[str, Series] = {}
        self._events: dict[str, Event] = {}
        self._books: dict[str, OrderBook] = {}
        self._execution_books: dict[str, OrderBook] = {}
        self._fill_books: dict[str, OrderBook] = {}
        self._liquidity: dict[str, dict[Side, Decimal]] = {}
        self._candles: dict[str, dict[tuple[int, datetime], Candle]] = {}
        self._documents: dict[str, Document] = {}
        self._scheduled: dict[str, ScheduledEvent] = {}
        self._knowledge: list[RecordedKnowledgeCall] = []
        self._rejections: dict[str, list[RejectionBrief]] = {}
        self._forecast_times: dict[str, datetime | None] = {}

        # The starting state, as of the clock's time.
        store = world.store
        now = self._now = world.clock.now()
        self._stage = store.get_stage().stage
        self._halted = store.get_halt().halted
        self._ledger = [
            e
            for e in store.ledger()
            if e.resolved_at is not None and e.resolved_at <= now and e.as_of <= now
        ]
        self._orders = [
            _known_part(o, now) for o in store.list_orders() if (o.outcome_at or o.placed_at) <= now
        ]
        self._settlements = [
            RecordedSettlement(market_ticker=t, result=r, settled_at=at)
            for t, r, at in store.list_settlements()
            if at <= now
        ]
        self._equity = [
            RecordedEquityPoint(at=t, equity=e) for t, e in store.equity_series() if t <= now
        ]
        bankroll = getattr(world.executor, "bankroll", None)
        self._bankroll: Decimal = (
            Decimal(bankroll) if bankroll is not None else world.executor.balance().equity
        )

        # Record the event and series of every market held through prior fills.
        for ticker in sorted({f.market_ticker for o in self._orders for f in o.fills}):
            self._add_held_market(world.exchange, ticker)

        self.world: World = dataclasses.replace(
            world,
            exchange=_RecordingExchange(self, world.exchange),
            executor=_RecordingExecutor(self, world.executor),
            evidence=_RecordingEvidence(self, world.evidence),
            knowledge=_RecordingKnowledge(self, world.knowledge),
            store=_RecordingStore(self, world.store),
        )

    # -- capture

    def _add_held_market(self, exchange: Exchange, ticker: str) -> None:
        try:
            market = exchange.get_market(ticker)
            event = exchange.get_event(market.event_ticker)
            series = exchange.get_series(event.series_ticker)
        except NotFound:
            return
        self._add_event(event)
        self._add_series(series)

    def _add_series(self, series: Series) -> None:
        with self._lock:
            self._series.setdefault(series.ticker, series)

    def _add_event(self, event: Event) -> None:
        with self._lock:
            self._events.setdefault(event.event_ticker, event)

    def _add_document(self, doc: Document) -> None:
        with self._lock:
            self._documents.setdefault(doc.doc_id, doc)

    # -- the file

    def file(
        self,
        trigger: Trigger,
        *,
        description: str,
        provenance: Literal["hand-made fixture", "recorded"] = "recorded",
    ) -> RecordedWorldFile:
        """Exactly what the episode read, as a recorded world whose as-of time is ``trigger.at``."""
        with self._lock:
            series = dict(self._series)
            for event in self._events.values():
                if event.series_ticker not in series:
                    series[event.series_ticker] = self.inner.exchange.get_series(
                        event.series_ticker
                    )
            return RecordedWorldFile(
                description=description,
                provenance=provenance,
                trigger=trigger,
                series=sorted(series.values(), key=lambda s: s.ticker),
                events=sorted(self._events.values(), key=lambda e: e.event_ticker),
                order_books=dict(sorted(self._books.items())),
                execution_books=dict(sorted(self._execution_books.items())),
                fill_books={
                    t: book
                    for t, book in sorted(self._fill_books.items())
                    if self._execution_books.get(t) != book
                },
                liquidity={
                    t: dict(sorted(sides.items())) for t, sides in sorted(self._liquidity.items())
                },
                candles={
                    t: [held[k] for k in sorted(held)] for t, held in sorted(self._candles.items())
                },
                documents=sorted(
                    self._documents.values(), key=lambda d: (d.published_at, d.doc_id)
                ),
                scheduled_events=sorted(
                    self._scheduled.values(), key=lambda s: (s.scheduled_at, s.scheduled_event_id)
                ),
                ledger=list(self._ledger),
                orders=list(self._orders),
                settlements=list(self._settlements),
                rejections=[
                    RecordedRejection(event_ticker=t, claim=r.claim, reason=r.reason)
                    for t, held in sorted(self._rejections.items())
                    for r in held
                ],
                forecast_times={
                    t: at
                    for t, at in sorted(self._forecast_times.items())
                    if at is not None and at <= self._now
                },
                bankroll=self._bankroll,
                stage=self._stage,
                halted=self._halted,
                config_overrides=config_overrides(self.inner.config),
                mode=self.inner.mode,
                knowledge_calls=list(self._knowledge),
                equity=list(self._equity),
            )


# --------------------------------------------------------------------------- example directories

WORLD_FILE = "world.json"
CASSETTE_FILE = "cassette.json"
EXPECTED_DIR = "expected"
EPISODE_FILE = "episode.json"
CARD_FILE = "review_card.json"


def write_json(path: Path, data: Any) -> Path:
    """Write ``data`` to ``path`` as indented JSON with a trailing newline."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return path


def save_example(
    directory: str | Path,
    file: RecordedWorldFile,
    cassette: Cassette,
    episode: EpisodeRecord,
    card: ReviewCard | None = None,
) -> Path:
    """Write an example directory: inputs, the cassette that replays them, and the outputs."""
    folder = Path(directory)
    folder.mkdir(parents=True, exist_ok=True)
    save_recorded_world(file, folder / WORLD_FILE)
    write_json(folder / CASSETTE_FILE, cassette.model_dump(mode="json"))
    expected = folder / EXPECTED_DIR
    write_json(expected / EPISODE_FILE, episode.model_dump(mode="json"))
    card_path = expected / CARD_FILE
    if card is not None:
        write_json(card_path, card.model_dump(mode="json"))
    elif card_path.exists():
        card_path.unlink()
    return folder


__all__ = [
    "CARD_FILE",
    "CASSETTE_FILE",
    "EPISODE_FILE",
    "EXPECTED_DIR",
    "WORLD_FILE",
    "Recording",
    "config_overrides",
    "save_example",
    "write_json",
]
