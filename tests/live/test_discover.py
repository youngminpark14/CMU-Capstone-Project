"""Any Kalshi ticker: what it names, and a series entry read from the exchange's own data."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

import pytest

from pmfa.config import Config
from pmfa.errors import NotFound
from pmfa.live import ask as ask_module
from pmfa.live.ask import AskError, choose_event, prepare_asked
from pmfa.live.discover import (
    DiscoverError,
    discovered_series,
    infer_increment,
    news_query,
    resolve_ticker,
    weather_station,
)
from pmfa.records.market import Event, Market, MarketStatus, Series, SettlementSource

from .ask_support import ask_config

NOW = datetime(2026, 11, 30, 4, 0, tzinfo=UTC)
NEWS = "https://news.example/rss?q={query}"
TEMP_RULES = (
    "If the maximum temperature recorded at Los Angeles (CLILAX) for Nov 30, 2026, is between "
    "69-70° fahrenheit according to The Weather Company, then the market resolves to Yes."
)


def _market(
    ticker: str,
    *,
    kind: str = "",
    floor: str | None = None,
    cap: str | None = None,
    rules: str = "",
    bid: str | None = "0.40",
    ask: str | None = "0.45",
    close: datetime = NOW + timedelta(hours=29),
) -> Market:
    return Market(
        ticker=ticker,
        event_ticker=ticker.rsplit("-", 1)[0],
        title=ticker,
        status=MarketStatus.OPEN,
        open_time=close - timedelta(days=2),
        close_time=close,
        strike_type=kind,
        floor_strike=Decimal(floor) if floor is not None else None,
        cap_strike=Decimal(cap) if cap is not None else None,
        rules_primary=rules,
        yes_bid=Decimal(bid) if bid is not None else None,
        yes_ask=Decimal(ask) if ask is not None else None,
    )


def temperature_event(day: str = "26NOV30", close: datetime = NOW + timedelta(hours=29)) -> Event:
    ticker = f"KXHIGHLAX-{day}"
    return Event(
        event_ticker=ticker,
        series_ticker="KXHIGHLAX",
        title="Highest temperature in Los Angeles on Nov 30, 2026?",
        markets=[
            _market(f"{ticker}-T67", kind="less", cap="67", rules=TEMP_RULES, close=close),
            _market(f"{ticker}-B67.5", kind="between", floor="67", cap="68", close=close),
            _market(f"{ticker}-B69.5", kind="between", floor="69", cap="70", close=close),
            _market(f"{ticker}-T70", kind="greater", floor="70", close=close),
        ],
    )


def nato_event() -> Event:
    return Event(
        event_ticker="KXNEXTNATOSECGEN-99",
        series_ticker="KXNEXTNATOSECGEN",
        title="Who will be the next Secretary General of NATO?",
        mutually_exclusive=True,
        markets=[_market("KXNEXTNATOSECGEN-99-MFRE"), _market("KXNEXTNATOSECGEN-99-OTHER")],
    )


SERIES = {
    "KXHIGHLAX": Series(
        ticker="KXHIGHLAX",
        title="Highest temperature in Los Angeles",
        category="Climate and Weather",
        frequency="daily",
        fee_type="quadratic",
        fee_multiplier=Decimal(1),
        settlement_sources=[SettlementSource(name="TWC", url="https://weather.com/kalshi")],
    ),
    "KXNEXTNATOSECGEN": Series(
        ticker="KXNEXTNATOSECGEN",
        title="Next NATO Secretary-General",
        category="Elections",
        fee_type="quadratic",
        fee_multiplier=Decimal(1),
    ),
}


class FakeExchange:
    """Series, events and markets by ticker; anything else is not found."""

    def __init__(self, events: list[Event]) -> None:
        self.events = {e.event_ticker: e for e in events}
        self.markets = {m.ticker: m for e in events for m in e.markets}
        self.calls: list[str] = []

    def get_series(self, ticker: str) -> Series:
        self.calls.append(ticker)
        if ticker not in SERIES:
            raise NotFound(ticker)
        return SERIES[ticker]

    def get_event(self, ticker: str) -> Event:
        self.calls.append(ticker)
        if ticker not in self.events:
            raise NotFound(ticker)
        return self.events[ticker]

    def get_market(self, ticker: str) -> Market:
        self.calls.append(ticker)
        if ticker not in self.markets:
            raise NotFound(ticker)
        return self.markets[ticker]

    def list_events(self, series_ticker: str, *, include_closed: bool = False) -> list[Event]:
        self.calls.append(series_ticker)
        return [e for e in self.events.values() if e.series_ticker == series_ticker]


# --------------------------------------------------------------------------- what a ticker names


def test_a_series_event_or_market_ticker_names_its_series_and_what_is_asked() -> None:
    exchange = FakeExchange([temperature_event()])
    series = resolve_ticker(exchange, "kxhighlax")
    assert (series.series, series.event, series.market) == ("KXHIGHLAX", None, None)
    assert series.frequency == "daily"
    event = resolve_ticker(exchange, "KXHIGHLAX-26NOV30")
    assert (event.series, event.event, event.market) == ("KXHIGHLAX", "KXHIGHLAX-26NOV30", None)
    market = resolve_ticker(exchange, "KXHIGHLAX-26NOV30-B69.5")
    assert market.market == "KXHIGHLAX-26NOV30-B69.5" and market.event == "KXHIGHLAX-26NOV30"


def test_a_ticker_kalshi_does_not_list_is_a_plain_error() -> None:
    exchange = FakeExchange([])
    with pytest.raises(DiscoverError, match="no series 'KXNOPE'"):
        resolve_ticker(exchange, "KXNOPE")
    with pytest.raises(DiscoverError, match="no series, event or market 'KXNOPE-1'"):
        resolve_ticker(exchange, "KXNOPE-1")


# --------------------------------------------------------------------------- the series entry


def test_a_temperature_series_becomes_a_whole_degree_ladder_with_its_station() -> None:
    found = discovered_series(SERIES["KXHIGHLAX"], temperature_event(), news_template=NEWS)
    assert found.outcome_kind == "ladder" and found.increment == 1.0
    assert found.category == "weather" and found.observation_station == "KLAX"
    assert found.primary_sources == ["weather.com", "weather.gov"]
    assert found.unit == "degrees Fahrenheit" and found.recency_half_life_days == 0.5
    assert found.pages == ["https://weather.com/kalshi"]
    assert found.feeds == [
        "https://news.example/rss?q=Highest+temperature+in+Los+Angeles",
    ]


def test_markets_without_numeric_strikes_become_a_categorical_series() -> None:
    found = discovered_series(SERIES["KXNEXTNATOSECGEN"], nato_event(), news_template=NEWS)
    assert found.outcome_kind == "categorical" and found.increment is None
    assert found.category == "elections" and found.observation_station == ""
    assert found.primary_sources == ["kalshi.com"]
    assert found.feeds == [
        "https://news.example/rss?q=Who+will+be+the+next+Secretary+General+of+NATO",
        "https://news.example/rss?q=Next+NATO+Secretary-General",
    ]
    assert discovered_series(SERIES["KXNEXTNATOSECGEN"], nato_event()).feeds == []


def test_the_increment_is_the_gap_between_ranges_else_the_strikes_decimal_places() -> None:
    assert infer_increment(temperature_event().markets) == 1
    btc = [_market("KXBTCD-1-T60399.99", kind="greater", floor="60399.99")]
    assert infer_increment(btc) == Decimal("0.01")


def test_the_station_comes_from_a_climate_report_code_or_a_station_id() -> None:
    assert weather_station(TEMP_RULES) == "KLAX"
    assert weather_station("total precipitation at Seattle-Tacoma, WA (KSEA) in Seattle") == "KSEA"
    assert weather_station("If the Fed cuts rates (FOMC)") == ""


def test_the_news_query_drops_dates_and_question_marks() -> None:
    assert news_query("Highest temperature in NYC on Nov 30, 2026?") == "Highest temperature in NYC"
    assert news_query("Will Ramp or Brex IPO first?") == "Will Ramp or Brex IPO first"


# --------------------------------------------------------------------------- preparing a run


@pytest.fixture
def config(tmp_path: Path) -> Config:
    return Config.model_validate(ask_config(tmp_path / "data"))


def test_a_configured_series_reads_nothing_from_kalshi(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    def no_exchange(config: Config) -> None:
        raise AssertionError("looked up a configured series")

    monkeypatch.setattr(ask_module, "discovery_exchange", no_exchange)
    asked_cfg, asked = prepare_asked(config, "KXBTCD", lambda line: None)
    assert asked.series == "KXBTCD" and asked_cfg.follow.for_ticker("KXBTCD").enabled


def test_an_unknown_series_is_followed_for_the_run_only(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    exchange = FakeExchange([temperature_event()])
    monkeypatch.setattr(ask_module, "discovery_exchange", lambda config: exchange)
    said: list[str] = []
    asked_cfg, asked = prepare_asked(config, "KXHIGHLAX-26NOV30", said.append)
    found = asked_cfg.follow.for_ticker("KXHIGHLAX")
    assert found is not None and found.enabled and found.observation_station == "KLAX"
    assert asked.event == "KXHIGHLAX-26NOV30" and asked.frequency == "daily"
    assert config.follow.for_ticker("KXHIGHLAX") is None
    assert "is not configured: following it for this run as a ladder" in said[0]


def test_an_unknown_ticker_stops_the_run_with_kalshis_answer(
    config: Config, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(ask_module, "discovery_exchange", lambda config: FakeExchange([]))
    with pytest.raises(AskError, match="Kalshi lists no series 'KXNOPE'"):
        prepare_asked(config, "KXNOPE", lambda line: None)


# --------------------------------------------------------------------------- choosing a later event


def test_a_daily_series_takes_the_soonest_quoted_event_beyond_the_window() -> None:
    settled = temperature_event("26NOV29", NOW + timedelta(hours=5))
    settled = settled.model_copy(
        update={"markets": [m.model_copy(update={"yes_ask": None}) for m in settled.markets]}
    )
    tomorrow = temperature_event("26NOV30", NOW + timedelta(hours=29))
    events = [tomorrow, settled]
    chosen = choose_event(events, NOW, min_minutes=10, window_minutes=60, later_ok=True)
    assert chosen.event_ticker == "KXHIGHLAX-26NOV30"
    with pytest.raises(AskError, match="no open event closes within 60 minutes"):
        choose_event(events, NOW, min_minutes=10, window_minutes=60)
