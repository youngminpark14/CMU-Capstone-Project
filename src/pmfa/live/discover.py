"""Turn any Kalshi ticker into the asked series, event and market, configuring an unknown series."""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from decimal import Decimal
from typing import TYPE_CHECKING
from urllib.parse import quote_plus, urlsplit

from pmfa.errors import NotFound, PmfaError

if TYPE_CHECKING:
    from pmfa.config import Config, SeriesConfig
    from pmfa.ports import Exchange
    from pmfa.records.market import Event, Market, Series

WEATHER = "weather"
FALLBACK_SOURCE = "kalshi.com"
"""The primary source of a series whose settlement sources name no site."""
CLIMATE_REPORT = re.compile(r"\(CLI([A-Z]{3})\)")
"""A Weather Service climate report code in a market's rules, e.g. ``(CLILAX)``."""
STATION = re.compile(r"\((K[A-Z]{3})\)")
"""A Weather Service station id in a market's rules, e.g. ``(KSEA)``."""
HALF_LIFE_DAYS = {"hourly": 0.25, "daily": 0.5, "weekly": 3.0}
"""Evidence recency half-life by the exchange's series frequency."""


class DiscoverError(PmfaError):
    """A ticker that names no series, event or market Kalshi lists."""


@dataclass(frozen=True)
class Asked:
    """What a ticker names: its series, and the event and market when it names one."""

    series: str
    event: str | None = None
    market: str | None = None
    frequency: str = ""


def resolve_ticker(exchange: Exchange, ticker: str) -> Asked:
    """The series, event and market a series, event or market ticker names."""
    ticker = ticker.strip().upper()
    if "-" not in ticker:
        try:
            series = exchange.get_series(ticker)
        except NotFound:
            raise DiscoverError(f"Kalshi lists no series {ticker!r}.") from None
        return Asked(series.ticker, frequency=series.frequency)
    try:
        market = exchange.get_market(ticker)
    except NotFound:
        try:
            event = exchange.get_event(ticker)
        except NotFound:
            raise DiscoverError(f"Kalshi lists no series, event or market {ticker!r}.") from None
        return Asked(event.series_ticker, event=event.event_ticker)
    event = exchange.get_event(market.event_ticker)
    return Asked(event.series_ticker, event=event.event_ticker, market=market.ticker)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_") or "other"


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _places(value: Decimal) -> int:
    exponent = value.normalize().as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def infer_increment(markets: list[Market]) -> Decimal:
    """The step of the resolving number: the gap between adjacent ranges, else the strikes' places."""
    between = sorted(
        (m.floor_strike, m.cap_strike)
        for m in markets
        if m.strike_type == "between" and m.floor_strike is not None and m.cap_strike is not None
    )
    gaps = [b[0] - a[1] for a, b in itertools.pairwise(between) if b[0] > a[1]]
    if gaps:
        return min(gaps)
    strikes = [s for m in markets for s in (m.floor_strike, m.cap_strike) if s is not None]
    places = max((_places(s) for s in strikes), default=0)
    return Decimal(1).scaleb(-places)


def weather_station(rules: str) -> str:
    """The Weather Service station a market's rules name, or ``""``."""
    if found := CLIMATE_REPORT.search(rules):
        return f"K{found[1]}"
    if found := STATION.search(rules):
        return found[1]
    return ""


def _unit(rules: str) -> str:
    lowered = rules.lower()
    if "°" in rules or "fahrenheit" in lowered:
        return "degrees Fahrenheit"
    if "inches" in lowered:
        return "inches"
    return ""


def news_query(text: str) -> str:
    """Search words for a title: without dates, years, question marks and extra spaces."""
    text = re.sub(r"\bon\s+[A-Z][a-z]{2,8}\.?\s+\d{1,2}(,\s*\d{4})?", " ", text)
    text = re.sub(r"\b(19|20)\d{2}\b|[?]", " ", text)
    return " ".join(text.split())


def news_feeds(template: str, series: Series, event: Event) -> list[str]:
    """News-search feeds for the event's title and the series' title, each once."""
    if "{query}" not in template:
        return []
    queries = [q for q in (news_query(event.title), news_query(series.title)) if q]
    return [template.replace("{query}", quote_plus(q)) for q in dict.fromkeys(queries)]


def discovered_series(series: Series, event: Event, *, news_template: str = "") -> SeriesConfig:
    """A followed-series entry for ``series``, read from the exchange's own description of it."""
    from pmfa.config import SeriesConfig
    from pmfa.forecast.outcomes import OutcomeSpaceError, build_outcome_space

    rules = next((m.rules_primary for m in event.markets if m.rules_primary), "")
    station = weather_station(rules)
    sources = sorted({h for s in series.settlement_sources if (h := _host(s.url))})
    if station:
        sources = sorted({*sources, "weather.gov"})
    base = SeriesConfig(
        ticker=series.ticker,
        category=WEATHER if station else _slug(series.category),
        outcome_kind="ladder",
        variable=series.title or event.title,
        unit=_unit(rules),
        increment=float(infer_increment(event.markets)),
        primary_sources=sources or [FALLBACK_SOURCE],
        recency_half_life_days=HALF_LIFE_DAYS.get(series.frequency, 30.0),
        observation_station=station,
        pages=list(dict.fromkeys(s.url for s in series.settlement_sources if _host(s.url))),
        feeds=news_feeds(news_template, series, event),
    )
    try:
        build_outcome_space(event, base)
    except OutcomeSpaceError:
        return base.model_copy(update={"outcome_kind": "categorical", "increment": None})
    return base


def with_series(config: Config, series: SeriesConfig) -> Config:
    """``config`` following ``series`` as well, in memory."""
    follow = config.follow.model_copy(update={"series": [*config.follow.series, series]})
    return config.model_copy(update={"follow": follow})


__all__ = [
    "Asked",
    "DiscoverError",
    "discovered_series",
    "infer_increment",
    "news_feeds",
    "news_query",
    "resolve_ticker",
    "weather_station",
    "with_series",
]
