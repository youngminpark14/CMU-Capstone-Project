"""A National Weather Service forecast and observation snapshot, as one evidence document."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import UTC, date, datetime, timedelta
from typing import TYPE_CHECKING, Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from pmfa.errors import PmfaError
from pmfa.records.evidence import Document
from pmfa.world.evidence.common import make_document

if TYPE_CHECKING:
    from pmfa.ports import Clock
    from pmfa.world.evidence.http import Fetcher

NWS_SOURCE = "weather.gov"
FORECAST_KIND = "weather_forecast"
FORECAST_PREFIX = "forecast:"
HOURLY_DAYS = 2
"""Local days of hourly forecast temperatures written out, starting with today."""
FORECAST_PERIODS = 6
"""Forecast periods written out: about three days of day and night."""
OBSERVATION_LIMIT = 48
OBSERVATIONS_LISTED = 8


class ForecastError(PmfaError):
    """The Weather Service answered, but not with the forecast data the snapshot needs."""


@dataclass(frozen=True)
class Reading:
    """One temperature at one moment, in degrees Fahrenheit."""

    at: datetime
    fahrenheit: float


def _json(fetcher: Fetcher, url: str) -> Any:
    try:
        return json.loads(fetcher.get(url, refresh=True).text)
    except ValueError as exc:
        raise ForecastError(f"{url} did not answer with JSON: {exc}") from None


def _properties(raw: Any, url: str) -> dict[str, Any]:
    props = raw.get("properties") if isinstance(raw, dict) else None
    if not isinstance(props, dict):
        raise ForecastError(f"{url} answered without properties")
    return props


def _time(value: Any) -> datetime:
    moment = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if moment.tzinfo is None:
        raise ValueError("naive time")
    return moment.astimezone(UTC)


def _issued(props: dict[str, Any], url: str, now: datetime) -> datetime:
    """When a forecast was issued; refuse one issued after ``now``."""
    try:
        issued = _time(props.get("updateTime") or props.get("generatedAt"))
    except (TypeError, ValueError):
        raise ForecastError(f"{url} gave no issue time") from None
    if issued > now:
        raise ForecastError(f"{url} was issued at {issued:%H:%M} UTC, after the as-of time")
    return issued


def _fahrenheit(value: Any, unit: str) -> float:
    number = float(value)
    return number * 9 / 5 + 32 if unit.upper().endswith("C") else number


def _clock(moment: datetime) -> str:
    hour = moment.hour % 12 or 12
    return f"{hour}:{moment:%M} {'AM' if moment.hour < 12 else 'PM'}"


def _hour(moment: datetime) -> str:
    return f"{moment.hour % 12 or 12} {'AM' if moment.hour < 12 else 'PM'}"


def _day(day: date) -> str:
    return f"{day:%A}, {day:%B} {day.day}, {day.year}"


def _short(moment: datetime) -> str:
    return f"{moment:%a} {moment:%b} {moment.day} {_clock(moment)}"


def _utc(moment: datetime) -> str:
    return f"{moment:%H:%M} UTC on {moment:%B} {moment.day}, {moment.year}"


def _degrees(value: float) -> str:
    return f"{value:.0f}°F"


def _periods(props: dict[str, Any], url: str, zone: ZoneInfo) -> list[str]:
    periods = props.get("periods")
    if not isinstance(periods, list) or not periods:
        raise ForecastError(f"{url} gave no forecast periods")
    lines = []
    for period in periods[:FORECAST_PERIODS]:
        try:
            start = _time(period["startTime"]).astimezone(zone)
            end = _time(period["endTime"]).astimezone(zone)
            name, text = str(period["name"]), str(period["detailedForecast"]).strip()
        except (KeyError, TypeError, ValueError):
            raise ForecastError(f"{url} gave a forecast period without times or text") from None
        lines.append(f"{name} ({_short(start)} to {_short(end)} local time): {text}")
    return lines


def _hourly(props: dict[str, Any], url: str, zone: ZoneInfo) -> list[Reading]:
    periods = props.get("periods")
    if not isinstance(periods, list) or not periods:
        raise ForecastError(f"{url} gave no hourly periods")
    out = []
    for period in periods:
        try:
            out.append(
                Reading(
                    _time(period["startTime"]).astimezone(zone),
                    _fahrenheit(period["temperature"], str(period.get("temperatureUnit", "F"))),
                )
            )
        except (KeyError, TypeError, ValueError):
            raise ForecastError(f"{url} gave an hourly period without a temperature") from None
    return out


def _observations(raw: Any, now: datetime, zone: ZoneInfo) -> list[Reading]:
    """Quality-controlled readings taken by ``now``, oldest first; unreadable ones are skipped."""
    features = raw.get("features") if isinstance(raw, dict) else None
    out = []
    for feature in features if isinstance(features, list) else []:
        try:
            props = feature["properties"]
            at = _time(props["timestamp"])
            temperature = props["temperature"]
            value, unit = temperature["value"], str(temperature.get("unitCode", "degC"))
        except (KeyError, TypeError, ValueError):
            continue
        if value is None or at > now:
            continue
        out.append(Reading(at.astimezone(zone), _fahrenheit(value, unit)))
    return sorted(out, key=lambda r: r.at)


def _hourly_lines(readings: list[Reading], today: date) -> list[str]:
    by_day: dict[date, list[Reading]] = {}
    for reading in readings:
        by_day.setdefault(reading.at.date(), []).append(reading)
    lines = []
    for day in sorted(by_day)[:HOURLY_DAYS]:
        if day < today:
            continue
        rows = by_day[day]
        top = max(rows, key=lambda r: r.fahrenheit)
        low = min(rows, key=lambda r: r.fahrenheit)
        covered = "the rest of the day" if day == today else "the whole day"
        lines.append(
            f"Hourly forecast temperatures for {_day(day)}, local time, covering {covered}: "
            f"highest {_degrees(top.fahrenheit)} at {_hour(top.at)}, lowest "
            f"{_degrees(low.fahrenheit)} at {_hour(low.at)}. Hour by hour: "
            + ", ".join(f"{_hour(r.at)} {_degrees(r.fahrenheit)}" for r in rows)
            + "."
        )
    return lines


def _observation_lines(station: str, readings: list[Reading], today: date) -> list[str]:
    if not readings:
        return [f"No recent temperature observation from station {station} was in the data read."]
    latest = readings[-1]
    lines = [
        f"The latest observation at station {station} was {_degrees(latest.fahrenheit)} at "
        f"{_clock(latest.at)} local time on {_day(latest.at.date())}."
    ]
    so_far = [r for r in readings if r.at.date() == today]
    if so_far:
        top = max(so_far, key=lambda r: r.fahrenheit)
        lines.append(
            f"The highest temperature observed at {station} so far on {_day(today)} was "
            f"{_degrees(top.fahrenheit)} at {_clock(top.at)} local time, from "
            f"{len(so_far)} reading(s) since local midnight."
        )
    else:
        lines.append(f"No observation at {station} since local midnight was in the data read.")
    lines.append(
        f"The last {min(len(readings), OBSERVATIONS_LISTED)} reading(s) at {station}, oldest "
        "first, local time: "
        + ", ".join(
            f"{_short(r.at)} {_degrees(r.fahrenheit)}" for r in readings[-OBSERVATIONS_LISTED:]
        )
        + "."
    )
    return lines


def station_point(fetcher: Fetcher, station: str, *, base_url: str) -> str:
    """The ``latitude,longitude`` of a Weather Service observation station."""
    if not station:
        raise ForecastError("no forecast point and no station to find one from")
    url = f"{base_url.rstrip('/')}/stations/{station}"
    raw = _json(fetcher, url)
    try:
        lon, lat = (float(c) for c in raw["geometry"]["coordinates"][:2])
    except (KeyError, TypeError, ValueError):
        raise ForecastError(f"{url} gave no coordinates") from None
    return f"{lat:.4f},{lon:.4f}"


def forecast_document(
    fetcher: Fetcher, point: str, *, station: str = "", base_url: str, clock: Clock
) -> Document:
    """The live NWS forecast for ``point`` (``latitude,longitude``, else the station's) as a Document."""
    base = base_url.rstrip("/")
    now = clock.now().astimezone(UTC)
    key = point or station
    if not point:
        point = station_point(fetcher, station, base_url=base)
    points_url = f"{base}/points/{point.replace(' ', '')}"
    where = _properties(_json(fetcher, points_url), points_url)
    try:
        forecast_url, hourly_url = str(where["forecast"]), str(where["forecastHourly"])
        zone = ZoneInfo(str(where["timeZone"]))
    except (KeyError, ZoneInfoNotFoundError):
        raise ForecastError(f"{points_url} gave no forecast links or time zone") from None
    place = where.get("relativeLocation", {}).get("properties", {})
    name = ", ".join(str(place[k]) for k in ("city", "state") if place.get(k)) or point

    forecast = _properties(_json(fetcher, forecast_url), forecast_url)
    issued = _issued(forecast, forecast_url, now)
    hourly = _properties(_json(fetcher, hourly_url), hourly_url)
    hourly_issued = _issued(hourly, hourly_url, now)
    today = now.astimezone(zone).date()

    lines = [
        f"National Weather Service forecast for {name} (point {point}), issued at "
        f"{_utc(issued)}. Local time is {zone.key}; it is now {_clock(now.astimezone(zone))} "
        f"local time on {_day(today)}.",
        *_periods(forecast, forecast_url, zone),
        f"The hourly forecast below was issued at {_utc(hourly_issued)}.",
        *_hourly_lines(
            [r for r in _hourly(hourly, hourly_url, zone) if r.at + timedelta(hours=1) > now],
            today,
        ),
    ]
    if station:
        observed_url = f"{base}/stations/{station}/observations?limit={OBSERVATION_LIMIT}"
        lines += _observation_lines(
            station, _observations(_json(fetcher, observed_url), now, zone), today
        )
    lines.append(
        "The Weather Service's daily climate reports count a day from midnight to midnight local "
        "standard time, so during daylight saving time the day runs from 1 AM to 1 AM."
    )
    return make_document(
        doc_id=f"{FORECAST_PREFIX}{key}:{now:%Y%m%dT%H%M%SZ}",
        source=NWS_SOURCE,
        kind=FORECAST_KIND,
        url=forecast_url,
        title=f"Weather Service forecast for {name} at {now:%H:%M} UTC, {now:%B} {now.day}, {now.year}",
        published_at=now,
        text="\n\n".join(lines) + "\n",
    )


__all__ = [
    "FORECAST_KIND",
    "FORECAST_PREFIX",
    "NWS_SOURCE",
    "ForecastError",
    "forecast_document",
    "station_point",
]
