"""The Weather Service snapshot: one dated document of the forecast and the readings so far."""

from __future__ import annotations

from datetime import datetime, timedelta

import pytest

from pmfa.world.evidence.common import content_hash
from pmfa.world.evidence.http import FetchError
from pmfa.world.evidence.nws import (
    FORECAST_KIND,
    NWS_SOURCE,
    ForecastError,
    forecast_document,
)
from tests.live.ask_support import AS_OF, GRID, NWS, POINT, FakeFetcher, nws_pages


class Clock:
    def __init__(self, at: datetime) -> None:
        self.at = at

    def now(self) -> datetime:
        return self.at


def _document(pages: dict[str, str], *, station: str = "KNYC"):
    return forecast_document(
        FakeFetcher(pages), POINT, station=station, base_url=NWS, clock=Clock(AS_OF)
    )


def test_the_forecast_is_one_dated_document_with_the_days_highs_and_readings() -> None:
    doc = _document(nws_pages())
    assert doc.doc_id == f"forecast:{POINT}:20261128T052200Z"
    assert doc.source == NWS_SOURCE and doc.kind == FORECAST_KIND
    assert doc.published_at == AS_OF and doc.url == f"{GRID}/forecast"
    assert doc.content_hash == content_hash(doc.text)
    text = doc.text
    assert "forecast for New York, NY" in text and "issued at 20:22 UTC on November 27" in text
    assert "it is now 12:22 AM local time on Saturday, November 28, 2026" in text
    assert "Saturday (Sat Nov 28 6:00 AM to Sat Nov 28 6:00 PM local time)" in text
    assert "Rain before 10am. High near 61." in text
    assert "for Saturday, November 28, 2026, local time, covering the rest of the day: " in text
    assert "highest 61°F at 1 PM, lowest 48°F at 12 AM" in text
    assert "for Sunday, November 29, 2026, local time, covering the whole day: highest 45°F" in text
    assert "latest observation at station KNYC was 54°F at 12:00 AM" in text
    assert "so far on Saturday, November 28, 2026 was 54°F at 12:00 AM" in text
    assert "from 1 reading(s) since local midnight" in text
    assert "Fri Nov 27 11:51 PM 59°F" in text
    assert "midnight to midnight local standard time" in text


def test_nothing_dated_after_the_clock_is_read() -> None:
    text = _document(nws_pages()).text
    assert "86°F" not in text  # the observation an hour after the clock
    assert "99°F" not in text  # the hourly period that ended before the clock
    with pytest.raises(ForecastError, match="after the as-of time"):
        _document(nws_pages(issued=AS_OF + timedelta(minutes=1)))


def test_without_a_station_the_document_has_no_readings() -> None:
    pages = nws_pages()
    pages.pop(f"{NWS}/stations/KNYC/observations?limit=48")
    text = _document(pages, station="").text
    assert "observation" not in text and "highest 61°F at 1 PM" in text


def test_a_forecast_that_cannot_be_read_raises_a_project_error() -> None:
    with pytest.raises(FetchError):
        _document({})
    pages = nws_pages()
    pages[f"{GRID}/forecast"] = '{"properties": {"updateTime": "2026-11-27T20:00:00+00:00"}}'
    with pytest.raises(ForecastError, match="no forecast periods"):
        _document(pages)
    pages = nws_pages()
    pages[f"{NWS}/points/{POINT}"] = "not json"
    with pytest.raises(ForecastError, match="did not answer with JSON"):
        _document(pages)


def test_with_only_a_station_the_forecast_point_is_the_stations_location() -> None:
    pages = nws_pages()
    pages[f"{NWS}/stations/KNYC"] = '{"geometry": {"coordinates": [-73.9692, 40.7789]}}'
    doc = forecast_document(
        FakeFetcher(pages), "", station="KNYC", base_url=NWS, clock=Clock(AS_OF)
    )
    assert doc.doc_id == "forecast:KNYC:20261128T052200Z"
    assert f"(point {POINT})" in doc.text and "highest 61°F at 1 PM" in doc.text
    with pytest.raises(ForecastError, match="no forecast point and no station"):
        forecast_document(FakeFetcher(pages), "", base_url=NWS, clock=Clock(AS_OF))
