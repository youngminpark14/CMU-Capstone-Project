"""A settlement page read now: its text, dated at the clock, under the page's host."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from pmfa.world.evidence.http import FetchError
from pmfa.world.evidence.settlement import (
    MAX_WORDS,
    PAGE_KIND,
    PageError,
    page_document,
    page_prefix,
)
from tests.live.ask_support import FakeFetcher

AT = datetime(2026, 11, 30, 4, 0, tzinfo=UTC)
URL = "https://www.gasprices.example/"
PAGE = (
    "<html><head><title>Fuel Prices</title><script>var x = 'hidden';</script></head><body>"
    "<nav>Menu Home</nav><h1>Today's National Average $3.5174</h1>"
    "<p>Price as of 11/29/26. Week Ago Avg. $3.6448</p><footer>Copyright</footer></body></html>"
)


class Clock:
    def now(self) -> datetime:
        return AT


def test_the_page_is_its_visible_text_dated_now_under_its_host() -> None:
    doc = page_document(FakeFetcher({URL: PAGE}), URL, clock=Clock())
    assert doc.doc_id == f"{page_prefix(URL)}20261130T040000Z"
    assert doc.source == "gasprices.example" and doc.kind == PAGE_KIND
    assert doc.published_at == AT and doc.url == URL
    assert doc.title.startswith("gasprices.example: Fuel Prices, as read at 04:00 UTC")
    assert "Today's National Average $3.5174" in doc.text and "Week Ago Avg. $3.6448" in doc.text
    assert "hidden" not in doc.text and "Menu" not in doc.text and "Copyright" not in doc.text


def test_a_long_page_keeps_its_start_and_an_empty_or_missing_page_is_an_error() -> None:
    long = "<p>" + " ".join(f"w{i}" for i in range(MAX_WORDS + 50)) + "</p>"
    text = page_document(FakeFetcher({URL: long}), URL, clock=Clock()).text
    assert f"w{MAX_WORDS - 1}" in text and f"w{MAX_WORDS}" not in text
    with pytest.raises(PageError):
        page_document(FakeFetcher({URL: "<script>x</script>"}), URL, clock=Clock())
    with pytest.raises(FetchError):
        page_document(FakeFetcher({}), URL, clock=Clock())
