"""A series' settlement page read now, as one evidence document."""

from __future__ import annotations

import hashlib
from datetime import UTC
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

from pmfa.errors import PmfaError
from pmfa.records.evidence import Document
from pmfa.world.evidence.common import make_document

if TYPE_CHECKING:
    from pmfa.ports import Clock
    from pmfa.world.evidence.http import Fetcher

PAGE_KIND = "settlement_page"
PAGE_PREFIX = "page:"
MAX_WORDS = 1200
"""Words of page text kept: the start of the page, where the current figures are."""
DROPPED_TAGS = ("script", "style", "noscript", "svg", "nav", "header", "footer", "form", "iframe")


class PageError(PmfaError):
    """The page answered, but with no readable text."""


def page_prefix(url: str) -> str:
    """The doc id prefix of every snapshot of the page at ``url``."""
    return f"{PAGE_PREFIX}{hashlib.sha256(url.encode()).hexdigest()[:12]}:"


def page_source(url: str) -> str:
    """The publisher of a page: its host, without ``www.``."""
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def page_document(fetcher: Fetcher, url: str, *, name: str = "", clock: Clock) -> Document:
    """The page at ``url`` as read now, its text only, as a Document."""
    from bs4 import BeautifulSoup

    now = clock.now().astimezone(UTC)
    soup = BeautifulSoup(fetcher.get(url, refresh=True).text, "html.parser")
    for tag in soup(DROPPED_TAGS):
        tag.decompose()
    heading = " ".join((soup.title.get_text() if soup.title else "").split())
    words = soup.get_text(" ").split()
    if not words:
        raise PageError(f"{url} has no readable text")
    text = " ".join(words[:MAX_WORDS])
    publisher = name or page_source(url)
    title = f"{publisher}: {heading or url}, as read at {now:%H:%M} UTC on {now:%B} {now.day}, {now.year}"
    intro = (
        f"The page {url}, which the exchange names as a settlement source ({publisher}), read "
        f"at {now:%H:%M} UTC on {now:%B} {now.day}, {now.year}. Its text follows."
    )
    return make_document(
        doc_id=f"{page_prefix(url)}{now:%Y%m%dT%H%M%SZ}",
        source=page_source(url),
        kind=PAGE_KIND,
        url=url,
        title=title,
        published_at=now,
        text=f"{intro}\n\n{text}\n",
    )


__all__ = ["PAGE_KIND", "PageError", "page_document", "page_prefix", "page_source"]
