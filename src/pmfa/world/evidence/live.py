"""Live evidence for the shadow and demo modes."""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import TYPE_CHECKING

from pmfa.errors import NotFound
from pmfa.records.evidence import Document, ScheduledEvent
from pmfa.world.clocks import SystemClock
from pmfa.world.evidence.bls import BlsSource, ManualImportError
from pmfa.world.evidence.calendar import ReleaseCalendar, build_calendar
from pmfa.world.evidence.common import BLS_SOURCE, FED_SOURCE, to_utc
from pmfa.world.evidence.corpus import CorpusStore
from pmfa.world.evidence.fed import FedSource
from pmfa.world.evidence.feed import FeedError, FeedSource, feed_host
from pmfa.world.evidence.http import Fetcher, FetchError, FetchRefused

if TYPE_CHECKING:
    from pmfa.config import Config
    from pmfa.ports import Clock

RECHECK_OVERLAP = timedelta(days=1)
"""How far before the previous poll each new poll starts looking."""

WITHDRAWN_STATUSES = frozenset({404, 410})
"""Answers that mean the page is gone, not that the site is unavailable."""


class LiveEvidence:
    """The Evidence port over live official sources, backed by a store."""

    def __init__(
        self,
        config: Config,
        fetcher: Fetcher,
        store: CorpusStore,
        *,
        clock: Clock | None = None,
        calendar: ReleaseCalendar | None = None,
        poll_interval_seconds: float = 300.0,
        initial_lookback_days: int = 30,
    ) -> None:
        self._config = config
        self._fetcher = fetcher
        self._store = store
        self._clock = clock or SystemClock()
        self._calendar = calendar
        self._poll_interval = timedelta(seconds=poll_interval_seconds)
        self._lookback = timedelta(days=initial_lookback_days)
        self._last_poll: datetime | None = None
        self._rechecked: dict[str, tuple[datetime, Document | NotFound]] = {}
        self._feed_of: dict[str, str] = {}
        """The listed feed each feed item was polled from, by doc id (this process only)."""
        self.last_failures: list[str] = []
        """Pages that failed in the latest poll (refused, missing) or re-check since it."""

    def poll(self, *, force: bool = False) -> list[Document]:
        """Look for new documents and add them to the store; return the ones added."""
        now = to_utc(self._clock.now())
        if (
            not force
            and self._last_poll is not None
            and now - self._last_poll < self._poll_interval
        ):
            return []
        start = (self._last_poll - RECHECK_OVERLAP) if self._last_poll else now - self._lookback
        known = frozenset(d.doc_id for d in self._store.documents())
        found: list[Document] = []
        failures: list[str] = []
        sources = self._config.sources
        if sources.federal_reserve:
            report = FedSource(self._fetcher).fetch_documents(start, now, refresh=True, skip=known)
            found += report.documents
            failures += report.failures
        if sources.bls:
            bls = BlsSource(self._fetcher, sources.manual_dir).fetch_documents(
                start, now, skip=known
            )
            found += bls.documents
            failures += bls.failures
        for url in self.feeds():
            if self._is_primary_host(feed_host(url)):
                failures.append(
                    f"feed {url}: {feed_host(url)} is a primary source; feeds are secondary only"
                )
                continue
            feed = FeedSource(self._fetcher).fetch_documents(
                url, start, now, refresh=True, skip=known
            )
            for doc in feed.documents:
                self._feed_of.setdefault(doc.doc_id, url)
            found += feed.documents
            failures += feed.failures
        self._last_poll = now
        self.last_failures = failures
        return self._store.add(found, now=now)

    def feeds(self) -> list[str]:
        """The feeds polled: ``sources.feeds``, then each enabled series' own, each once."""
        listed = [*self._config.sources.feeds]
        for series in self._config.follow.enabled_series():
            listed += series.feeds
        return list(dict.fromkeys(listed))

    def add(self, documents: list[Document]) -> list[Document]:
        """Store documents read outside a poll (``pmfa ask``'s price snapshot); return those new."""
        return self._store.add(documents, now=to_utc(self._clock.now()))

    def _primary_sources(self) -> frozenset[str]:
        return frozenset(
            src.lower() for s in self._config.follow.series for src in s.primary_sources
        )

    def _is_primary_host(self, host: str) -> bool:
        """``host`` is a primary source or a subdomain of one (``press.federalreserve.gov``)."""
        host = host.rstrip(".")
        primaries = {p.rstrip(".") for p in self._primary_sources()}
        return any(host == p or host.endswith("." + p) for p in primaries)

    # -- re-checking a source ------------------------------------------------------------

    def recheck(self, doc_id: str, *, as_of: datetime) -> Document:
        """The document as its source serves it now; ``NotFound`` if it is gone."""
        stored = self.get_document(doc_id, as_of=as_of)
        now = to_utc(self._clock.now())
        seen = self._rechecked.get(doc_id)
        if seen is not None and now - seen[0] < self._poll_interval:
            result = seen[1]
        else:
            result = self._refetch(stored)
            self._rechecked[doc_id] = (now, result)
        if isinstance(result, NotFound):
            raise NotFound(str(result))
        return result

    def _refetch(self, stored: Document) -> Document | NotFound:
        try:
            if stored.source == FED_SOURCE:
                return FedSource(self._fetcher).refetch(stored)
            if stored.source == BLS_SOURCE:
                return self._refetch_bls(stored)
            return self._refetch_feed_item(stored)
        except FetchRefused as exc:
            self.last_failures.append(f"re-check of {stored.doc_id} refused: {exc}")
            return stored
        except FetchError as exc:
            if exc.status in WITHDRAWN_STATUSES:
                return NotFound(f"{stored.doc_id} is gone from {stored.url}: {exc}")
            self.last_failures.append(f"re-check of {stored.doc_id} failed: {exc}")
            return stored
        except (FeedError, ManualImportError) as exc:
            self.last_failures.append(f"re-check of {stored.doc_id} failed: {exc}")
            return stored
        except ValueError as exc:
            return NotFound(f"{stored.doc_id} at {stored.url} no longer parses as a page: {exc}")

    def _refetch_feed_item(self, stored: Document) -> Document | NotFound:
        """The item as its feed serves it now, the stored copy, or ``NotFound`` if it is gone."""
        on_host = [url for url in self.feeds() if feed_host(url) == stored.source]
        origin = self._feed_of.get(stored.doc_id) or (stored.url if stored.url in on_host else None)
        asked = [origin] if origin is not None and origin in on_host else on_host
        dropped_by: list[str] = []
        failures: list[tuple[str, Exception]] = []
        for url in asked:
            try:
                found = FeedSource(self._fetcher).refetch(url, stored)
            except (FetchError, FeedError) as exc:
                failures.append((url, exc))
                continue
            if found is not None:
                return found
            dropped_by.append(url)
        notes = [f"feed {url} no longer lists it" for url in dropped_by]
        notes += [f"feed {url} failed ({exc})" for url, exc in failures]
        if failures and not dropped_by and all(_gone(exc) for _, exc in failures):
            return NotFound(f"{stored.doc_id} is gone: {'; '.join(notes)}")
        if notes:
            self.last_failures.append(
                f"re-check of {stored.doc_id}: {'; '.join(notes)}; kept the stored copy"
            )
        return stored

    def _refetch_bls(self, stored: Document) -> Document:
        """A BLS release from the manual file a person saved, else the stored copy."""
        manual = BlsSource(None, self._config.sources.manual_dir).import_manual()
        return next((d for d in manual if d.doc_id == stored.doc_id), stored)

    # -- Evidence port -------------------------------------------------------------------

    def documents(
        self, *, as_of: datetime, published_after: datetime | None = None
    ) -> list[Document]:
        """Documents published in ``(published_after, as_of]``, oldest first, after a poll."""
        self.poll()
        after = to_utc(published_after) if published_after is not None else None
        return self._store.between(after, to_utc(as_of))

    def get_document(self, doc_id: str, *, as_of: datetime) -> Document:
        """Raises ``NotFound`` if the document does not exist or was published after ``as_of``."""
        doc = self._store.get(doc_id)
        if doc is None:
            self.poll()
            doc = self._store.get(doc_id)
        if doc is None or doc.published_at > to_utc(as_of):
            raise NotFound(f"no document {doc_id!r} as of {to_utc(as_of).isoformat()}")
        return doc

    def scheduled_events(self, *, start: datetime, end: datetime) -> list[ScheduledEvent]:
        """Calendar entries with ``start < scheduled_at <= end``, earliest first."""
        if self._calendar is None:
            self._calendar, _ = build_calendar(
                self._fetcher,
                use_fomc=self._config.sources.federal_reserve,
                use_bls_site=self._config.sources.bls,
            )
        return self._calendar.between(start, end)


def _gone(exc: Exception) -> bool:
    """A failed fetch that means the page is gone (404 or 410), not that the site is down."""
    return (
        isinstance(exc, FetchError)
        and not isinstance(exc, FetchRefused)
        and exc.status in WITHDRAWN_STATUSES
    )
