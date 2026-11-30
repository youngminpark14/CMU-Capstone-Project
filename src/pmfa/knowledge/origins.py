"""Origin resolution: syndicated and copied documents count as one source."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime
from typing import TYPE_CHECKING
from urllib.parse import urlsplit

import numpy as np

if TYPE_CHECKING:
    from pmfa.config import Config, SeriesConfig

_NON_WORD = re.compile(r"[^0-9a-z]+")

SHINGLE_WORDS = 5
"""Words per shingle."""

MIN_COPY_SIZE_RATIO = 0.5
"""Smallest size ratio of a copy to the larger body; anything smaller counts as an excerpt."""

_SKETCH_MODULUS = 16
"""One shingle in this many forms the sketch that skips pairs that cannot be copies."""

_SKETCH_SLACK = 0.15
"""How far a sketch overlap may fall below the threshold before the exact count is skipped."""

_SKETCH_MIN = 64
"""Fewest sketch shingles for the sketch check; below it the overlap is counted exactly."""

_PRIME = np.uint64(1_099_511_628_211)


def normalised_text(text: str) -> str:
    """Lower case, accents folded, punctuation and spacing collapsed."""
    folded = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return _NON_WORD.sub(" ", folded.lower()).strip()


def text_hash(text: str) -> str:
    """Hash of the normalised text: equal hashes mean identical normalised text."""
    return hashlib.blake2b(normalised_text(text).encode("utf-8"), digest_size=16).hexdigest()


def _word_hash(word: str) -> int:
    return int.from_bytes(hashlib.blake2b(word.encode("utf-8"), digest_size=8).digest(), "little")


@dataclass(frozen=True)
class Shingles:
    """The hashed word shingles of one normalised body, with a fixed one-in-16 sketch."""

    all: frozenset[int]
    sketch: frozenset[int]

    def __len__(self) -> int:
        return len(self.all)


def shingles(text: str, words: int = SHINGLE_WORDS) -> Shingles:
    """Hash every run of ``words`` consecutive words of the normalised text."""
    tokens = normalised_text(text).split()
    if not tokens:
        return Shingles(frozenset(), frozenset())
    cache: dict[str, int] = {}
    ids = np.array([cache.setdefault(t, _word_hash(t)) for t in tokens], dtype=np.uint64)
    width = min(words, len(ids))
    count = len(ids) - width + 1
    rolled = np.zeros(count, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for offset in range(width):
            rolled = rolled * _PRIME + ids[offset : offset + count]
    values = np.unique(rolled)
    sketch = values[values % np.uint64(_SKETCH_MODULUS) == 0]
    return Shingles(frozenset(values.tolist()), frozenset(sketch.tolist()))


def _containment(small: frozenset[int], large: frozenset[int]) -> float:
    return len(small & large) / len(small) if small else 0.0


def copy_overlap(a: Shingles, b: Shingles) -> float:
    """The share of the smaller body's shingles found in the larger one; 0 for an excerpt."""
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    if not small or len(small) < MIN_COPY_SIZE_RATIO * len(large):
        return 0.0
    return _containment(small.all, large.all)


def _is_copy(a: Shingles, b: Shingles, threshold: float) -> bool:
    """``copy_overlap(a, b) >= threshold``, with a cheaper sketch check first."""
    small, large = (a, b) if len(a) <= len(b) else (b, a)
    if not small or len(small) < MIN_COPY_SIZE_RATIO * len(large):
        return False
    sketchy = len(small.sketch) >= _SKETCH_MIN
    if sketchy and _containment(small.sketch, large.sketch) < threshold - _SKETCH_SLACK:
        return False
    return _containment(small.all, large.all) >= threshold


@dataclass(frozen=True)
class DocumentSignature:
    """What origin resolution needs to know about one document."""

    doc_id: str
    published_at: datetime
    text_hash: str
    """``text_hash`` of the title and body: equal for copies identical after normalising."""
    shingles: Shingles
    """The body's word shingles."""


def resolve_origins(documents: Iterable[DocumentSignature], *, threshold: float) -> dict[str, str]:
    """Map every ``doc_id`` to the ``doc_id`` of its origin."""
    ordered = sorted(documents, key=lambda d: (d.published_at, d.doc_id))
    origin: dict[str, str] = {}
    first_by_hash: dict[str, str] = {}
    for i, doc in enumerate(ordered):
        match: str | None = first_by_hash.get(doc.text_hash)
        if match is None:
            for earlier in ordered[:i]:
                if _is_copy(earlier.shingles, doc.shingles, threshold):
                    match = earlier.doc_id
                    break
        origin[doc.doc_id] = origin[match] if match is not None else doc.doc_id
        first_by_hash.setdefault(doc.text_hash, doc.doc_id)
    return origin


def primary_sources(config: Config, category: str) -> frozenset[str]:
    """The official publishers whose documents are primary origins for ``category``."""
    return frozenset(
        source
        for series in config.follow.series
        if series.category == category
        for source in series.primary_sources
    )


def _host(url: str) -> str:
    return (urlsplit(url).hostname or "").lower().removeprefix("www.")


def _own_sources(series: SeriesConfig) -> set[str]:
    """The sources a series brings for itself: its feeds' hosts, and its snapshots' publishers."""
    own = {_host(url) for url in [*series.feeds, *series.pages]}
    if series.spot_product or series.forecast_point or series.observation_station:
        own |= set(series.primary_sources)
    return own


def other_category_sources(config: Config, category: str) -> frozenset[str]:
    """Sources that only another category's series read, kept out of ``category``'s retrieval."""
    other: set[str] = set()
    mine = set(primary_sources(config, category)) | {_host(u) for u in config.sources.feeds}
    for series in config.follow.series:
        (mine if series.category == category else other).update(_own_sources(series))
    return frozenset(other - mine)


def half_life_days(config: Config, category: str, default: float = 30.0) -> float:
    """The recency half-life of ``category``: the first followed series of that category sets it."""
    for series in config.follow.series:
        if series.category == category:
            return series.recency_half_life_days
    return default


__all__ = [
    "MIN_COPY_SIZE_RATIO",
    "SHINGLE_WORDS",
    "DocumentSignature",
    "Shingles",
    "copy_overlap",
    "half_life_days",
    "normalised_text",
    "other_category_sources",
    "primary_sources",
    "resolve_origins",
    "shingles",
    "text_hash",
]
