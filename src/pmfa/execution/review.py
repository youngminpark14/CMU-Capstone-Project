"""The review queue: proposals that wait for a human, and the human's decision."""

from __future__ import annotations

from collections.abc import Sequence

from pmfa.config import Config
from pmfa.errors import NotFound, PmfaError
from pmfa.ports import Clock, StateStore
from pmfa.records.decision import (
    Proposal,
    ProposalStatus,
    ReasonCode,
    Review,
    ReviewCard,
    ReviewCardPassage,
    ReviewDecision,
    Routing,
)
from pmfa.records.evidence import Passage, RetrievedPassage
from pmfa.records.forecast import Forecast
from pmfa.records.market import Event, Market, OrderBook, Side

CARD_PASSAGES = 3
EXCERPT_WORDS = 40


class ReviewRefused(PmfaError, ValueError):
    """A review that the queue will not accept: wrong state, expired, or an invalid decision."""


def excerpt(text: str, words: int = EXCERPT_WORDS) -> str:
    """The first ``words`` words of ``text``, with an ellipsis when cut."""
    parts = text.split()
    cut = " ".join(parts[:words])
    return cut + " …" if len(parts) > words else cut


def build_card(
    proposal: Proposal,
    event: Event,
    market: Market,
    forecast: Forecast,
    routing: Routing,
    passages: Sequence[Passage | RetrievedPassage],
) -> ReviewCard:
    """The card a reviewer reads for one proposal, with the first three passages as given."""
    p_yes = forecast.market_probabilities.get(proposal.market_ticker)
    if p_yes is None:
        p_side = proposal.forecast_probability
    else:
        p_side = p_yes if proposal.side is Side.YES else 1.0 - p_yes
    shown = []
    for item in list(passages)[:CARD_PASSAGES]:
        p = item.passage if isinstance(item, RetrievedPassage) else item
        shown.append(
            ReviewCardPassage(
                passage_id=p.passage_id,
                source=p.source,
                title=p.title,
                published_at=p.published_at,
                excerpt=excerpt(p.text),
            )
        )
    reasons = list(routing.reasons)
    if routing.would_be_auto:
        reasons.append("would be auto at the autonomous stage")
    return ReviewCard(
        proposal_id=proposal.proposal_id,
        episode_id=proposal.episode_id,
        event_title=event.title,
        market_title=market.subtitle or market.title,
        market_ticker=proposal.market_ticker,
        side=proposal.side,
        contracts=proposal.contracts,
        limit_price=proposal.limit_price,
        cost=proposal.cost,
        forecast_probability=p_side,
        market_price=proposal.reference_price,
        edge=proposal.edge,
        confidence=forecast.confidence,
        routing_reasons=reasons,
        passages=shown,
        expires_at=proposal.expires_at,
    )


class ReviewQueue:
    """Pending proposals in the state store, and the decisions made on them."""

    def __init__(self, store: StateStore, clock: Clock, config: Config) -> None:
        self.store = store
        self.clock = clock
        self.config = config

    def submit(self, proposal: Proposal, card: ReviewCard) -> None:
        self.store.save_proposal(proposal, ProposalStatus.PENDING, card)

    def pending(self) -> list[Proposal]:
        return [p for p, _ in self.store.list_proposals(ProposalStatus.PENDING)]

    def get(self, proposal_id: str) -> tuple[Proposal, ProposalStatus, ReviewCard | None]:
        found = self.store.get_proposal(proposal_id)
        if found is None:
            raise NotFound(f"no proposal {proposal_id!r}")
        return found

    def expired(self, proposal: Proposal, book: OrderBook | None = None) -> bool:
        """True past ``expires_at`` or when the side's best ask exceeds ``edge_bound_price``."""
        if self.clock.now() > proposal.expires_at:
            return True
        if book is None:
            return False
        best = book.best_ask(proposal.side)
        return best is not None and best.price > proposal.edge_bound_price

    def decide(
        self,
        proposal_id: str,
        decision: ReviewDecision,
        *,
        contracts: int | None = None,
        reason_code: ReasonCode | None = None,
        note: str = "",
        book: OrderBook | None = None,
        reviewer: str = "human",
    ) -> Review:
        """Validate and record a human decision, and set the proposal's status."""
        decision = ReviewDecision(decision)
        proposal, status, _ = self.get(proposal_id)
        if status is not ProposalStatus.PENDING:
            raise ReviewRefused(f"proposal {proposal_id} is {status.value}, not pending")
        if self.expired(proposal, book):
            self.store.set_proposal_status(proposal_id, ProposalStatus.EXPIRED)
            raise ReviewRefused(f"proposal {proposal_id} has expired")
        if decision is ReviewDecision.APPROVE:
            if contracts is not None:
                raise ReviewRefused("approve takes no contract count; use resize to change size")
            new_status = ProposalStatus.APPROVED
        elif decision is ReviewDecision.RESIZE:
            if contracts is None or not (0 < contracts < proposal.contracts):
                raise ReviewRefused(
                    f"resize needs a contract count between 1 and {proposal.contracts - 1}: "
                    "a review can shrink a trade, never grow it"
                )
            new_status = ProposalStatus.RESIZED
        else:
            if reason_code is None:
                raise ReviewRefused("reject needs a reason code")
            if contracts is not None:
                raise ReviewRefused("reject takes no contract count")
            new_status = ProposalStatus.REJECTED
        review = Review(
            proposal_id=proposal_id,
            decision=decision,
            contracts=contracts,
            reason_code=ReasonCode(reason_code) if reason_code is not None else None,
            note=note,
            reviewer=reviewer,
            decided_at=self.clock.now(),
        )
        self.store.save_review(review)
        self.store.set_proposal_status(proposal_id, new_status)
        return review

    def expire(self, proposal_id: str) -> None:
        """Mark a pending proposal ``EXPIRED``."""
        _, status, _ = self.get(proposal_id)
        if status is not ProposalStatus.PENDING:
            raise ReviewRefused(f"proposal {proposal_id} is {status.value}, not pending")
        self.store.set_proposal_status(proposal_id, ProposalStatus.EXPIRED)


__all__ = ["ReviewQueue", "ReviewRefused", "build_card", "excerpt"]
