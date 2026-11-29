"""Risk state: day P&L, drawdown, and the two stop conditions, from an equity series."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import UTC, datetime, time
from decimal import Decimal
from zoneinfo import ZoneInfo

from pmfa.config import Config
from pmfa.records.base import ZERO
from pmfa.records.episode import RiskState


def trading_day_start(now: datetime, timezone: str) -> datetime:
    """Midnight of ``now``'s calendar day in ``timezone``, as UTC."""
    if now.tzinfo is None:
        raise ValueError("naive datetime: pass a timezone-aware time")
    zone = ZoneInfo(timezone)
    local = now.astimezone(zone)
    return datetime.combine(local.date(), time(0), tzinfo=zone).astimezone(UTC)


def risk_state(
    equity_series: Sequence[tuple[datetime, Decimal]],
    now: datetime,
    config: Config,
    *,
    bankroll: Decimal | None = None,
) -> RiskState:
    """The risk state at ``now`` from ``(timestamp, equity)`` points."""
    day_start = trading_day_start(now, config.oversight.timezone)
    points = sorted((t, Decimal(e)) for t, e in equity_series if t <= now)
    if not points:
        if bankroll is None:
            raise ValueError("an empty equity series needs an explicit bankroll")
        return RiskState(
            bankroll=bankroll,
            day_start_equity=bankroll,
            peak_equity=bankroll,
            day_pnl=ZERO,
            drawdown_fraction=ZERO,
            loss_stop_tripped=False,
            drawdown_tripped=False,
        )

    before_day = [e for t, e in points if t < day_start]
    today = [e for t, e in points if t >= day_start]
    start_equity = before_day[-1] if before_day else today[0]
    current = points[-1][1]
    peak = max(e for _, e in points)
    bank = current if bankroll is None else bankroll

    stop = config.caps.daily_loss_stop_fraction * start_equity
    loss_tripped = any(e - start_equity <= -stop for e in today) if stop > 0 else False
    drawdown = (peak - current) / peak if peak > 0 else ZERO
    return RiskState(
        bankroll=bank,
        day_start_equity=start_equity,
        peak_equity=peak,
        day_pnl=current - start_equity,
        drawdown_fraction=max(ZERO, drawdown),
        loss_stop_tripped=loss_tripped,
        drawdown_tripped=drawdown >= config.caps.drawdown_halt_fraction,
    )
