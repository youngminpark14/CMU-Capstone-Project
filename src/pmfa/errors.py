"""Exceptions that cross module boundaries."""

from __future__ import annotations


class PmfaError(Exception):
    """Base class for the project's own errors."""


class ConfigError(PmfaError):
    """The configuration is invalid or inconsistent."""


class BudgetExhausted(PmfaError):
    """The episode's cap on model calls, seconds, or dollars was reached."""


class RunBudgetExhausted(PmfaError):
    """The run's dollar cap was reached."""


class ModelOutputError(PmfaError):
    """A model answer failed validation after its repair retry, or the model refused."""


class ModelCallFailed(ModelOutputError):
    """The API client raised (a timeout or a server error, after its own retries)."""


class CassetteMiss(PmfaError):
    """Replay asked for a model call the cassette does not hold, or with a different input."""


class AsOfViolation(PmfaError):
    """Something tried to read data published or priced after the as-of time."""


class ExchangeError(PmfaError):
    """The exchange refused or failed a request."""


class NotFound(PmfaError):
    """A requested series, event, market, document, or record does not exist."""
