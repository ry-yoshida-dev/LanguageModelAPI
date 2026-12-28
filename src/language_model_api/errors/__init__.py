"""Failures of the services, alike for every backend."""

from .api import ApiError
from .authentication import AuthenticationError
from .rate_limit import RateLimitError
from .request import RequestError
from .service import ServiceError

__all__ = ["ApiError", "AuthenticationError", "RateLimitError", "RequestError", "ServiceError"]
