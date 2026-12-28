from .api import ApiError


class RateLimitError(ApiError):
    """
    Too many requests or tokens, or a used up quota, still after the retries.
    """
