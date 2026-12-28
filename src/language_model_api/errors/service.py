from .api import ApiError


class ServiceError(ApiError):
    """
    The service failed, was not reached or did not respond in time, still after the retries.
    """
