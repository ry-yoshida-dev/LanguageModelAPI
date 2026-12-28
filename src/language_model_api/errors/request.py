from .api import ApiError


class RequestError(ApiError):
    """
    The service refuses the request as it is, e.g. for an unknown model or an effort the model lacks.
    """
