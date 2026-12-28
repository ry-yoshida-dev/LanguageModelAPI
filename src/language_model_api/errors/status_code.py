from http import HTTPStatus

from .api import ApiError
from .authentication import AuthenticationError
from .rate_limit import RateLimitError
from .request import RequestError
from .service import ServiceError


def error_for_status_code(status_code: int, message: str) -> ApiError:
    """
    Choose the error of an HTTP response.

    Parameters
    ----------
    status_code : int
        Status of the response. Below 400, the failure came while the reply was already arriving.
    message : str
        What the service said.

    Returns
    -------
    ApiError
        The error to raise.
    """
    match status_code:
        case HTTPStatus.UNAUTHORIZED | HTTPStatus.FORBIDDEN:
            return AuthenticationError(message)
        case HTTPStatus.TOO_MANY_REQUESTS:
            return RateLimitError(message)
        case HTTPStatus.REQUEST_TIMEOUT:
            return ServiceError(message)
        case _ if HTTPStatus.BAD_REQUEST <= status_code < HTTPStatus.INTERNAL_SERVER_ERROR:
            return RequestError(message)
        case _:
            return ServiceError(message)
