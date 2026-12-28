from .api import ApiError


class AuthenticationError(ApiError):
    """
    Credentials are missing or wrong, or do not permit the model.
    """
