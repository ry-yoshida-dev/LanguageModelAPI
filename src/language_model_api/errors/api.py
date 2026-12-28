class ApiError(RuntimeError):
    """
    A service gave no reply. ``__cause__`` is the error of its SDK, if that raised one.
    """
